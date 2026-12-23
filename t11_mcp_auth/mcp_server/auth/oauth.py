import os

import httpx
from jose import jwt, JWTError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

# ==================== CONFIGURATION ====================

KEYCLOAK_URL = os.getenv("KEYCLOAK_URL", "http://localhost:8089")
KEYCLOAK_REALM = os.getenv("KEYCLOAK_REALM", "mcp-realm")
REQUIRED_ROLE = os.getenv("MCP_REQUIRED_ROLE", "mcp-tools-access")

ISSUER = f"{KEYCLOAK_URL}/realms/{KEYCLOAK_REALM}"
JWKS_URL = f"{ISSUER}/protocol/openid-connect/certs"

# ==================== JWKS CACHE ====================

# Public keys are fetched once from Keycloak and cached in memory.
# This avoids a round-trip to Keycloak on every MCP request.
# Cache is invalidated on server restart; for production you'd add TTL-based refresh.
_jwks_cache: dict | None = None


async def _get_jwks() -> dict:
    """Fetch and cache Keycloak public keys (JWKS)"""
    global _jwks_cache
    if _jwks_cache is None:
        print(f"🔑 Fetching JWKS from {JWKS_URL}")
        async with httpx.AsyncClient() as client:
            response = await client.get(JWKS_URL)
            response.raise_for_status()
            _jwks_cache = response.json()
        print("🔑 JWKS cached successfully")
    return _jwks_cache


# ==================== MIDDLEWARE ====================

class JWTAuthMiddleware(BaseHTTPMiddleware):
    """
    Starlette middleware that:
      1. Extracts the Bearer token from the Authorization header
      2. Validates JWT signature using Keycloak public keys (JWKS)
      3. Verifies token issuer and expiry
      4. Checks that the user has the required realm role
    """

    async def dispatch(self, request: Request, call_next):
        auth_header = request.headers.get("Authorization", "")

        if not auth_header.startswith("Bearer ") or not auth_header[7:].strip():
            return JSONResponse({"error": "Missing Bearer token"}, status_code=401)

        try:
            jwks = await _get_jwks()
            claims = jwt.decode(
                auth_header[7:].strip(),
                jwks,
                algorithms=["RS256"],
                issuer=ISSUER,
                options={"verify_aud": False, "require_exp": True, "require_iss": True},
            )
        except JWTError:
            return JSONResponse({"error": "Invalid or expired token"}, status_code=401)
        except httpx.HTTPError:
            return JSONResponse({"error": "Unable to retrieve signing keys"}, status_code=503)

        realm_access = claims.get("realm_access", {})
        roles = realm_access.get("roles", []) if isinstance(realm_access, dict) else []
        if not isinstance(roles, list) or REQUIRED_ROLE not in roles:
            return JSONResponse({"error": "Insufficient role", "roles": roles}, status_code=403)

        print(f"Authenticated user: {claims.get('preferred_username')}, roles: {roles}")
        return await call_next(request)