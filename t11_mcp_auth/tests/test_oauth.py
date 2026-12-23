import base64
import hashlib
import unittest
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import httpx
from jose import JWTError
from mcp.types import CallToolResult, TextContent
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from t11_mcp_auth.agent.mcp_clients import _oauth_keycloak as oauth_client
from t11_mcp_auth.agent.mcp_clients.oauth_mcp_client import OauthHttpMCPClient
from t11_mcp_auth.mcp_server.auth import oauth


class OAuthMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def endpoint(_request):
            return JSONResponse({"ok": True})

        app = Starlette(routes=[Route("/", endpoint)])
        app.add_middleware(oauth.JWTAuthMiddleware)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_missing_invalid_and_unauthorized_tokens(self):
        response = await self.client.get("/")
        self.assertEqual(response.status_code, 401)

        with patch.object(oauth, "_get_jwks", new_callable=AsyncMock, return_value={}), \
             patch.object(oauth.jwt, "decode", side_effect=JWTError("invalid")):
            response = await self.client.get("/", headers={"Authorization": "Bearer invalid"})
            self.assertEqual(response.status_code, 401)

        with patch.object(oauth, "_get_jwks", new_callable=AsyncMock, return_value={}), \
             patch.object(oauth.jwt, "decode", return_value={"realm_access": {"roles": []}}):
            response = await self.client.get("/", headers={"Authorization": "Bearer valid"})
            self.assertEqual(response.status_code, 403)

        with patch.object(oauth, "_get_jwks", new_callable=AsyncMock, return_value={}), \
             patch.object(oauth.jwt, "decode", return_value={"realm_access": {"roles": oauth.REQUIRED_ROLE}}):
            response = await self.client.get("/", headers={"Authorization": "Bearer valid"})
            self.assertEqual(response.status_code, 403)

    async def test_authorized_token_and_unavailable_jwks(self):
        claims = {"realm_access": {"roles": [oauth.REQUIRED_ROLE]}}
        with patch.object(oauth, "_get_jwks", new_callable=AsyncMock, return_value={}), \
             patch.object(oauth.jwt, "decode", return_value=claims) as decode:
            response = await self.client.get("/", headers={"Authorization": "Bearer valid"})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(decode.call_args.kwargs["options"]["require_exp"])
            self.assertEqual(decode.call_args.kwargs["issuer"], oauth.ISSUER)

        with patch.object(oauth, "_get_jwks", new_callable=AsyncMock,
                          side_effect=httpx.ConnectError("unavailable")):
            response = await self.client.get("/", headers={"Authorization": "Bearer valid"})
            self.assertEqual(response.status_code, 503)


class OAuthTokenTests(unittest.IsolatedAsyncioTestCase):
    def test_pkce_parameters(self):
        verifier, challenge = oauth_client._generate_pkce_pair()
        expected = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode("ascii")).digest()
        ).rstrip(b"=").decode("ascii")
        self.assertEqual(challenge, expected)
        params = parse_qs(urlparse(oauth_client._build_auth_url(challenge, "state")).query)
        self.assertEqual(params["code_challenge"], [challenge])
        self.assertEqual(params["code_challenge_method"], ["S256"])

    async def test_authentication_validates_state_and_stores_tokens(self):
        tokens = {"access_token": "access", "refresh_token": "refresh", "expires_in": 60}

        def callback(holder, ready, started):
            holder.update(code="code", state="expected")
            started.set()
            ready.set()

        manager = oauth_client.OAuthTokenManager()
        with patch.object(oauth_client, "_run_callback_server", side_effect=callback), \
             patch.object(oauth_client, "_generate_pkce_pair", return_value=("verifier", "challenge")), \
             patch.object(oauth_client.secrets, "token_urlsafe", return_value="expected"), \
             patch.object(oauth_client.webbrowser, "open"), \
             patch.object(oauth_client, "_exchange_code_for_tokens", new_callable=AsyncMock,
                          return_value=tokens) as exchange, \
             patch.object(oauth_client.time, "time", return_value=100):
            await manager.authenticate()
            exchange.assert_awaited_once_with("code", "verifier")
            self.assertEqual(await manager.auth_headers(), {"Authorization": "Bearer access"})
            self.assertFalse(manager.is_token_expired())

        with patch.object(oauth_client.time, "time", return_value=131):
            self.assertTrue(manager.is_token_expired())

    async def test_mismatched_state_never_exchanges_code(self):
        def callback(holder, ready, started):
            holder.update(code="code", state="unexpected")
            started.set()
            ready.set()

        manager = oauth_client.OAuthTokenManager()
        with patch.object(oauth_client, "_run_callback_server", side_effect=callback), \
             patch.object(oauth_client, "_generate_pkce_pair", return_value=("verifier", "challenge")), \
             patch.object(oauth_client.secrets, "token_urlsafe", return_value="expected"), \
             patch.object(oauth_client.webbrowser, "open"), \
             patch.object(oauth_client, "_exchange_code_for_tokens", new_callable=AsyncMock) as exchange:
            with self.assertRaisesRegex(RuntimeError, "state mismatch"):
                await manager.authenticate()
            exchange.assert_not_awaited()


class OAuthMCPClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_expiring_token_reconnects_before_tool_call(self):
        client = OauthHttpMCPClient("http://test/mcp")
        client.session = Mock()
        client.session.call_tool = AsyncMock(return_value=CallToolResult(
            content=[TextContent(type="text", text="result")],
        ))
        client.token_manager.is_token_expired = Mock(return_value=True)
        client._reconnect_with_fresh_token = AsyncMock()

        result = await client.call_tool("search", {"query": "example"})

        self.assertEqual(result, "result")
        client._reconnect_with_fresh_token.assert_awaited_once()
        client.session.call_tool.assert_awaited_once_with("search", {"query": "example"})

    async def test_tool_error_is_not_treated_as_success(self):
        client = OauthHttpMCPClient("http://test/mcp")
        client.session = Mock()
        client.session.call_tool = AsyncMock(return_value=CallToolResult(
            content=[TextContent(type="text", text="failed")], isError=True,
        ))
        client.token_manager.is_token_expired = Mock(return_value=False)

        with self.assertRaisesRegex(RuntimeError, "Tool error: failed"):
            await client.call_tool("search", {})

    async def test_refresh_updates_auth_before_closing_old_connection(self):
        client = OauthHttpMCPClient("http://test/mcp")
        client._http_client = httpx.AsyncClient(headers={"Authorization": "Bearer old"})
        old_client = client._http_client
        headers_at_close = []
        client._exit_stack.callback(
            lambda: headers_at_close.append(old_client.headers["Authorization"])
        )
        client.token_manager.refresh = AsyncMock()
        client.token_manager.auth_headers = AsyncMock(
            return_value={"Authorization": "Bearer new"}
        )
        client._connect = AsyncMock()

        try:
            await client._reconnect_with_fresh_token()
            self.assertEqual(headers_at_close, ["Bearer new"])
            client._connect.assert_awaited_once()
        finally:
            await old_client.aclose()


if __name__ == "__main__":
    unittest.main()
