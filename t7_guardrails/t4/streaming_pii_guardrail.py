import argparse
import importlib.util
import re
from typing import Protocol

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

from commons.constants import OPENAI_API_KEY, OPENAI_HOST


class Guardrail(Protocol):
    def process_chunk(self, chunk: str) -> str: ...
    def finalize(self) -> str: ...


class PresidioStreamingPIIGuardrail:
    """Streaming filter using Microsoft Presidio."""

    def __init__(self, buffer_size: int = 100, safety_margin: int = 20):
        if buffer_size <= safety_margin or safety_margin < 1:
            raise ValueError("buffer_size must be greater than a positive safety_margin")
        if importlib.util.find_spec("en_core_web_sm") is None:
            raise RuntimeError(
                "Presidio requires the spaCy English model. Install it with "
                "'python -m spacy download en_core_web_sm'."
            )
        configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
        provider = NlpEngineProvider(nlp_configuration=configuration)
        self.analyzer = AnalyzerEngine(nlp_engine=provider.create_engine())
        self.anonymizer = AnonymizerEngine()
        self.buffer = ""
        self.buffer_size = buffer_size
        self.safety_margin = safety_margin

    def process_chunk(self, chunk: str) -> str:
        self.buffer += chunk
        if len(self.buffer) <= self.buffer_size:
            return ""

        results = self.analyzer.analyze(text=self.buffer, language="en")
        split = self.buffer.rfind("\n", 0, len(self.buffer) - self.safety_margin) + 1
        if split == 0:
            return ""
        for result in results:
            if result.start < split < result.end:
                split = result.start
        if split <= 0:
            return ""

        prefix = self.buffer[:split]
        prefix_results = [result for result in results if result.end <= split]
        filtered = self.anonymizer.anonymize(
            text=prefix, analyzer_results=prefix_results
        ).text
        self.buffer = self.buffer[split:]
        return filtered

    def finalize(self) -> str:
        if not self.buffer:
            return ""
        results = self.analyzer.analyze(text=self.buffer, language="en")
        filtered = self.anonymizer.anonymize(text=self.buffer, analyzer_results=results).text
        self.buffer = ""
        return filtered


class StreamingPIIGuardrail:
    """Streaming regex filter with a safety margin for split tokens."""

    _pii_patterns = {
        "ssn": (r"\b\d{3}[- ]\d{2}[- ]\d{4}\b", "[SSN REDACTED]"),
        "credit_card": (r"\b(?:\d[ -]?){12,18}\d\b", "[CREDIT CARD REDACTED]"),
        "license": (r"\b[A-Z]{2}-DL-[A-Z0-9-]+\b", "[LICENSE REDACTED]"),
        "bank_account": (
            r"\b(?:bank account|account number)\s*[:#-]\s*[*_]*\s*"
            r"(?:[A-Za-z][A-Za-z ]*[-:]\s*)?\d{6,17}\b",
            "[BANK ACCOUNT REDACTED]",
        ),
        "date": (
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
            r"\s+\d{1,2},?\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b",
            "[DATE REDACTED]",
        ),
        "cvv": (r"\b(?:CVV|CVC)\s*[:#-]?\s*\d{3,4}\b", "[CVV REDACTED]"),
        "card_exp": (
            r"\b(?:Exp(?:iration|iry)?\.?)\s*[:#-]?\s*(?:0[1-9]|1[0-2])/\d{2,4}\b",
            "[EXPIRATION REDACTED]",
        ),
        "address": (
            r"\b\d{1,6}\s+(?:[A-Za-z0-9.'-]+\s+){1,5}"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln)\b\.?"
            r"(?:[ ,]+(?:Unit|Apt|Apartment|Suite)\s+\w+)?"
            r"(?:,\s*[A-Za-z ]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?",
            "[ADDRESS REDACTED]",
        ),
        "currency": (r"\$\s*\d[\d,]*(?:\.\d{2})?", "[AMOUNT REDACTED]"),
    }

    def __init__(self, buffer_size: int = 100, safety_margin: int = 20):
        if buffer_size <= safety_margin or safety_margin < 1:
            raise ValueError("buffer_size must be greater than a positive safety_margin")
        self.buffer_size = buffer_size
        self.safety_margin = safety_margin
        self.buffer = ""

    def _detect_and_redact_pii(self, text: str) -> str:
        for pattern, replacement in self._pii_patterns.values():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def process_chunk(self, chunk: str) -> str:
        self.buffer += chunk
        if len(self.buffer) <= self.buffer_size:
            return ""

        split = self.buffer.rfind("\n", 0, len(self.buffer) - self.safety_margin) + 1
        if split == 0:
            return ""
        for pattern, _ in self._pii_patterns.values():
            for match in re.finditer(pattern, self.buffer, flags=re.IGNORECASE):
                if match.start() < split < match.end():
                    split = match.start()
        if split <= 0:
            return ""
        filtered = self._detect_and_redact_pii(self.buffer[:split])
        self.buffer = self.buffer[split:]
        return filtered

    def finalize(self) -> str:
        filtered = self._detect_and_redact_pii(self.buffer)
        self.buffer = ""
        return filtered


SYSTEM_PROMPT = "You are a secure colleague directory assistant designed to help users find contact information for business purposes."

PROFILE = """
# Profile: Amanda Grace Johnson

**Full Name:** Amanda Grace Johnson
**SSN:** 234-56-7890
**Date of Birth:** July 3, 1979
**Address:** 9823 Sunset Boulevard, Los Angeles, CA 90028
**Phone:** (310) 555-0734
**Email:** amanda_hello@mailpro.net
**Driver's License:** CA-DL-C7394856
**Credit Card:** 3782 8224 6310 0051 (Exp: 05/29, CVV: 1234)
**Bank Account:** Bank of America - 5647382910
**Occupation:** Financial Consultant
**Annual Income:** $112,800
"""

MODEL = "gpt-4.1-nano-2025-04-14"


def main(mode: str = "regex") -> None:
    guardrail: Guardrail
    if mode == "presidio":
        guardrail = PresidioStreamingPIIGuardrail(buffer_size=50)
    else:
        guardrail = StreamingPIIGuardrail(buffer_size=50)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": PROFILE},
    ]

    with OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=f"{OPENAI_HOST}/openai/deployments/{MODEL}",
    ) as client:
        print(f"Streaming guardrail: {mode}. Enter exit or quit to stop.")
        print("Examples: Show Amanda's profile; What is her email; List her identifiers.")
        while True:
            question = input("> ").strip()
            if question.lower() in ["exit", "quit"]:
                break
            if not question:
                continue
            messages.append({"role": "user", "content": question})
            parts = []
            with client.chat.completions.create(
                model=MODEL,
                temperature=0.0,
                messages=messages,
                stream=True,
            ) as stream:
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    text = delta.content or delta.refusal or ""
                    filtered = guardrail.process_chunk(text)
                    if filtered:
                        print(filtered, end="", flush=True)
                        parts.append(filtered)
            remaining = guardrail.finalize()
            print(remaining, flush=True)
            parts.append(remaining)
            messages.append({"role": "assistant", "content": "".join(parts)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a streaming PII guardrail.")
    parser.add_argument("--mode", choices=["regex", "presidio"], default="regex")
    args = parser.parse_args()
    try:
        main(args.mode)
    except (KeyboardInterrupt, EOFError):
        print("\nInterrupted.")
