# src/gemini_client.py
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import Optional

from google import genai
from google.genai import types
from google.genai.errors import ServerError, APIError, ClientError


@dataclass
class GeminiConfig:
    model: str = "gemini-1.5-flash"         # fast + usually available
    fallback_model: str = "gemini-1.5-flash" # keep same or set to another
    temperature: float = 0.3
    max_output_tokens: int = 1024


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None):
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY. Put it in your .env or environment.")
        self.client = genai.Client(api_key=api_key)

    def _call_with_retry(self, *, model: str, prompt: str, cfg: GeminiConfig) -> str:
        # Exponential backoff with jitter
        max_attempts = 6
        base = 1.2

        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=cfg.temperature,
                        max_output_tokens=cfg.max_output_tokens,
                    ),
                )

                # Some SDK responses store text on .text
                text = getattr(resp, "text", None)
                if text:
                    return text.strip()

                # Fallback extraction if needed
                if getattr(resp, "candidates", None):
                    parts = []
                    for c in resp.candidates:
                        if c.content and c.content.parts:
                            for p in c.content.parts:
                                if getattr(p, "text", None):
                                    parts.append(p.text)
                    out = "\n".join(parts).strip()
                    if out:
                        return out

                return ""  # no text available

            except ServerError as e:
                # 503 "high demand" lands here
                last_err = e
            except APIError as e:
                # Often includes 429 rate limit or transient 5xx
                last_err = e
            except ClientError as e:
                # Usually not retryable (bad request, auth, etc.)
                raise

            # retry wait (jitter)
            sleep_s = (base ** attempt) + random.uniform(0, 0.6)
            time.sleep(sleep_s)

        # If all attempts failed:
        raise last_err if last_err else RuntimeError("Gemini request failed after retries.")

    def generate_text(self, prompt: str, cfg: GeminiConfig) -> str:
        # Try primary model first
        try:
            return self._call_with_retry(model=cfg.model, prompt=prompt, cfg=cfg)
        except Exception:
            # Fallback model
            if cfg.fallback_model and cfg.fallback_model != cfg.model:
                return self._call_with_retry(model=cfg.fallback_model, prompt=prompt, cfg=cfg)
            raise