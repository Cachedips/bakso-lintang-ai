"""Wrapper Gemini API (google-genai), ekstraksi JSON bersih, dan sitasi Search Grounding."""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from typing import Any

from google import genai
from google.genai import types

from app.config import get_settings
from app.schemas import SourceCitation

logger = logging.getLogger(__name__)
'/'
''

@lru_cache
def get_gemini_client() -> genai.Client:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY belum diisi di environment / file .env")
    return genai.Client(api_key=settings.gemini_api_key)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Membersihkan markdown code fences dan mengekstrak objek JSON valid."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Respons dari model AI kosong.")

    cleaned = re.sub(r"```(?:json)?\s*|```", "", raw_text, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Respons tidak memuat struktur objek JSON yang valid.")

    json_str = cleaned[start : end + 1]
    parsed = json.loads(json_str)
    if not isinstance(parsed, dict):
        raise ValueError("Root JSON harus berupa objek (dictionary).")
    return parsed


def extract_grounding_citations(response: Any, max_items: int = 5) -> list[SourceCitation]:
    """Mengekstrak daftar judul & URL rujukan dari metadata Google Search Grounding."""
    citations: list[SourceCitation] = []
    seen_urls: set[str] = set()

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return citations

    metadata = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(metadata, "grounding_chunks", None) or []

    for chunk in chunks:
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None) if web else None
        title = getattr(web, "title", None) if web else None
        if uri and uri not in seen_urls:
            seen_urls.add(uri)
            citations.append(
                SourceCitation(
                    judul=(title or uri).strip(),
                    url=uri.strip(),
                )
            )
        if len(citations) >= max_items:
            break

    return citations


def generate_structured_json(
    *,
    system_prompt: str,
    user_prompt: str,
    use_search_grounding: bool = False,
    temperature: float = 0.2,
) -> tuple[dict[str, Any], list[SourceCitation]]:
    """Menjalankan generasi Gemini dengan retry otomatis dan parsing JSON tervalidasi."""
    settings = get_settings()
    client = get_gemini_client()

    tools = [types.Tool(google_search=types.GoogleSearch())] if use_search_grounding else None
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
    }
    if tools:
        config_kwargs["tools"] = tools
    else:
        config_kwargs["response_mime_type"] = "application/json"

    config = types.GenerateContentConfig(**config_kwargs)

    last_error: Exception | None = None
    attempts = max(1, settings.gemini_max_retries + 1)

    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=user_prompt,
                config=config,
            )
            parsed = extract_json_object(response.text or "")
            citations = extract_grounding_citations(response) if use_search_grounding else []
            return parsed, citations
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Percobaan Gemini ke-%d/%d gagal: %s",
                attempt,
                attempts,
                exc,
            )

    raise RuntimeError(f"Layanan Gemini gagal setelah {attempts} percobaan: {last_error}")