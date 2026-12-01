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


def _build_generate_config(
    *,
    system_prompt: str,
    temperature: float,
    use_search_grounding: bool,
) -> types.GenerateContentConfig:
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
    }
    if use_search_grounding:
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    else:
        config_kwargs["response_mime_type"] = "application/json"
    return types.GenerateContentConfig(**config_kwargs)


_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
)


def generate_structured_json(
    *,
    system_prompt: str,
    user_prompt: str,
    use_search_grounding: bool = False,
    temperature: float = 0.2,
) -> tuple[dict[str, Any], list[SourceCitation]]:
    """Menjalankan generasi Gemini dengan retry otomatis, fallback non-grounding, dan fallback model."""
    settings = get_settings()
    client = get_gemini_client()

    grounding_active = use_search_grounding
    candidate_models = [settings.gemini_model] + [
        m for m in _FALLBACK_MODELS if m != settings.gemini_model
    ]
    model_idx = 0
    last_error: Exception | None = None
    max_attempts = max(len(candidate_models) + 1, settings.gemini_max_retries + 2)

    for attempt in range(1, max_attempts + 1):
        current_model = candidate_models[min(model_idx, len(candidate_models) - 1)]
        try:
            config = _build_generate_config(
                system_prompt=system_prompt,
                temperature=temperature,
                use_search_grounding=grounding_active,
            )
            response = client.models.generate_content(
                model=current_model,
                contents=user_prompt,
                config=config,
            )
            parsed = extract_json_object(response.text or "")
            citations = extract_grounding_citations(response) if grounding_active else []
            return parsed, citations
        except Exception as exc:
            last_error = exc
            err_msg = str(exc)
            logger.warning(
                "Percobaan Gemini ke-%d/%d (model=%s, grounding=%s) gagal: %s",
                attempt,
                max_attempts,
                current_model,
                grounding_active,
                exc,
            )
            if grounding_active and ("429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg):
                logger.warning("Kuota Search Grounding habis; beralih ke mode JSON standar.")
                grounding_active = False
            elif ("503" in err_msg or "UNAVAILABLE" in err_msg or "404" in err_msg) and (
                model_idx + 1 < len(candidate_models)
            ):
                model_idx += 1
                logger.warning("Beralih ke model cadangan: %s", candidate_models[model_idx])

    raise RuntimeError(f"Layanan Gemini gagal setelah {max_attempts} percobaan: {last_error}")