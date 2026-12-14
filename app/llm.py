"""Answer generators.

* GeminiLLM      - grounded answer generation with Google Gemini.
* ExtractiveLLM  - offline fallback: returns the most relevant sentences from
                   the retrieved context (no API key needed).
"""
from __future__ import annotations

import logging
import re
import time
from typing import Protocol

from app.config import Settings
from app.vector_store import SearchResult

logger = logging.getLogger("documind")

SYSTEM_PROMPT = """You are DocuMind, an assistant that answers questions ONLY from the provided context.
Rules:
1. Use only the information inside <context>. Do not use outside knowledge.
2. Cite sources inline using their tags, e.g. [1] or [2][3].
3. If the context does not contain the answer, reply exactly:
   "I couldn't find this in the uploaded documents."
4. Be concise and factual. Use bullet points for lists."""


def format_context(results: list[SearchResult]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        page = f", page {r.chunk.page}" if r.chunk.page else ""
        blocks.append(f"[{i}] (source: {r.chunk.source}{page})\n{r.chunk.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, results: list[SearchResult], history: list[dict] | None = None) -> str:
    convo = ""
    if history:
        turns = [f"{t.get('role', 'user').upper()}: {t.get('content', '')}" for t in history[-6:]]
        convo = "<history>\n" + "\n".join(turns) + "\n</history>\n\n"
    context = format_context(results)
    return f"{SYSTEM_PROMPT}\n\n{convo}<context>\n{context}\n</context>\n\nQuestion: {question}\nAnswer:"


class LLM(Protocol):
    name: str

    def generate(self, question: str, results: list[SearchResult], history: list[dict] | None = None) -> str: ...


# Words that mark models which cannot do plain text chat
_EXCLUDE = ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "learnlm",
            "gemma", "imagen", "veo", "vision", "aqa", "native")


def pick_best_model(models) -> str | None:
    """Choose the best chat model from (name, supported_actions) pairs.

    Preference: Flash family > Pro, non-"lite", stable (not preview/exp), then highest version.
    """
    ranked = []
    for name, actions in models:
        short = name.split("/")[-1]
        if "generateContent" not in (actions or []) or not short.startswith("gemini-"):
            continue
        if any(x in short for x in _EXCLUDE):
            continue
        m = re.match(r"gemini-(\d+(?:\.\d+)?)-(flash|pro)(-lite)?", short)
        if not m:
            continue
        stable = not any(x in short for x in ("preview", "exp", "latest"))
        ranked.append(((m.group(2) == "flash", not m.group(3), stable, float(m.group(1))), name))
    return max(ranked)[1] if ranked else None


class GeminiLLM:
    """Gemini answer generator that finds a working model by itself.

    * Unknown/retired model (404) -> asks the API which models exist and picks the best one.
    * Temporary errors (429/5xx) and network timeouts -> retried, but never longer than
      ``deadline_s`` seconds in total, so the app can never hang; the caller then falls back.
    """

    def __init__(self, api_key: str, model: str = "auto", timeout_s: int = 25, deadline_s: int = 45):
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self._model = None if model in ("", "auto") else model
        self._deadline_s = deadline_s
        self._fast_thinking = True  # ask the model to think briefly -> much faster answers
        self.name = f"gemini:{self._model or 'auto'}"

    def _discover(self) -> str:
        models = [(m.name, m.supported_actions) for m in self._client.models.list()]
        best = pick_best_model(models)
        if not best:
            raise RuntimeError("No Gemini chat model is available for this API key.")
        logger.info("Auto-selected Gemini model: %s", best)
        return best

    def _config(self):
        if not self._fast_thinking:
            return None
        from google.genai import types

        return types.GenerateContentConfig(
            temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )

    def _call(self, prompt: str) -> str:
        response = self._client.models.generate_content(model=self._model, contents=prompt, config=self._config())
        return (response.text or "").strip()

    def generate(self, question: str, results: list[SearchResult], history: list[dict] | None = None) -> str:
        from google.genai import errors

        started = time.monotonic()
        deadline = started + self._deadline_s
        prompt = build_prompt(question, results, history)
        discovered = False
        last_exc: Exception = TimeoutError(f"Gemini did not answer within {self._deadline_s} seconds")

        for attempt in range(5):
            if time.monotonic() >= deadline:
                break
            try:
                if self._model is None:
                    self._model = self._discover()
                text = self._call(prompt)
                self.name = f"gemini:{self._model.split('/')[-1]}"
                logger.info("Gemini %s answered in %.1fs", self._model, time.monotonic() - started)
                return text
            except errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                logger.warning("Gemini attempt %d failed after %.1fs: HTTP %s", attempt + 1,
                               time.monotonic() - started, code)
                if code == 400 and self._fast_thinking:
                    # this model does not accept the "thinking level" option -> retry without it
                    self._fast_thinking = False
                    continue
                if code in (400, 404) and not discovered:
                    # model name unknown / retired -> ask the API what is available
                    discovered = True
                    self._model = None
                    continue
                if code in (429, 500, 502, 503, 504):
                    wait = 2 * (attempt + 1)
                    if time.monotonic() + wait >= deadline:
                        break
                    time.sleep(wait)
                    continue
                raise
            except Exception as exc:  # network error / request timeout
                last_exc = exc
                logger.warning("Gemini attempt %d failed after %.1fs: %s", attempt + 1,
                               time.monotonic() - started, type(exc).__name__)
        raise last_exc


_WORD = re.compile(r"[a-z0-9]+")


class ExtractiveLLM:
    """Picks the sentences that best overlap with the question."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, results: list[SearchResult], history: list[dict] | None = None) -> str:
        q_terms = {w for w in _WORD.findall(question.lower()) if len(w) > 2}
        scored: list[tuple[float, int, str]] = []
        for idx, r in enumerate(results, start=1):
            for sent in re.split(r"(?<=[.!?])\s+|\n+", r.chunk.text):
                sent = sent.strip(" -*#")
                if len(sent) < 20:
                    continue
                terms = set(_WORD.findall(sent.lower()))
                overlap = len(q_terms & terms)
                if overlap:
                    scored.append((overlap + r.score, idx, sent))
        if not scored:
            return "I couldn't find this in the uploaded documents."
        scored.sort(key=lambda x: -x[0])
        lines = [f"- {s} [{i}]" for _, i, s in scored[: self.max_sentences]]
        return "Most relevant passages from your documents:\n" + "\n".join(lines)


def build_llm(settings: Settings) -> LLM:
    if settings.use_gemini_llm:
        return GeminiLLM(settings.gemini_api_key, settings.gemini_chat_model,
                         settings.gemini_timeout_s, settings.gemini_deadline_s)
    return ExtractiveLLM()
