"""Find out which Gemini models work (and how fast) with YOUR API key.

Run inside Docker:   docker compose exec api python -m app.check_gemini
Run locally:         python -m app.check_gemini
"""
from __future__ import annotations

import re
import time

from app.config import get_settings
from app.llm import _EXCLUDE


def main() -> None:
    from google import genai
    from google.genai import types

    settings = get_settings()
    if not settings.gemini_api_key:
        print("No GEMINI_API_KEY found. Put it in your .env file first.")
        return

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=30_000))
    print("Asking Google which models your key can use...\n")
    names = []
    for m in client.models.list():
        short = m.name.split("/")[-1]
        if "generateContent" not in (m.supported_actions or []) or not short.startswith("gemini-"):
            continue
        if any(x in short for x in _EXCLUDE) or not re.match(r"gemini-\d", short):
            continue
        names.append(short)
    names = sorted(set(names))
    print(f"{len(names)} chat models available:\n  " + "\n  ".join(names) + "\n")

    # test the fast "flash" family: most useful for a document assistant
    candidates = [n for n in names if "flash" in n and "preview" not in n and "exp" not in n][-6:]
    print("Testing speed with a tiny question (max 30 s each)...\n")
    results = []
    for name in candidates:
        start = time.perf_counter()
        try:
            r = client.models.generate_content(model=name, contents="Reply with the single word: OK")
            secs = time.perf_counter() - start
            print(f"  OK     {secs:5.1f}s  {name}   -> {(r.text or '').strip()[:20]!r}")
            results.append((secs, name))
        except Exception as exc:  # noqa: BLE001 - we want to show any problem
            secs = time.perf_counter() - start
            print(f"  FAIL   {secs:5.1f}s  {name}   -> {type(exc).__name__}: {str(exc)[:90]}")

    print()
    if results:
        results.sort()
        print("Fastest working model:", results[0][1])
        print("\nAdd this line to your .env file, then restart:\n")
        print(f"GEMINI_CHAT_MODEL={results[0][1]}")
    else:
        print("No model answered. Likely causes: wrong API key, no internet from Docker, or quota used up.")


if __name__ == "__main__":
    main()
