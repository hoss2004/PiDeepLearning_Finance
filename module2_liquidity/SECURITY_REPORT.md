# Security Audit Report (T0)

## Working Tree Secret Scan
Patterns scanned across code files: `sk-or-`, `AIza`, `api_key`, `secret`.
No hardcoded secret values exist in the working tree; all matches are env-var / config lookups:
- `check_gemini.py:5` (`os.environ.get`)
- `extract_one.py:13,15,18` (`os.environ.get("OPENROUTER_API_KEY")`)
- `llm_client.py:75-84,106-131,170` (`os.environ.get` / `KEY_FILE` / OpenAI client init)
- `llm_judge.py:30,102` (`get_api_key`)

## Git History Scan
- `git log -S"sk-or-" --oneline`: `f54eecb Initial commit: Multimodal project` (contains historical hardcoded OpenRouter key in `extract_one.py`; key must be rotated/revoked externally).
- `git log -S"AIza" --oneline`: no matches.

## `.gitignore` Coverage
Verified `.gitignore` excludes `.env`, `.env.*`, `gemini_key.txt`, and `*.key`.
