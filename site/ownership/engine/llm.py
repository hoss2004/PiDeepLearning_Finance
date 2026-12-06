"""LLM access. This is the ONLY file that talks to a model.

You don't train an LLM to use one: you call an existing model (free API tier,
or an open-weight model you run yourself on Kaggle) and force its answer into a
JSON schema. Pick a backend with environment variables:

  LLM_PROVIDER = ollama | vllm | groq | gemini | openrouter | openai_compat | anthropic | fake
  LLM_MODEL    = model name/tag for that provider
  LLM_API_KEY  = key for hosted free tiers (not needed for ollama / vllm)
  LLM_BASE_URL = override the endpoint (any OpenAI-compatible server works)
  LLM_RPM      = max requests per minute (respect free-tier limits)
  LLM_CACHE    = folder for the response cache (makes Kaggle runs resumable)
  LLM_TIMEOUT = seconds per request (Ollama; default 600: keep it above LLM_NUM_PREDICT / tokens per second)
  LLM_EXTRA_BODY = JSON merged into each request, e.g. '{"chat_template_kwargs":{"enable_thinking":false}}'
                   (Ollama: '{"think": false}' for Qwen3; LLM_NUM_CTX, LLM_NUM_PREDICT = context / output tokens)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests

PRESETS = {
    # run-it-yourself (free, on Kaggle GPUs or your own machine)
    "ollama":     {"base_url": "http://localhost:11434", "model": "gemma4:26b", "key_env": None},
    "vllm":       {"base_url": "http://localhost:8000/v1", "model": None, "key_env": None},
    # hosted free tiers (need a free key; check current limits/terms in each console)
    "groq":       {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b", "key_env": "GROQ_API_KEY"},
    "gemini":     {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": None, "key_env": "GEMINI_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": None, "key_env": "OPENROUTER_API_KEY"},
    "openai_compat": {"base_url": None, "model": None, "key_env": None},
}


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# JSON helpers: small/open models often wrap JSON in prose, fences or <think>
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")              # outermost {...} by bracket matching
    if start >= 0:
        depth, in_str, esc = 0, False, False
        for i, ch in enumerate(text[start:], start):
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:i + 1])
    salvaged = salvage_list(text)
    if salvaged is not None:
        return salvaged
    raise ValueError(f"no JSON object found in model output ({len(text)} chars: {text[:200]!r}...{text[-200:]!r})")


def salvage_list(text: str, key: str = "relations") -> dict | None:
    """An answer cut by the output cap ('{"relations":[{...},{...},{"quote":"Attijari Le'): keep the complete items of
    the list (each a full {...}); None when there is not even one. Marked "_truncated"."""
    m = re.search(r'\{\s*"' + key + r'"\s*:\s*\[', text)
    if not m:
        return None
    items, i = [], m.end()
    while True:
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text) or text[i] != "{":
            break
        depth, in_str, esc, end = 0, False, False, None
        for j in range(i, len(text)):
            ch = text[j]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end is None:
            break
        try:
            items.append(json.loads(text[i:end]))
        except json.JSONDecodeError:
            break
        i = end
    return {key: items, "_truncated": True} if items else None


def check_required(obj: Any, schema: dict) -> None:
    """Light validation: required keys and types at each level (no extra deps)."""
    if schema.get("type") == "object" or "properties" in schema:
        if not isinstance(obj, dict):
            raise ValueError(f"expected object, got {type(obj).__name__}")
        for k in schema.get("required", []):
            if k not in obj:
                raise ValueError(f"missing required key '{k}'")
        for k, sub in schema.get("properties", {}).items():
            if k in obj and obj[k] is not None:
                check_required(obj[k], sub)
    elif schema.get("type") == "array":
        if not isinstance(obj, list):
            raise ValueError("expected array")
        for item in obj:
            check_required(item, schema.get("items", {}))


def schema_prompt(user: str, schema: dict) -> str:
    return (f"{user}\n\nRespond with ONE JSON object only (no prose, no markdown) that matches this JSON schema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}")


class _RateLimiter:
    def __init__(self, rpm: float | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.lock, self.next_t = threading.Lock(), 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            if now < self.next_t:
                time.sleep(self.next_t - now)
            self.next_t = max(now, self.next_t) + self.interval


def _post(url, payload, headers, timeout, max_retries=6, retry_timeouts=True):
    """POST with backoff on 429/5xx (free tiers throttle often). retry_timeouts=False (local Ollama): a read timeout is
    raised at once - the same prompt at temperature 0 would run as long again (full run 2026-11-08: 272 timeouts x 10 min,
    each retried up to 6 times, used about half of the session's GPU time)."""
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=timeout)
        except requests.Timeout as e:
            if not retry_timeouts or attempt == max_retries - 1:
                raise LLMError(f"timeout after {timeout} s: {e}") from e
            time.sleep(min(60, 2 ** attempt))
            continue
        except requests.RequestException as e:
            if attempt == max_retries - 1:
                raise LLMError(f"network error: {e}") from e
            time.sleep(min(60, 2 ** attempt))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("retry-after", 0) or 0) or min(60, 2 ** attempt)
            time.sleep(wait)
            continue
        return r
    raise LLMError(f"gave up after {max_retries} retries (last status {r.status_code}): {r.text[:300]}")


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class OpenAICompatLLM:
    """Any OpenAI-compatible chat endpoint: vLLM, llama.cpp server, LM Studio,
    Groq, Gemini (OpenAI endpoint), OpenRouter, Ollama's /v1, ...

    Tries strict JSON-schema output first, then falls back to plain JSON mode,
    then to prompt-only, remembering what the server accepts."""

    MODES = ("json_schema", "json_object", "prompt")

    def __init__(self, base_url: str, model: str, api_key: str | None = None, rpm: float | None = None,
                 temperature: float = 0.0, max_tokens: int = 4096, timeout: int = 300, extra_body: dict | None = None):
        if not base_url or not model:
            raise LLMError("OpenAICompatLLM needs base_url and model (set LLM_BASE_URL / LLM_MODEL)")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.name = model, model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.limiter = _RateLimiter(rpm)
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.extra_body = extra_body or {}
        self.mode_idx = 0

    def _payload(self, system, user, schema, tool_name, mode):
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": schema_prompt(user, schema)}], **self.extra_body}
        if mode == "json_schema":
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": tool_name, "schema": schema, "strict": False}}
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _chat(self, system, user, schema, tool_name) -> str:
        while True:
            mode = self.MODES[self.mode_idx]
            self.limiter.wait()
            r = _post(self.url, self._payload(system, user, schema, tool_name, mode), self.headers, self.timeout)
            if r.status_code == 400 and mode != "prompt" and re.search(r"response_format|json_schema|schema|json", r.text, re.I):
                self.mode_idx += 1          # server doesn't support this mode: degrade and remember
                continue
            if r.status_code != 200:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            msg = r.json()["choices"][0]["message"]
            return msg.get("content") or ""

    def tool_chat(self, messages: list[dict], tools: list[dict], max_tokens: int | None = None,
                  tool_choice: str = "auto") -> dict:
        """One turn of a conversation where the model may call tools (OpenAI function-calling format, also spoken by
        Ollama's /v1, Groq, Gemini's OpenAI endpoint, OpenRouter). Returns {"content", "tool_calls": [{"id", "name",
        "arguments": dict}], "message": the assistant message to append to `messages`}."""
        payload = {"model": self.model, "temperature": getattr(self, "temperature", 0.0),
                   "max_tokens": max_tokens or getattr(self, "max_tokens", 4096), "messages": messages,
                   "tools": tools, "tool_choice": tool_choice, **getattr(self, "extra_body", {})}
        url = getattr(self, "tools_url", None) or self.url
        self.limiter.wait()
        r = _post(url, payload, self.headers, self.timeout)
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:400]}")
        msg = r.json()["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            raw = c.get("function", {}).get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except json.JSONDecodeError:
                args = {"_unparsed": raw}
            calls.append({"id": c.get("id") or f"call_{len(calls)}", "name": c["function"]["name"], "arguments": args})
        keep = {"role": "assistant", "content": msg.get("content") or ""}
        if calls:
            keep["tool_calls"] = [{"id": c["id"], "type": "function",
                                   "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                  for c in calls]
        return {"content": msg.get("content") or "", "tool_calls": calls, "message": keep}

    def structured(self, system: str, user: str, schema: dict, tool_name: str) -> dict:
        text = self._chat(system, user, schema, tool_name)
        try:
            obj = extract_json(text)
            check_required(obj, schema)
            return obj
        except (ValueError, json.JSONDecodeError) as e:
            # one repair attempt: show the model its own output and the error
            fix = (f"{user}\n\nYour previous answer was not valid ({e}). Previous answer:\n{text[:4000]}\n\n"
                   f"Return the corrected JSON only.")
            obj = extract_json(self._chat(system, fix, schema, tool_name))
            check_required(obj, schema)
            return obj


class OllamaLLM(OpenAICompatLLM):
    """Ollama's native API: `format` takes a JSON schema and constrains decoding
    with a grammar, which is the most reliable option for small local models."""

    def __init__(self, base_url: str, model: str, rpm: float | None = None, num_ctx: int = 8192,
                 timeout: int = 600, extra_body: dict | None = None):
        self.url = base_url.rstrip("/") + "/api/chat"
        self.tools_url = base_url.rstrip("/") + "/v1/chat/completions"     # tool calls: Ollama's OpenAI-compatible route
        self.model, self.name = model, f"ollama:{model}"
        self.headers = {"Content-Type": "application/json"}
        self.limiter, self.timeout = _RateLimiter(rpm), timeout
        self.num_ctx, self.extra_body = num_ctx, extra_body or {}

    def _chat(self, system, user, schema, tool_name) -> str:
        payload = {"model": self.model, "stream": False, "format": schema,
                   "options": {"temperature": 0, "num_ctx": self.num_ctx,
                               "num_predict": int(os.environ.get("LLM_NUM_PREDICT", 4096))},
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": schema_prompt(user, schema)}], **self.extra_body}
        self.limiter.wait()
        r = _post(self.url, payload, self.headers, self.timeout, retry_timeouts=False)
        if r.status_code == 400 and "think" in payload and "think" in r.text.lower():
            payload.pop("think")                         # model without a thinking switch: ask again without it
            self.extra_body = {k: v for k, v in self.extra_body.items() if k != "think"}
            r = _post(self.url, payload, self.headers, self.timeout, retry_timeouts=False)
        if r.status_code != 200:
            raise LLMError(f"Ollama HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        content = j["message"].get("content") or ""
        if not content.strip() and j.get("done_reason") == "length":
            # thinking models: the reasoning used the whole output budget before any JSON (raise LLM_NUM_PREDICT)
            raise LLMError(f"output budget used up before the answer (thinking {len(j['message'].get('thinking') or '')} "
                           f"chars, num_predict {payload['options']['num_predict']})")
        return content


class AnthropicLLM:
    """Optional paid backend (needs ANTHROPIC_API_KEY)."""

    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
        self.name = self.model

    def structured(self, system, user, schema, tool_name):
        resp = self.client.messages.create(
            model=self.model, max_tokens=4096, system=system,
            messages=[{"role": "user", "content": user}],
            tools=[{"name": tool_name, "description": "Return the result.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": tool_name})
        for block in resp.content:
            if block.type == "tool_use":
                return block.input
        raise LLMError("model returned no structured output")


class FakeLLM:
    """Offline stand-in so the demo runs with no model at all. NOT a real extractor."""
    name = "fake-llm"

    def structured(self, system, user, schema, tool_name):
        if tool_name == "map_columns":
            return self._map_columns(user)
        if tool_name == "extract_claims":
            return self._extract(user)
        raise ValueError(tool_name)

    @staticmethod
    def _map_columns(user):
        cols = json.loads(user.split("COLUMNS:", 1)[1].split("\n", 1)[0])
        low = {c: c.lower() for c in cols}
        pick = lambda *keys: next((c for c, l in low.items() if any(k in l for k in keys)), None)
        if pick("identifiant", "matricule") and pick("dénomination", "denomination", "raison"):
            return {"record_type": "entity_registry", "predicate": None, "value_is_fraction": False, "notes": "",
                    "columns": {"entity_name": pick("dénomination", "denomination", "raison"),
                                "registry_id": pick("identifiant", "matricule"), "legal_form": pick("forme"),
                                "address": pick("adresse")}}
        if pick("actionnaire", "holder"):
            return {"record_type": "shareholding", "predicate": "OWNS", "value_is_fraction": False, "notes": "",
                    "columns": {"subject_name": pick("actionnaire", "holder"),
                                "object_name": pick("société", "societe", "emetteur"), "value": pick("%", "pourcentage"),
                                "shares": pick("nombre"), "valid_as_of": pick("date")}}
        if pick("administrateur", "dirigeant"):
            return {"record_type": "board", "predicate": "DIRECTOR_OF", "value_is_fraction": False, "notes": "",
                    "columns": {"subject_name": pick("administrateur", "dirigeant"),
                                "object_name": pick("company", "société", "societe"),
                                "role": pick("qualité", "qualite", "role"), "valid_as_of": pick("année", "annee", "date")}}
        return {"record_type": "other", "predicate": None, "value_is_fraction": False, "notes": "", "columns": {}}

    @staticmethod
    def _extract(user):
        if "PAGE TEXT:" not in user:          # JORT notice: crude 'X : N parts' reader
            text = user.split("TEXT:", 1)[-1]
            comp = re.search(r"Soci[ée]t[ée] ([A-Z][A-Z0-9 ]+?) (?:SARL|SA|S\.A)", text)
            total = re.search(r"divis[ée] en ([\d ]+) parts", text)
            claims = []
            for m in re.finditer(r"((?:la soci[ée]t[ée] [A-Z][A-Z ]+?(?: SA)?)|M\. [A-Z][a-z]+ [A-Z][\w ]+?) : (\d+) parts", text):
                if comp and total:
                    claims.append({"subject_name": m.group(1).replace("la société ", ""), "subject_kind": "unknown",
                                   "predicate": "OWNS", "object_name": comp.group(1).strip(),
                                   "value": round(100 * int(m.group(2)) / int(total.group(1).replace(" ", "")), 2),
                                   "unit": "pct_capital", "role": "at incorporation", "valid_as_of": None,
                                   "evidence_quote": m.group(0)})
            return {"claims": claims}
        page = user.split("PAGE TEXT:", 1)[1]
        issuer = re.search(r"ISSUER: (.+)", user).group(1).strip()
        asof = re.search(r"(\d{2})/(\d{2})/(\d{4})", page)
        asof = f"{asof.group(3)}-{asof.group(2)}-{asof.group(1)}" if asof else None
        subsidiaries = "filiale" in page.lower() or "participation" in page.lower()
        claims = []
        for line in page.splitlines():
            m = re.match(r"\s*(.+?)\s{2,}([\d.,]+)\s*%\s*$", line)
            if not m or m.group(1).lower().startswith("total"):
                continue
            name, pct = m.group(1).strip(), float(m.group(2).replace(",", "."))
            kind = "public_float" if "public" in name.lower() else ("person" if re.match(r"^(M\.|Mme|Mr)", name) else "company")
            subj, obj = (issuer, name) if subsidiaries else (name, issuer)
            claims.append({"subject_name": subj, "subject_kind": "company" if subsidiaries else kind,
                           "predicate": "OWNS", "object_name": obj, "value": pct, "unit": "pct_capital",
                           "valid_as_of": asof, "evidence_quote": line.strip()})
        return {"claims": claims}


# ---------------------------------------------------------------------------
# Disk cache: identical prompt -> stored answer. Makes Kaggle runs resumable
# (12 h sessions) and lets you re-run validation/graph steps for free.
# ---------------------------------------------------------------------------

class CachedLLM:
    def __init__(self, inner, cache_dir: str | Path):
        self.inner, self.name = inner, inner.name
        self.path = Path(cache_dir) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', inner.name)}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mem, self.lock = {}, threading.Lock()
        self.hits = self.misses = 0
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.mem[rec["k"]] = rec["v"]
                except (json.JSONDecodeError, KeyError):
                    continue        # tolerate a half-written last line after a crash

    def tool_chat(self, messages, tools, max_tokens=None, tool_choice="auto"):     # conversations are not cached
        return self.inner.tool_chat(messages, tools, max_tokens, tool_choice)

    def structured(self, system, user, schema, tool_name):
        k = hashlib.sha256(json.dumps([self.inner.name, tool_name, system, user], ensure_ascii=False).encode()).hexdigest()
        if k in self.mem:
            self.hits += 1
            return self.mem[k]
        self.misses += 1
        v = self.inner.structured(system, user, schema, tool_name)
        with self.lock:
            self.mem[k] = v
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
        return v


def get_llm() -> Any:
    provider = os.environ.get("LLM_PROVIDER", "").lower() or ("anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "fake")
    extra = json.loads(os.environ.get("LLM_EXTRA_BODY", "{}") or "{}")
    rpm = float(os.environ["LLM_RPM"]) if os.environ.get("LLM_RPM") else None

    if provider == "fake":
        llm = FakeLLM()
    elif provider == "anthropic":
        llm = AnthropicLLM()
    elif provider in PRESETS:
        p = PRESETS[provider]
        base = os.environ.get("LLM_BASE_URL") or p["base_url"]
        model = os.environ.get("LLM_MODEL") or p["model"]
        if not model:
            raise LLMError(f"set LLM_MODEL for provider '{provider}'")
        key = os.environ.get("LLM_API_KEY") or (os.environ.get(p["key_env"]) if p["key_env"] else None)
        if p["key_env"] and not key:
            raise LLMError(f"provider '{provider}' needs LLM_API_KEY or {p['key_env']}")
        if provider == "ollama":
            llm = OllamaLLM(base, model, rpm=rpm, num_ctx=int(os.environ.get("LLM_NUM_CTX", 8192)), extra_body=extra,
                            timeout=int(os.environ.get("LLM_TIMEOUT", 600)))
        else:
            llm = OpenAICompatLLM(base, model, api_key=key, rpm=rpm, extra_body=extra)
    else:
        raise LLMError(f"unknown LLM_PROVIDER '{provider}'")

    cache = os.environ.get("LLM_CACHE", "llm_cache")
    return CachedLLM(llm, cache) if cache and provider != "fake" else llm
