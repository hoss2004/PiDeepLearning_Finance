"""Unified multi-provider LLM/VLM client (Ollama local, Gemini, OpenAI, OpenRouter).

Supports:
- Strict Pydantic structured outputs (`generate_structured`)
- Vision inputs (PIL images) for both Gemini and OpenAI-compatible endpoints (Ollama gemma3:4b)
- Tool-calling loop (`run_tool_loop`) using native declarations on Gemini and
  structured ReAct JSON tool-calling on Ollama/OpenAI-compatible models so
  models without native function-calling (like gemma3:4b) still call Python tools reliably.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from .config import ROOT

T = TypeVar("T", bound=BaseModel)

Provider = Literal["ollama", "gemini", "openai", "openrouter"]

DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]
DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENROUTER_MODEL = "qwen/qwen2.5-vl-72b-instruct"

KEY_FILE = ROOT / "gemini_key.txt"
TIMEOUT_S = 120.0

_GEMINI_CLIENT: Any = None
_OAI_CLIENTS: dict[str, OpenAI] = {}
_DEAD_MODELS: set[str] = set()
_AUTH_DISABLED = False


class BudgetExceeded(RuntimeError):
    """Raised when the configured LLM call budget is exhausted."""


class LLMAuthError(RuntimeError):
    """Raised on fatal authentication or permission errors."""


@dataclass
class CallBudget:
    """Tracks LLM/VLM calls across a script run."""

    max_calls: int | None = None
    used: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def consume(self, label: str = "") -> None:
        if self.max_calls is not None and self.used >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget ({self.max_calls}) exhausted")
        self.used += 1
        if label:
            self.history.append({"call": self.used, "label": label})


def get_api_key(provider: str = "gemini") -> str | None:
    if provider == "ollama":
        return "ollama"
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY")
    if provider == "openrouter":
        return os.environ.get("OPENROUTER_API_KEY")
    return (
        os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or (KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.exists() else None)
    )


def default_model_for(provider: str) -> str:
    if provider == "ollama":
        return os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    if provider == "openai":
        return DEFAULT_OPENAI_MODEL
    if provider == "openrouter":
        return DEFAULT_OPENROUTER_MODEL
    return DEFAULT_GEMINI_MODELS[0]


def _get_gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT
    from google import genai
    from google.genai import types

    key = get_api_key("gemini")
    if not key:
        raise LLMAuthError("No Gemini API key found (set GOOGLE_API_KEY or GEMINI_API_KEY)")
    _GEMINI_CLIENT = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=int(TIMEOUT_S * 1000)),
    )
    return _GEMINI_CLIENT


def _get_oai_client(provider: str) -> OpenAI:
    if provider in _OAI_CLIENTS:
        return _OAI_CLIENTS[provider]
    if provider == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        cli = OpenAI(base_url=base_url, api_key="ollama", timeout=TIMEOUT_S)
    elif provider == "openrouter":
        key = get_api_key("openrouter")
        if not key:
            raise LLMAuthError("Set OPENROUTER_API_KEY")
        cli = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=TIMEOUT_S)
    elif provider == "openai":
        key = get_api_key("openai")
        if not key:
            raise LLMAuthError("Set OPENAI_API_KEY")
        cli = OpenAI(api_key=key, timeout=TIMEOUT_S)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    _OAI_CLIENTS[provider] = cli
    return cli


def _img_to_data_url(im: Any) -> str:
    buf = io.BytesIO()
    rgb = im.convert("RGB") if hasattr(im, "convert") else im
    rgb.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_block(txt: str) -> str:
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        raise ValueError(f"No JSON object found in response: {txt[:160]}")
    return m.group(0)


def _is_dead_error(msg: str) -> bool:
    u = msg.upper()
    return any(k in u for k in ("404", "NOT_FOUND", "429", "RESOURCE_EXHAUSTED", "QUOTA"))


def _is_transient(err: Exception, msg: str) -> bool:
    name = type(err).__name__
    u = msg.upper()
    return (
        "Timeout" in name
        or name in ("ServerError", "ReadTimeout", "ConnectTimeout", "TimeoutException", "APITimeoutError")
        or any(k in u for k in ("500", "502", "503", "504", "INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED", "HIGH DEMAND", "TIMED OUT"))
    )


def _is_fatal_auth(msg: str) -> bool:
    u = msg.upper()
    return any(k in u for k in ("401", "403", "UNAUTHENTICATED", "PERMISSION_DENIED", "API KEY NOT VALID", "API_KEY_INVALID"))


def _candidate_models(provider: str, preferred: str | None) -> list[str]:
    if provider != "gemini":
        m = preferred or default_model_for(provider)
        return [m]
    models = list(DEFAULT_GEMINI_MODELS)
    if preferred:
        models = [preferred] + [m for m in models if m != preferred]
    return [m for m in models if m not in _DEAD_MODELS]


def generate_structured(
    prompt: str,
    schema: type[T],
    images: list[Any] | None = None,
    model: str | None = None,
    provider: str = "ollama",
    budget: CallBudget | None = None,
    max_output_tokens: int = 8192,
    system_instruction: str | None = None,
    temperature: float = 0.0,
) -> tuple[T, str]:
    """Call the configured provider with strict Pydantic validation."""
    if provider == "gemini":
        return _gemini_structured(
            prompt, schema, images, model, budget, max_output_tokens, system_instruction, temperature
        )

    cli = _get_oai_client(provider)
    mdl = _candidate_models(provider, model)[0]
    field_desc = ", ".join(
        f'"{k}": {getattr(v.annotation, "__name__", str(v.annotation))}'
        for k, v in schema.model_fields.items()
    )
    sys_msg = (
        (system_instruction + "\n\n" if system_instruction else "")
        + f"Return ONLY a valid JSON object with keys: {{{field_desc}}}. "
        + "Use null for unknown values. No markdown fences, no commentary."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for im in images or []:
        content.append({"type": "image_url", "image_url": {"url": _img_to_data_url(im)}})

    last_err: Exception | None = None
    for attempt in range(2):
        if budget is not None:
            budget.consume(f"{provider}:{mdl}")
        try:
            kwargs: dict[str, Any] = {
                "model": mdl,
                "temperature": temperature,
                "max_tokens": max_output_tokens,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": content},
                ],
                "response_format": {"type": "json_object"},
            }
            resp = cli.chat.completions.create(**kwargs)
            txt = resp.choices[0].message.content or ""
            return schema.model_validate_json(_extract_json_block(txt)), f"{provider}/{mdl}"
        except BudgetExceeded:
            raise
        except Exception as err:
            last_err = err
            print(f"  [llm_client] {provider}/{mdl} attempt {attempt + 1} failed: {str(err)[:120]}", flush=True)
            if attempt == 0:
                time.sleep(1)
    raise RuntimeError(f"{provider}/{mdl} structured call failed: {last_err}")


def _gemini_structured(
    prompt: str,
    schema: type[T],
    images: list[Any] | None,
    model: str | None,
    budget: CallBudget | None,
    max_output_tokens: int,
    system_instruction: str | None,
    temperature: float,
) -> tuple[T, str]:
    global _AUTH_DISABLED
    if _AUTH_DISABLED:
        raise LLMAuthError("Gemini disabled after fatal authentication error")
    from google.genai import types

    client = _get_gemini_client()
    contents: list[Any] = [prompt]
    if images:
        contents.extend(images)
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        response_schema=schema,
        system_instruction=system_instruction,
    )
    last_err: Exception | None = None
    for m in _candidate_models("gemini", model):
        for attempt in range(2):
            if budget is not None:
                budget.consume(f"gemini:{m}")
            try:
                resp = client.models.generate_content(model=m, contents=contents, config=cfg)
                if resp.parsed is not None and isinstance(resp.parsed, schema):
                    return resp.parsed, f"gemini/{m}"
                return schema.model_validate_json(_extract_json_block(resp.text or "")), f"gemini/{m}"
            except BudgetExceeded:
                raise
            except Exception as err:
                last_err = err
                msg = str(err)
                print(f"  [llm_client] gemini/{m} failed: {msg[:110]}", flush=True)
                if _is_fatal_auth(msg):
                    _AUTH_DISABLED = True
                    raise LLMAuthError(f"Fatal auth error: {err}") from err
                if _is_dead_error(msg):
                    _DEAD_MODELS.add(m)
                    break
                if _is_transient(err, msg) and attempt == 0:
                    time.sleep(2)
                    continue
                break
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def generate_text(
    prompt: str,
    model: str | None = None,
    provider: str = "ollama",
    budget: CallBudget | None = None,
    system_instruction: str | None = None,
    max_output_tokens: int = 2048,
) -> tuple[str, str]:
    """Make exactly one text-generation request without exposing tool definitions."""
    model_name = _candidate_models(provider, model)[0]
    if budget is not None:
        budget.consume(f"{provider}:{model_name}")
    if provider == "gemini":
        global _AUTH_DISABLED
        from google.genai import types

        client = _get_gemini_client()
        # Un modèle saturé (503) ou retiré ne doit pas faire échouer l'analyse : on essaie le suivant.
        # Marge de jetons : la « réflexion » des modèles récents compte dans max_output_tokens.
        cfg = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=max_output_tokens + 3000,
            system_instruction=system_instruction,
        )
        last_err: Exception | None = None
        for m in _candidate_models("gemini", model):
            try:
                response = client.models.generate_content(model=m, contents=prompt, config=cfg)
                return response.text or "", f"{provider}/{m}"
            except Exception as err:
                last_err = err
                msg = str(err)
                print(f"  [llm_client] gemini/{m} failed: {msg[:110]}", flush=True)
                if _is_fatal_auth(msg):
                    _AUTH_DISABLED = True
                    raise LLMAuthError(f"Fatal auth error: {err}") from err
                if _is_dead_error(msg):
                    _DEAD_MODELS.add(m)
        raise RuntimeError(f"All Gemini models failed: {last_err}")

    client = _get_oai_client(provider)
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        max_tokens=max_output_tokens,
        messages=messages,
    )
    return response.choices[0].message.content or "", f"{provider}/{model_name}"


class _ReactStep(BaseModel):
    thought: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] = {}
    done: bool = False


def run_tool_loop(
    prompt: str,
    tools: dict[str, Callable[..., Any]],
    system_instruction: str,
    model: str | None = None,
    provider: str = "ollama",
    budget: CallBudget | None = None,
    max_turns: int = 8,
    temperature: float = 0.1,
) -> tuple[str, list[dict[str, Any]], str]:
    """Run a deterministic tool-calling loop across Ollama/OpenAI/Gemini."""
    if provider == "gemini":
        return _gemini_tool_loop(prompt, tools, system_instruction, model, budget, max_turns, temperature)

    import inspect

    tool_docs = []
    for name, fn in tools.items():
        sig = str(inspect.signature(fn))
        doc = (inspect.getdoc(fn) or "").strip().replace("\n", " ")
        tool_docs.append(f"- {name}{sig}: {doc}")

    react_sys = (
        f"{system_instruction}\n\n"
        "Available Python tools:\n"
        + "\n".join(tool_docs)
        + "\n\nPhase 1 (Tool Gathering): Return ONLY a short JSON object:\n"
        '{"thought": str, "tool_name": str|null, "tool_args": dict, "done": bool}\n'
        "- To call a tool, set `tool_name` and `tool_args`, and `done`: false.\n"
        "- Do not repeat the same tool with identical arguments. Once you have the needed tool outputs, set `tool_name`: null and `done`: true."
    )

    cli = _get_oai_client(provider)
    mdl = _candidate_models(provider, model)[0]
    messages: list[dict[str, str]] = [
        {"role": "system", "content": react_sys},
        {"role": "user", "content": prompt},
    ]
    trace: list[dict[str, Any]] = []

    for _turn in range(max_turns):
        if not tools:
            break
        if budget is not None:
            budget.consume(f"{provider}_tool:{mdl}")
        step = None
        for _retry in range(2):
            resp = cli.chat.completions.create(
                model=mdl,
                temperature=temperature,
                max_tokens=512,
                messages=messages,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or ""
            try:
                step = _ReactStep.model_validate_json(_extract_json_block(raw))
                break
            except Exception:
                continue
        if step is None:
            break
        messages.append({"role": "assistant", "content": step.model_dump_json()})

        if step.tool_name:
            # Guard against redundant duplicate tool calls on small local models
            sig_key = (step.tool_name, json.dumps(step.tool_args, sort_keys=True))
            if any((t["tool"], json.dumps(t["args"], sort_keys=True)) == sig_key for t in trace):
                messages.append(
                    {"role": "user", "content": f"Already executed {step.tool_name} with those args. Either call a different tool or set done=true."}
                )
                continue
            fn = tools.get(step.tool_name)
            if fn is None:
                result: Any = {"error": f"Unknown tool: {step.tool_name}"}
            else:
                try:
                    result = fn(**step.tool_args)
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
            trace.append({"tool": step.tool_name, "args": step.tool_args, "result": result})
            messages.append(
                {
                    "role": "user",
                    "content": f"TOOL_RESULT ({step.tool_name}):\n{json.dumps(result, ensure_ascii=False)}",
                }
            )
            continue

        if step.done:
            break

    # Phase 2: Plain-text grounded memo synthesis (no JSON string-escaping truncation)
    if budget is not None:
        budget.consume(f"{provider}_memo:{mdl}")
    synth_messages = [
        {"role": "system", "content": system_instruction},
        {
            "role": "user",
            "content": (
                f"User Request:\n{prompt}\n\n"
                f"Verified Tool Outputs (JSON):\n{json.dumps(trace, ensure_ascii=False)}\n\n"
                "Write the final institutional Liquidity Risk Memo in clean Markdown using ONLY exact numbers from the tool outputs above."
            ),
        },
    ]
    final_resp = cli.chat.completions.create(
        model=mdl,
        temperature=temperature,
        max_tokens=1400,
        messages=synth_messages,
    )
    return (final_resp.choices[0].message.content or "").strip(), trace, f"{provider}/{mdl}"


def _gemini_tool_loop(
    prompt: str,
    tools: dict[str, Callable[..., Any]],
    system_instruction: str,
    model: str | None,
    budget: CallBudget | None,
    max_turns: int,
    temperature: float,
) -> tuple[str, list[dict[str, Any]], str]:
    global _AUTH_DISABLED
    if _AUTH_DISABLED:
        raise LLMAuthError("Gemini disabled after fatal authentication error")
    from google.genai import types

    client = _get_gemini_client()
    declarations = [types.FunctionDeclaration.from_callable(client=client, callable=fn) for fn in tools.values()]
    tool_obj = types.Tool(function_declarations=declarations)

    last_err: Exception | None = None
    for m in _candidate_models("gemini", model):
        conversation: list[types.Content] = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        trace: list[dict[str, Any]] = []
        try:
            for _turn in range(max_turns):
                if budget is not None:
                    budget.consume(f"gemini_tool:{m}")
                cfg = types.GenerateContentConfig(temperature=temperature, system_instruction=system_instruction, tools=[tool_obj])
                resp = client.models.generate_content(model=m, contents=conversation, config=cfg)
                cand = resp.candidates[0] if resp.candidates else None
                if cand is None or cand.content is None:
                    raise RuntimeError(f"Empty candidate from {m}")
                conversation.append(cand.content)
                calls = [p.function_call for p in (cand.content.parts or []) if p.function_call]
                if not calls:
                    return (resp.text or "").strip(), trace, f"gemini/{m}"
                response_parts: list[types.Part] = []
                for fc in calls:
                    name = fc.name or ""
                    args = dict(fc.args or {})
                    fn = tools.get(name)
                    result: Any = {"error": f"Unknown tool: {name}"} if fn is None else fn(**args)
                    trace.append({"tool": name, "args": args, "result": result})
                    payload = result if isinstance(result, dict) else {"result": result}
                    response_parts.append(types.Part.from_function_response(name=name, response=payload))
                conversation.append(types.Content(role="user", parts=response_parts))
        except BudgetExceeded:
            raise
        except Exception as err:
            last_err = err
            msg = str(err)
            print(f"  [llm_client] gemini/{m} failed: {msg[:110]}", flush=True)
            if _is_fatal_auth(msg):
                _AUTH_DISABLED = True
                raise LLMAuthError(f"Fatal auth error: {err}") from err
            if _is_dead_error(msg):
                _DEAD_MODELS.add(m)
                continue
    raise RuntimeError(f"Gemini tool loop failed: {last_err}")
