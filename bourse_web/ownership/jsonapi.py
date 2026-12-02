"""Small helpers for the JSON API."""
from __future__ import annotations

import json
import math

from django.http import JsonResponse


def clean(o):
    """JSON-safe copy: NaN / inf -> None, numpy numbers -> Python numbers, sets -> lists, other objects -> str."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    if hasattr(o, "item"):
        return clean(o.item())
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


def ok(obj, status: int = 200) -> JsonResponse:
    return JsonResponse(clean(obj), safe=False, status=status, json_dumps_params={"ensure_ascii": False})


def error(message: str, status: int = 400, **extra) -> JsonResponse:
    return ok({"error": message, **extra}, status=status)


def body(request) -> dict:
    if request.content_type == "application/json":
        try:
            d = json.loads(request.body or b"{}")
            return d if isinstance(d, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {k: v for k, v in request.POST.items()}


def flag(request, name: str, default: bool = False) -> bool:
    v = request.GET.get(name)
    return default if v in (None, "") else v.lower() in ("1", "true", "yes", "on")


def int_arg(request, name: str, default: int, top: int) -> int:
    try:
        return max(0, min(int(request.GET.get(name, default)), top))
    except ValueError:
        return default
