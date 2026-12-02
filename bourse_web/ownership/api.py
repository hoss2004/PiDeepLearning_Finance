"""JSON API of the app (/ownership/api/...). Results are the engine's: every row carries `evidence` (document, date,
quote). The list of endpoints is at /ownership/api/."""
from django.http import Http404
from django.urls import get_resolver, reverse

from . import assistant, data
from .jsonapi import body, error, flag, int_arg, ok
from .views import _conversations, turn_json

SECTIONS = ["owners", "holdings", "funds", "board", "roles", "money", "business", "auditors", "clients", "court"]


def _st():
    if not data.ready():
        raise Http404("data folder not installed")
    return data.view_store()


def index(request):
    """Every endpoint of this API with the first line of its description."""
    prefix = reverse("ownership:api-index")
    out = []

    def walk(patterns, base):
        for p in patterns:
            if hasattr(p, "url_patterns"):
                walk(p.url_patterns, base + str(p.pattern))
            else:
                route = "/" + base + str(p.pattern)
                if route.startswith(prefix) and p.callback.__module__ == __name__:
                    doc = (p.callback.__doc__ or "").strip().splitlines()
                    out.append({"url": route, "about": doc[0] if doc else ""})
    walk(get_resolver().url_patterns, "")
    m = data.manifest()
    return ok({"data": {k: m.get(k) for k in ("exported", "graph_version", "last_price_day", "nodes", "edges")},
               "endpoints": out})


def find(request):
    """Search by name, ticker or registry id (typos fine): ?q=sotemail[&kind=listed&limit=10]."""
    kind = request.GET.get("kind")
    return ok({"results": _st().find(request.GET.get("q", ""), limit=int_arg(request, "limit", 10, 100),
                                     kinds=[kind] if kind else None)})


def overview(request, node_id: str):
    """Who / what it is, ties per section, group, next publication, last price."""
    res = _st().overview(node_id)
    return ok(res, 404 if "error" in res else 200)


def ties(request, node_id: str, section: str):
    """Ties of one section (owners, holdings, funds, board, roles, money, business, auditors, clients, court);
    ?date=YYYY-MM-DD = in force that day, ?ended=1 = with ended ones, ?limit=."""
    if section not in SECTIONS:
        return error(f"section must be one of {SECTIONS}", 404)
    res = _st().section(node_id, section, date=request.GET.get("date") or None, include_ended=flag(request, "ended"),
                        limit=int_arg(request, "limit", 40, 1000))
    return ok(res, 404 if "error" in res else 200)


def group(request, node_id: str):
    """The business group (control > 50 % or consolidated subsidiaries) the entity belongs to."""
    return ok(_st().group_of(node_id) or {"group": None})


def listed_ties(request, node_id: str):
    """Listed companies tied to this one, with the reasons (?all=1 = also ties that ended)."""
    return ok(_st().listed_ties(node_id, now_only=not flag(request, "all")))


def connections(request):
    """Shortest chains of ties between two entities: ?a=&b=[&people=0&funds=1&max_steps=6]."""
    a, b = request.GET.get("a"), request.GET.get("b")
    if not a or not b:
        return error("give a and b")
    return ok(_st().connections(a, b, max_steps=int_arg(request, "max_steps", 6, 8), people=flag(request, "people", True),
                                funds=flag(request, "funds")))


def pairs(request):
    """Pairs of listed companies tied directly or through a shared party (?link=&status=&limit=&offset=)."""
    _st()
    rows = [r for r in data.listed_pairs() if all(not request.GET.get(f) or r[f] == request.GET[f] for f in ("link", "status"))]
    off, lim = int_arg(request, "offset", 0, 10 ** 9), int_arg(request, "limit", 500, 5000)
    return ok({"total": len(rows), "pairs": rows[off:off + lim]})


def prices(request, node_id: str):
    """Daily prices of one share: ?start=YYYY-MM-DD&end=... (close = official close, volume incl. block trades)."""
    _st()
    rows = data.price_history(node_id, request.GET.get("start"), request.GET.get("end"))
    return ok({"id": node_id, "rows": rows}) if rows else error("no prices for this id", 404)


def shocks(request, node_id: str):
    """Price shocks of one share and their cause (AI reading of the documents of those days, quote checked)."""
    return ok(_st().shocks(node_id, request.GET.get("start"), request.GET.get("end")))


def dividends(request, node_id: str):
    """Dividends per share by ex-date."""
    return ok(_st().dividends(node_id))


def publications(request, node_id: str):
    """Official publications (quarterly indicators, statements): recent ones and the next expected."""
    return ok(_st().publications(node_id))


def events(request, node_id: str):
    """Official Gazette events of a company with a registry id (appointments, capital changes, closures...)."""
    return ok(_st().events(node_id))


def funds(request, node_id: str):
    """Investment funds holding the share, and the funds' year-end positions."""
    return ok(_st().funds_holding(node_id))


def forecast(request):
    """Expected moves of the linked listed companies when one moves: ?company=SFBT&shock=-10[&date=YYYY-MM-DD]
    (shock in %, negative = a fall); averages measured on past events, with a 95 % range."""
    company = request.GET.get("company")
    if not company:
        return error("give company")
    try:
        shock = float(request.GET.get("shock", -10))
        res = _st().forecast(company, shock_pct=shock, date=request.GET.get("date") or None)
    except Http404:
        raise
    except Exception as e:
        return error(f"{type(e).__name__}: {e}")
    return ok(res, 404 if "error" in res else 200)


def exposure(request):
    """Deep search: which companies' troubles can reach this one, how strongly, who is moving now:
    ?company=&direction=down|up[&date=]."""
    company = request.GET.get("company")
    if not company:
        return error("give company")
    _st()
    try:
        return ok({"company": company, "report": data.exposure(company, request.GET.get("date") or None,
                                                                request.GET.get("direction", "down"))})
    except Exception as e:
        return error(f"{type(e).__name__}: {e}")


def search_documents(request):
    """Full-text search in the documents: ?q=augmentation de capital[&company=&year_from=&year_to=&k=8]."""
    from .engine.ask.tools import call
    args = {"query": request.GET.get("q", ""), "company": request.GET.get("company"), "k": int_arg(request, "k", 8, 50)}
    for y in ("year_from", "year_to"):
        if request.GET.get(y, "").isdigit():
            args[y] = int(request.GET[y])
    return ok(call(_st(), "search_documents", args))


def conversations(request):
    """GET: your conversations; POST {"profile": "none|cloud|gpu", "question": "..."}: start one (and ask)."""
    if request.method == "POST":
        b = body(request)
        try:
            c = assistant.start(b.get("profile") or None, request.user)
            out = {"conversation": c.id, "profile": c.profile, "model": c.model}
            if b.get("question"):
                out["turn"] = turn_json(c, assistant.ask(c, b["question"]))
        except assistant.AssistantError as e:
            return error(str(e))
        return ok(out, 201)
    return ok({"conversations": [{"id": c.id, "title": c.title, "profile": c.profile, "updated": c.updated}
                                 for c in _conversations(request)[:200]]})


def conversation(request, cid: str):
    """One conversation with every answer and its sources. POST {"question": "..."}: ask a follow-up."""
    c = _conversations(request).filter(id=cid).first()
    if not c:
        raise Http404
    if request.method == "POST":
        try:
            return ok(turn_json(c, assistant.ask(c, body(request).get("question", ""))))
        except assistant.AssistantError as e:
            return error(str(e))
    return ok({"id": c.id, "title": c.title, "profile": c.profile, "model": c.model,
               "turns": [turn_json(c, t) for t in c.turns.all()]})
