"""Pages. Ties and analysis come from the engine (the same answers the assistant gives: one row per other party,
status now / unknown / ended, sources)."""
from pathlib import Path

from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.core.paginator import Paginator
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from . import assistant, data
from .jsonapi import body, error, ok
from .models import Conversation

SECTION_LABELS = [("owners", "Who owns it"), ("funds", "Investment funds holding its shares"),
                  ("holdings", "What it owns (holdings, subsidiaries)"), ("board", "Board and management"),
                  ("roles", "Roles in other companies"), ("money", "Loans and guarantees"), ("business", "Business ties"),
                  ("auditors", "Auditors"), ("clients", "Audit clients"), ("court", "Courts")]
KINDS = [("listed", "listed company"), ("company", "company"), ("person", "person"), ("fund", "investment fund"),
         ("issuer", "issuer"), ("delisted", "delisted company"), ("state", "the State")]


def _need_data():
    if not data.ready():
        raise Http404("the data folder is not installed (manage.py ownership_data install <archive>)")


def home(request):
    m = data.manifest()
    return render(request, "ownership/home.html", {"m": m, "ready": data.ready()})


def listed(request):
    _need_data()
    st = data.store()
    rows = sorted((r for r in st.nodes.values() if r.get("kind") == "listed"), key=lambda r: r["name"])
    sector = request.GET.get("sector", "")
    sectors = sorted({r.get("sector", "") for r in rows} - {""})
    if sector:
        rows = [r for r in rows if r.get("sector") == sector]
    rows = [{**r, "n": st.degree(r["node_id"])} for r in rows]
    return render(request, "ownership/listed.html", {"companies": rows, "sectors": sectors, "sector": sector})


def search(request):
    q, kind = request.GET.get("q", "").strip(), request.GET.get("kind", "")
    results = data.view_store().find(q, limit=40, kinds=[kind] if kind else None) if q and data.ready() else []
    return render(request, "ownership/search.html", {"q": q, "kind": kind, "results": results, "kinds": KINDS})


def entity(request, node_id: str):
    _need_data()
    st = data.view_store()
    if node_id not in st.nodes and node_id not in st.by_node:
        raise Http404("unknown id")
    date = request.GET.get("date") or None
    ended = request.GET.get("ended") == "1"
    ov = st.overview(node_id)
    sections = []
    for key, label in SECTION_LABELS:
        res = st.section(node_id, key, date=date, include_ended=ended, limit=80)
        if res.get("n"):
            sections.append({"key": key, "label": label, **res})
    ctx = {"ov": ov, "id": node_id, "sections": sections, "date": date or "", "ended": ended, "group": st.group_of(node_id)}
    if ov.get("kind") == "listed":
        ctx.update(listed_ties=st.listed_ties(node_id, now_only=False), shocks=st.shocks(node_id).get("shocks", [])[:15],
                   dividends=st.dividends(node_id).get("dividends", [])[:10], publications=st.publications(node_id),
                   prices=data.price_history(node_id)[-10:][::-1])
    if ov.get("registry_id"):
        ctx["events"] = st.events(node_id).get("events", [])[:20]
    return render(request, "ownership/entity.html", ctx)


def records(request, node_id: str):
    """Every link record of one entity, one per document."""
    _need_data()
    st = data.store()
    if node_id not in st.by_node:
        raise Http404("unknown id")
    es = [st.edges[k] for k in st.by_node[node_id]]
    types = sorted({e["type"] for e in es})
    for f in ("type", "status"):
        if request.GET.get(f):
            es = [e for e in es if e[f] == request.GET[f]]
    es.sort(key=lambda e: (e["type"], e["date"]), reverse=False)
    page = Paginator(es, 100).get_page(request.GET.get("page"))
    rows = [{**e, "src_name": st.name(e["src"]), "dst_name": st.name(e["dst"]), "quote": e["a"].get("quote", ""),
             "role": e["a"].get("role", "")} for e in page]
    return render(request, "ownership/records.html", {"name": st.name(node_id), "id": node_id, "page": page, "rows": rows,
                                                      "types": types})


def connections(request):
    a, b = request.GET.get("a", "").strip(), request.GET.get("b", "").strip()
    res = None
    if a and b:
        _need_data()
        res = data.view_store().connections(a, b, people=request.GET.get("people", "1") == "1",
                                            funds=request.GET.get("funds") == "1")
    return render(request, "ownership/connections.html", {"a": a, "b": b, "res": res, "people": request.GET.get("people", "1"),
                                                          "funds": request.GET.get("funds", "")})


def pairs(request):
    _need_data()
    rows = data.listed_pairs()
    links = sorted({r["link"] for r in rows})
    link, status = request.GET.get("link", ""), request.GET.get("status", "")
    rows = [r for r in rows if (not link or r["link"] == link) and (not status or r["status"] == status)]
    return render(request, "ownership/pairs.html", {"page": Paginator(rows, 100).get_page(request.GET.get("page")),
                                                    "links": links, "link": link, "status": status})


def shocks(request):
    _need_data()
    rows = data.all_shocks()
    causes = sorted({r.get("cause", "") for r in rows} - {""})
    f = request.GET
    rows = [r for r in rows if (not f.get("direction") or r["direction"] == f["direction"])
            and (not f.get("cause") or r.get("cause") == f["cause"]) and (not f.get("year") or r["date"].startswith(f["year"]))]
    return render(request, "ownership/shocks.html", {"page": Paginator(rows, 100).get_page(request.GET.get("page")),
                                                     "causes": causes, "f": f})


def _float(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def forecast(request):
    company = request.GET.get("company", "").strip()
    shock = _float(request.GET.get("shock"), -10.0)
    date = request.GET.get("date") or None
    res, err = None, ""
    if company:
        _need_data()
        try:
            res = data.view_store().forecast(company, shock_pct=shock, date=date)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    pt = []                                       # the kinds of tie the forecast uses, in plain words
    p = data.data_dir() / "contagion" / "passthrough.csv"
    if p.exists():
        import pandas as pd
        from .engine.guide import KINDS_USED
        t = pd.read_csv(p).set_index("kind")
        pt = [{"tie": label, "passed_on": t.at[k, "passthrough_d0_5"], "first_day": t.at[k, "passthrough_d0"],
               "cases": t.at[k, "n"]} for k, label in KINDS_USED.items() if k in t.index]
    return render(request, "ownership/forecast.html", {"company": company, "shock": shock, "date": date or "", "res": res,
                                                       "err": err, "passthrough": pt})


def exposure(request):
    company = request.GET.get("company", "").strip()
    res, err = None, ""
    if company:
        _need_data()
        try:
            res = data.exposure(company, request.GET.get("date") or None, request.GET.get("direction", "down"))
        except ValueError as e:
            err = str(e)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    return render(request, "ownership/exposure.html", {"company": company, "res": res, "err": err,
                                                       "direction": request.GET.get("direction", "down"),
                                                       "date": request.GET.get("date", "")})


# ---- assistant -------------------------------------------------------------------------------------------------------
def _conversations(request):
    qs = Conversation.objects.all()
    return qs if request.user.is_staff else qs.filter(user=request.user)


def assistant_home(request):
    return render(request, "ownership/assistant.html", {"chats": _conversations(request)[:100], "profiles": assistant.PROFILES,
                                                        "default_profile": assistant.default_profile()})


@require_POST
def assistant_new(request):
    try:
        c = assistant.start(request.POST.get("profile") or None, request.user)
    except assistant.AssistantError as e:
        messages.error(request, str(e))
        return redirect("ownership:assistant")
    q = request.POST.get("question", "").strip()
    if q:
        try:
            assistant.ask(c, q)
        except assistant.AssistantError as e:
            messages.error(request, str(e))
    return redirect(c)


def chat(request, cid: str):
    c = get_object_or_404(_conversations(request), id=cid)
    turns = [(t, assistant.answer_html(c, t)) for t in c.turns.all()]
    return render(request, "ownership/chat.html", {"c": c, "turns": turns})


def turn_json(c, t) -> dict:
    return {"conversation": c.id, "position": t.position, "question": t.question, "answer": t.answer,
            "answer_html": assistant.answer_html(c, t), "sources": t.sources, "check": t.citation_check,
            "suggestions": t.suggestions, "tools": t.tools, "seconds": t.seconds}


@require_POST
def chat_ask(request, cid: str):
    """Ask one question in a conversation: form post -> back to the page; JSON -> the answer as JSON."""
    c = get_object_or_404(_conversations(request), id=cid)
    wants_json = request.content_type == "application/json" or request.headers.get("Accept", "").startswith("application/json")
    try:
        t = assistant.ask(c, body(request).get("question", ""))
    except assistant.AssistantError as e:
        if wants_json:
            return error(str(e))
        messages.error(request, str(e))
        return redirect(c)
    return ok(turn_json(c, t)) if wants_json else redirect(f"{c.get_absolute_url()}#turn-{t.position}")


def chat_pdf(request, cid: str):
    c = get_object_or_404(_conversations(request), id=cid)
    try:
        content = assistant.pdf(c)
    except assistant.AssistantError as e:
        messages.error(request, f"PDF not made: {e}")
        return redirect(c)
    r = HttpResponse(content, content_type="application/pdf")
    r["Content-Disposition"] = f'attachment; filename="conversation_{c.id}.pdf"'
    return r


@staff_member_required
def updates(request):
    """For the operator: the last weekly update (steps, failures, log) and the installed data."""
    st = data.last_update() or {}
    log_tail = ""
    if st.get("log"):
        try:
            log_tail = "\n".join(Path(st["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
        except OSError:
            pass
    return render(request, "ownership/updates.html", {"st": st, "m": data.manifest(), "collector": data.collector_dir(),
                                                      "log_tail": log_tail,
                                                      "failed": [x for x in st.get("steps", []) if x.get("status") == "failed"]})
