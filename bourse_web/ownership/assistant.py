"""The assistant inside the web app: an engine Session per conversation kept alive in the process (it holds the model's
message history), sharing the loaded data; the database keeps every turn, so a conversation is rebuilt after a restart
(Session.restore)."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

from django.conf import settings

from . import data
from .models import Conversation, Turn

MAX_LIVE = 30
_live: OrderedDict = OrderedDict()            # conversation id -> (Session, lock of that conversation)
_lock = threading.Lock()
data.on_reload(lambda: _live.clear())
PROFILES = [("none", "no AI model: simple questions answered from the data by key words"),
            ("cloud", "free online model (GROQ_API_KEY in .env)"), ("gpu", "Ollama on this machine")]


class AssistantError(Exception):
    pass


def default_profile() -> str:
    return getattr(settings, "OWNERSHIP_ASSISTANT_PROFILE", None) or ("cloud" if os.environ.get("GROQ_API_KEY") else "none")


def _kw(profile: str) -> dict:
    return {"provider": getattr(settings, "OWNERSHIP_ASSISTANT_PROVIDER", None),
            "model": getattr(settings, "OWNERSHIP_ASSISTANT_MODEL", None)} if profile != "none" else {}


def _remember(s) -> tuple:
    entry = (s, threading.Lock())
    with _lock:
        _live[s.id] = entry
        while len(_live) > MAX_LIVE:
            _live.popitem(last=False)
    return entry


def start(profile: str | None = None, user=None) -> Conversation:
    from .engine.ask.agent import Session
    profile = profile if profile in dict(PROFILES) else default_profile()
    if not data.ready():
        raise AssistantError("the data folder is not installed (manage.py ownership_data install <archive>)")
    try:
        s = Session(out=data.data_dir(), profile=profile, store=data.store(), sessions_dir=None, **_kw(profile))
    except Exception as e:                    # e.g. cloud profile without an API key
        raise AssistantError(str(e)) from e
    _remember(s)
    return Conversation.objects.create(id=s.id, user=user if getattr(user, "is_authenticated", False) else None,
                                       profile=profile, model=getattr(s.llm, "name", "") or "", data_date=s.st.data_date)


def as_dict(c: Conversation) -> dict:
    """The conversation in the engine's format (for restore and the PDF)."""
    return {"id": c.id, "profile": c.profile, "model": c.model, "data_date": c.data_date, "focus": c.focus or None,
            "turns": [{"question": t.question, "answer": t.answer, "calls": t.calls, "sources": t.sources,
                       "check": t.citation_check, "suggestions": t.suggestions, "seconds": t.seconds}
                      for t in c.turns.all()]}


def live(c: Conversation) -> tuple:
    from .engine.ask.agent import Session
    with _lock:
        if c.id in _live:
            _live.move_to_end(c.id)
            return _live[c.id]
    try:
        s = Session.restore(as_dict(c), data.data_dir(), profile=c.profile, store=data.store(), sessions_dir=None, **_kw(c.profile))
    except Exception as e:
        raise AssistantError(str(e)) from e
    return _remember(s)


def ask(c: Conversation, question: str) -> Turn:
    question = (question or "").strip()
    if not question:
        raise AssistantError("empty question")
    s, lock = live(c)
    with lock:                                # one question at a time per conversation
        try:
            t = s.ask(question)
        except Exception as e:
            raise AssistantError(f"{type(e).__name__}: {e}") from e
        pos = len(s.turns) - 1
        focus = s.focus or ""
    turn = Turn.objects.create(conversation=c, position=pos, question=t["question"], answer=t.get("answer") or "",
                               sources=t.get("sources", []), citation_check=t.get("check", {}),
                               suggestions=t.get("suggestions", []), calls=t.get("calls", []), seconds=t.get("seconds"))
    c.title = c.title or question[:300]
    c.focus = focus
    c.save()
    return turn


def answer_html(c: Conversation, turn: Turn) -> str:
    """The answer as safe HTML (Markdown converted with the text escaped first; references linked)."""
    from .engine.ask.report import md_to_html, plain_to_html
    return plain_to_html(turn.answer) if c.profile == "none" else md_to_html(turn.answer)


def pdf(c: Conversation) -> bytes:
    from .engine.ask.report import pdf_bytes
    try:
        return pdf_bytes(as_dict(c))
    except Exception as e:
        raise AssistantError(str(e)) from e
