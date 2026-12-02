from django import template
from django.urls import reverse

register = template.Library()


@register.filter
def entity_url(node_id: str) -> str:
    return reverse("ownership:entity", args=[node_id]) if node_id else ""


@register.filter
def weblink(link: str) -> str:
    """Only links to documents on the web (the data folder holds no document files)."""
    return link if (link or "").startswith("http") else ""


@register.filter
def pct(v, digits: int = 1):
    """0.123 -> '12.3 %'."""
    try:
        return f"{float(v) * 100:.{digits}f} %"
    except (TypeError, ValueError):
        return ""


@register.filter
def num(v, digits: int = 2):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v if v not in (None, "") else ""
    s = f"{f:,.{digits}f}".replace(",", " ")
    return s.rstrip("0").rstrip(".") if "." in s else s


@register.filter
def lines(items) -> str:
    return "\n".join(str(x) for x in items or [])


@register.filter
def plain(v):
    """A code of the data in plain words (kinds of link, company, publication, shock causes...)."""
    from ..labels import plain as _plain
    return _plain(v)


@register.filter
def docname(v):
    from ..labels import doc_name
    return doc_name(v)


@register.filter
def doclabel(ev):
    """A raw document reference of a link record -> its label."""
    from pathlib import Path as _P
    from ..engine.guide import evidence
    from ..labels import doc_name
    return doc_name(evidence("", ev or "", _P("."))[0])


@register.filter
def ties_text(links, company):
    """'lender_to (A ->), subsidiary_of (<- A)' -> 'COMPANY is lender to it; it is subsidiary of COMPANY'."""
    import re as _re
    from ..labels import plain as _plain
    out = []
    for t, d in _re.findall(r"(\w+) \((A ->|<- A)\)", links or ""):
        out.append(f"{company} is {_plain(t)} it" if d == "A ->" else f"it is {_plain(t)} {company}")
    return "; ".join(out)
