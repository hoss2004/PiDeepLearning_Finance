
import base64, json, os, re, sys, time
from pathlib import Path
import pymupdf
from PIL import Image
from openai import OpenAI

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-10-27"
RAW, OUT, IMG = Path("data/raw/physionomie/fr"), Path("data/extracted"), Path("data/img/pages")
OUT.mkdir(parents=True, exist_ok=True); IMG.mkdir(parents=True, exist_ok=True)
DPI = 300

_OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY")
if not _OPENROUTER_KEY:
    raise RuntimeError("Set OPENROUTER_API_KEY in the environment before running extract_one.py")

client = OpenAI(
    api_key=_OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
    default_headers={"X-Title": "InvestIQ Module 2", "HTTP-Referer": "https://investiq.local"},
)
MODEL = "inclusionai/ling-3.2-flash:free"

CONFIGS = [
    {"reasoning": {"effort": "none"}},   
    {"reasoning": {"enabled": False}},   
    {},                                  
]

P2 = """From this "Indicateurs & Activité des marchés" page return ONLY JSON (no reasoning, no explanation):
{"market_principal":{"trades":int,"qty":int,"value_tnd":int},"cap_titres_de_capital":num}
using the row "Marché Principal" (Echanges, Quantité, Capitaux (TND)) and "Capitaux traités en TND / Cote : Titres de capital"."""

P7 = """From the table "Répartition du volume par groupe de cotation" return ONLY JSON (no reasoning, no explanation):
{"groups":[{"group":11,"trades":int,"qty":int,"value_tnd":int}, ...]} for rows 11, 99, 12, 32 and the Total row as {"group":0,...}."""

P_BAND = """This image is ONE horizontal band of the table "Instruments - Actions" (BVMT daily report).
Transcribe EVERY row whose text is FULLY visible. IGNORE rows cut by the top or bottom edge of the image.
Output ONLY JSON {"rows":[...]}, no reasoning, no explanation.
Row object: {"row_type":"stock"|"sector_subtotal"|"total","sector":str|null,"mnemo":str|null,
"compar":"A"|"B"|"S"|null,"group":int|null,"mode":"Continu"|"Fixing"|null,"trades":int|null,"qty":int|null,
"value_tnd":num|null,"close":num|null,"change_pct":num|null,"vwap":num|null}
- Orange sector rows carrying numbers => row_type "sector_subtotal", sector = sector name.
- Final row "TOTAL" => row_type "total".
- Stock rows: sector = null, mnemo = the MNEMO code column.
- Session columns: Echanges=trades, Qté=qty, Cap. en TND=value_tnd, Clôture=close, Var du jour=change_pct, VWAP=vwap.
- Dash "-" or empty => null. French numbers: spaces=thousands, comma=decimal -> plain ("372 231"->372231, "18,940"->18.94).
- group is ALWAYS one of 11, 12, 99. Never any other value.
- No invented rows, no omitted rows."""

def render(page_no):
    doc = pymupdf.open(RAW / f"fr-physionomie-seance-{DATE}.pdf")
    pix = doc[page_no - 1].get_pixmap(dpi=DPI)
    out = IMG / f"{DATE}_p{page_no}.png"; pix.save(out); doc.close(); return out

def make_bands(page_png, n=4, overlap_frac=0.06):
    im = Image.open(page_png); W, H = im.size
    step = H // n; ov = int(H * overlap_frac); paths = []
    for i in range(n):
        top = max(0, i * step - ov); bot = min(H, (i + 1) * step + ov)
        p = page_png.with_name(f"{page_png.stem}_band{i}.png")
        im.crop((0, top, W, bot)).save(p); paths.append(p)
    return paths

def ask(img_path, prompt):
    b64 = base64.b64encode(img_path.read_bytes()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]
    last_err = None
    for cfg in CONFIGS:
        for _ in range(2):
            try:
                kwargs = dict(model=MODEL, temperature=0, max_tokens=16000, messages=msgs)
                if cfg: kwargs["extra_body"] = cfg
                resp = client.chat.completions.create(**kwargs)
            except Exception as e:
                last_err = e; break                       # config unsupported -> next config
            txt = resp.choices[0].message.content or ""
            if not txt:
                last_err = RuntimeError(f"empty content (finish={resp.choices[0].finish_reason})")
                break                                     # thinking ate the answer -> next config
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                try: return json.loads(m.group(0))
                except json.JSONDecodeError as e:
                    last_err = e; continue
    raise RuntimeError(f"extraction failed for {img_path.name}: {last_err}")

def key(r):
    t = r.get("row_type")
    if t == "sector_subtotal": return ("b", (r.get("sector") or "").upper())
    if t == "total": return ("t",)
    m = (r.get("mnemo") or "").strip().upper()
    return ("s", m or f"{r.get('close')}|{r.get('trades')}")

result = {"date": DATE}
result["p2"] = ask(render(2), P2);  print("p2 ok")
result["p7"] = ask(render(7), P7);  print("p7 ok")

merged, order, cur = {}, [], None
for i, band in enumerate(make_bands(render(22))):
    rows = ask(band, P_BAND)["rows"]
    print(f"band {i}: {len(rows)} rows")
    for r in rows:
        k = key(r)
        if k not in merged:
            merged[k] = r; order.append(k)
    time.sleep(1)

out_rows = []
for k in order:
    r = merged[k]
    if r["row_type"] == "sector_subtotal": cur = r.get("sector")
    elif r["row_type"] == "stock": r["sector"] = cur
    out_rows.append(r)
result["p22"] = {"rows": out_rows}

(OUT / f"{DATE}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", OUT / f"{DATE}.json")