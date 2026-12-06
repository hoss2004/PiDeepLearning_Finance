"""Text of NEW report filings (weekly), so the automatic Kaggle cycle can read them.

    python -m ownership.collector.scrapers.filings_text --out test4 [--move]

For every PDF still on this machine under <out>/bvmt/filings/{etats_financiers_annuels, post_assemblee, etats_financiers,
rapport_annuel_gestion} without a text yet: `pdftotext -layout` (pages separated by form feeds, as the texts made on the
storage machine in November) -> <out>/filings_text/<folder>/<yyyy-mm>/<name>.txt.gz. Scanned PDFs give an empty text: they
are listed in the log (no OCR engine here; a later OCR run can fill them). With --move the PDFs then go to the storage
machine with move_to_remote.sh (sha256 checked before deleting here; the catalog then counts them as present, so they are
never downloaded again). The weekly job runs it after downloading the new filings.
"""
from __future__ import annotations

import argparse
import gzip
import subprocess
from pathlib import Path

FOLDERS = ["etats_financiers_annuels", "post_assemblee", "etats_financiers", "rapport_annuel_gestion"]


def extract(out: Path, folders=FOLDERS) -> tuple[int, list[str]]:
    src, dst = out / "bvmt" / "filings", out / "filings_text"
    n, scanned = 0, []
    for folder in folders:
        for pdf in sorted((src / folder).rglob("*.pdf")) if (src / folder).exists() else []:
            rel = pdf.relative_to(src).with_suffix("")
            t = dst / f"{rel}.txt.gz"
            if t.exists():
                continue
            r = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, timeout=300)
            text = r.stdout if r.returncode == 0 else ""
            t.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(t, "wt", encoding="utf-8") as f:
                f.write(text)
            n += 1
            if len("".join(text.split())) < 200:
                scanned.append(str(rel))
    return n, scanned


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="test4")
    ap.add_argument("--move", action="store_true", help="then move the PDFs to the storage machine (move_to_remote.sh)")
    a = ap.parse_args()
    out = Path(a.out)
    n, scanned = extract(out)
    print(f"{n} new text(s) -> {out / 'filings_text'}" + (f"; {len(scanned)} scanned (no text layer): {scanned[:10]}" if scanned else ""))
    if a.move:
        here = [f for f in FOLDERS if (out / "bvmt" / "filings" / f).exists()
                and any((out / "bvmt" / "filings" / f).rglob("*.pdf"))]
        if not here:
            print("no report PDF to move")
            return
        script = Path("move_to_remote.sh").resolve()        # development folder only (the storage machine on the owner's LAN)
        if not script.exists():
            print("--move: no move_to_remote.sh in the current folder: the PDFs stay here")
            return
        r = subprocess.run([str(script), *here], cwd=script.parent, env={"OUT": str(out), "PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True)
        print((r.stdout + r.stderr).strip()[-800:])
        if r.returncode:
            print("storage machine not reachable or copy not verified: the PDFs stay here (moved next week)")


if __name__ == "__main__":
    main()
