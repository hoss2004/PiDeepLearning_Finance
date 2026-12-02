# check_layout.py
from pathlib import Path
import fitz  # PyMuPDF
import pandas as pd

RAW  = Path("data/raw/physionomie/fr")
SPOT = Path("data/img/spot");  SPOT.mkdir(parents=True, exist_ok=True)
LOG  = Path("logs/layout_check.csv"); LOG.parent.mkdir(parents=True, exist_ok=True)

pdfs = sorted(RAW.glob("*.pdf"))
print(f"Found {len(pdfs)} PDFs")

rows = []
for p in pdfs:
    try:
        doc = fitz.open(p)
        sizes = set()
        for i in range(doc.page_count):
            for info in doc[i].get_image_info():
                sizes.add((info["width"], info["height"]))
        rows.append({"file": p.name, "pages": doc.page_count,
                     "img_sizes": ";".join(f"{w}x{h}" for w, h in sorted(sizes))})
        doc.close()
    except Exception as e:
        rows.append({"file": p.name, "pages": -1, "img_sizes": f"ERROR: {e}"})

df = pd.DataFrame(rows)
df.to_csv(LOG, index=False)

print("\n--- Page count distribution ---");  print(df["pages"].value_counts())
print("\n--- Image size distribution ---");  print(df["img_sizes"].value_counts())
mode_pages = df["pages"].mode()[0]
bad = df[(df["pages"] != mode_pages) | df["img_sizes"].str.contains("ERROR")]
print("\nANOMALIES:\n" + bad.to_string() if len(bad) else "\nNo anomalies: layout is stable.")

# Spot-check renders of the LAST file: pages 2, 7, 21, 22, 23 (1-indexed)
doc = fitz.open(pdfs[-1])
for i in [1, 6, 20, 21, 22]:
    if i < doc.page_count:
        doc[i].get_pixmap(dpi=150).save(SPOT / f"{pdfs[-1].stem}_p{i+1}.png")
        print("saved", SPOT / f"{pdfs[-1].stem}_p{i+1}.png")
doc.close()