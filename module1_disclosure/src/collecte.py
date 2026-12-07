import argparse
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

RAW_DIR = Path("data/raw")
MANIFEST = Path("data/manifest.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (projet academique smart-investing)"}
DELAI_SECONDES = 1.5
COLONNES_SOURCES = ["url", "emetteur", "type_doc", "periode", "date_publication"]


def slug(texte):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(texte)).strip("_")


def lister_liens_pdf(page_url, sortie):
    r = requests.get(page_url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    lignes = []
    vus = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if ".pdf" not in href.lower():
            continue
        url = urljoin(page_url, href)
        if url in vus:
            continue
        vus.add(url)
        lignes.append({
            "url": url,
            "emetteur": "",
            "type_doc": "indicateurs_trimestriels",
            "periode": "",
            "date_publication": "",
            "texte_lien": a.get_text(strip=True),
        })
    df = pd.DataFrame(lignes)
    if Path(sortie).exists():
        df = pd.concat([pd.read_csv(sortie), df]).drop_duplicates(subset="url")
    df.to_csv(sortie, index=False)
    print(f"{len(lignes)} liens PDF trouvés -> {sortie}")


def telecharger(sources_csv):
    sources = pd.read_csv(sources_csv, dtype=str).fillna("")
    manquantes = [c for c in COLONNES_SOURCES if c not in sources.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans {sources_csv} : {manquantes}")

    lignes, hashes, urls = [], set(), set()
    if MANIFEST.exists():
        ancien = pd.read_csv(MANIFEST)
        lignes = ancien.to_dict("records")
        hashes = set(ancien["sha256"])
        urls = set(ancien["url"])

    for row in tqdm(sources.to_dict("records")):
        if row["url"] in urls:
            continue
        try:
            r = requests.get(row["url"], headers=HEADERS, timeout=60)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"ECHEC {row['url']} : {e}")
            continue

        contenu = r.content
        if not contenu.startswith(b"%PDF"):
            print(f"PAS UN PDF : {row['url']}")
            continue

        h = hashlib.sha256(contenu).hexdigest()
        urls.add(row["url"])
        if h in hashes:
            continue

        dossier = RAW_DIR / slug(row["type_doc"]) / slug(row["emetteur"] or "inconnu")
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / f"{slug(row['periode'] or 'periode_inconnue')}_{h[:8]}.pdf"
        chemin.write_bytes(contenu)

        hashes.add(h)
        lignes.append({
            **{c: row[c] for c in COLONNES_SOURCES},
            "fichier": str(chemin),
            "sha256": h,
            "taille_ko": len(contenu) // 1024,
        })
        pd.DataFrame(lignes).to_csv(MANIFEST, index=False)
        time.sleep(DELAI_SECONDES)

    print(f"Manifest : {len(lignes)} PDF uniques -> {MANIFEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lister = sub.add_parser("lister")
    p_lister.add_argument("page_url")
    p_lister.add_argument("--sortie", default="data/sources.csv")

    p_dl = sub.add_parser("telecharger")
    p_dl.add_argument("--sources", default="data/sources.csv")

    args = parser.parse_args()
    if args.cmd == "lister":
        lister_liens_pdf(args.page_url, args.sortie)
    else:
        telecharger(args.sources)