"""
InvestIQ — données de la page « Marché » : bougies (ouverture, plus haut, plus bas, clôture, volume).

Sources (copiées par telecharger_trading.py dans data/trading/) :
  - tunindex.csv                 TUNINDEX 2010-2026 (Investing.com)
  - actions_2010_2022.csv        bougies quotidiennes par action, 2010-2022 (jeu Kaggle BVMT)
  - actions_2023_2026/*.csv      bougies quotidiennes par action, nov. 2022 - 2026 (44 actions)
Le panel 2025 du notebook 02 (clôtures seulement) sert de complément quand une action n'a pas de bougies récentes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "data" / "trading"
PANEL = RACINE / "data" / "clean-data" / "panel_marche.csv"
COUPURE = pd.Timestamp("2022-11-01")          # début du fichier 2023-2026


def disponible() -> bool:
    return (DOSSIER / "tunindex.csv").exists()


def _volume(v):
    """« 324.82K » → 324820."""
    if pd.isna(v):
        return np.nan
    s = str(v).replace(",", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1:], 1)
    try:
        return float(s.rstrip("KMB")) * mult
    except ValueError:
        return np.nan


@lru_cache(maxsize=1)
def tunindex() -> pd.DataFrame:
    t = pd.read_csv(DOSSIER / "tunindex.csv", thousands=",")
    t = t.rename(columns={"Price": "Close", "Vol.": "Volume"})
    t["Date"] = pd.to_datetime(t["Date"], format="%m/%d/%Y")
    t["Volume"] = t["Volume"].map(_volume)
    return t[["Date", "Open", "High", "Low", "Close", "Volume"]].sort_values("Date").reset_index(drop=True)


@lru_cache(maxsize=1)
def _anciennes() -> pd.DataFrame:
    a = pd.read_csv(DOSSIER / "actions_2010_2022.csv", parse_dates=["Date"])
    return a.sort_values(["Ticker", "Date"])


@lru_cache(maxsize=1)
def _recentes() -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted((DOSSIER / "actions_2023_2026").glob("*.csv")):
        d = pd.read_csv(f, parse_dates=["Date"]).sort_values("Date")
        out[f.stem] = d[["Date", "Open", "High", "Low", "Close", "Volume"]]
    return out


@lru_cache(maxsize=1)
def panel() -> pd.DataFrame:
    p = pd.read_csv(PANEL, usecols=["date", "isin", "mnemo", "nom", "cloture_propre", "volume", "capitaux"], parse_dates=["date"])
    return p.dropna(subset=["cloture_propre"]).sort_values(["mnemo", "date"])


@lru_cache(maxsize=1)
def societes() -> pd.DataFrame:
    """Une ligne par action cotée : mnémonique, ISIN, nom (référentiel du panel 2025)."""
    return panel().drop_duplicates("mnemo", keep="last")[["mnemo", "isin", "nom"]].set_index("mnemo")


@lru_cache(maxsize=128)
def serie(mnemo: str) -> dict:
    """Bougies d'une action. On n'enchaîne 2010-2022 et 2022-2026 que si les deux se raccordent (pas d'écart de
    prix > 15 % à la jonction, sinon l'une des deux sources est ajustée des dividendes et l'autre non)."""
    anc = _anciennes()
    anc = anc[anc["Ticker"] == mnemo][["Date", "Open", "High", "Low", "Close", "Volume"]]
    rec = _recentes().get(mnemo)
    note = []
    if rec is not None and len(rec):
        if len(anc):
            avant = anc[anc["Date"] < COUPURE]
            ecart = abs(rec["Close"].iloc[0] / avant["Close"].iloc[-1] - 1) if len(avant) else 1
            if ecart <= 0.15:
                df = pd.concat([avant, rec])
            else:
                df = rec
                note.append("Historique avant novembre 2022 masqué : les deux sources ne se raccordent pas "
                            f"({ecart:.0%} d'écart à la jonction, cours ajustés d'un côté).")
        else:
            df = rec
    else:
        df = anc
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("Date", keep="last")
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    complement = pd.DataFrame()
    if rec is None:                                  # pas de bougies récentes : clôtures 2025 du panel en complément
        p = panel()
        complement = p[(p["mnemo"] == mnemo) & (p["date"] > (df["Date"].max() if len(df) else pd.Timestamp(0)))]
        if len(complement):
            note.append("Après 2022, seules les clôtures de 2025 (notebook 02) sont disponibles : elles sont "
                        "tracées en ligne, sans bougies.")
    return {"bougies": df.reset_index(drop=True), "clotures": complement, "notes": note}


def _f(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) or np.isinf(x) else round(x, nd)


def bougies_json(df: pd.DataFrame) -> list[dict]:
    return [{"time": f"{r.Date:%Y-%m-%d}", "open": _f(r.Open), "high": _f(r.High), "low": _f(r.Low),
             "close": _f(r.Close), "volume": _f(r.Volume, 0)} for r in df.itertuples()]


def stats(df: pd.DataFrame) -> dict:
    """Chiffres de la dernière année de bougies : plus haut / plus bas, variation, volatilité annualisée."""
    if not len(df):
        return {}
    fin = df["Date"].max()
    an = df[df["Date"] > fin - pd.Timedelta(days=365)]
    r = np.log(an["Close"]).diff().dropna()
    return {"dernier": _f(df["Close"].iloc[-1]), "date": f"{fin:%d/%m/%Y}",
            "variation_jour": _f(df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1, 4) if len(df) > 1 else None,
            "variation_an": _f(an["Close"].iloc[-1] / an["Close"].iloc[0] - 1, 4) if len(an) > 1 else None,
            "haut_an": _f(an["High"].max()), "bas_an": _f(an["Low"].min()),
            "volatilite": _f(r.std() * np.sqrt(252), 4) if len(r) > 20 else None,
            "volume_moyen": _f(an["Volume"].mean(), 0), "debut": f"{df['Date'].min():%Y}", "nb": int(len(df))}


@lru_cache(maxsize=1)
def liste() -> list[dict]:
    out = []
    for mnemo, s in societes().iterrows():
        d = serie(mnemo)
        b = d["bougies"]
        if not len(b) and not len(d["clotures"]):
            continue
        st = stats(b)
        recent = mnemo in _recentes()
        if not recent and len(d["clotures"]):               # dernier cours connu = panel 2025
            c = d["clotures"]
            st.update({"dernier": _f(c["cloture_propre"].iloc[-1]), "date": f"{c['date'].max():%d/%m/%Y}",
                       "variation_an": _f(c["cloture_propre"].iloc[-1] / c["cloture_propre"].iloc[0] - 1, 4)})
        out.append({"mnemo": mnemo, "isin": s["isin"], "nom": s["nom"], "bougies_recentes": recent, **st})
    return sorted(out, key=lambda x: x["nom"])
