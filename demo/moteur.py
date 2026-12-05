"""
Moteur de la démonstration : reprend la logique des notebooks Kaggle
  - 06c  : assistant RAG (embeddings e5 + recherche + LLM Qwen)
  - 06d  : prédiction du dividende (modèle retenu, modele.joblib)
  - 07   : diversification (Ledoit-Wolf, Markowitz, Black-Litterman)
Tous les calculs sont faits en direct, à partir des données téléchargées depuis Kaggle.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

RACINE = Path(__file__).resolve().parent.parent / "data"
D_FINAL = RACINE / "dividende-final"
D_RAG = RACINE / "rag"
D_MARCHE = RACINE / "clean-data"

MODELE_EMBEDDINGS = "intfloat/multilingual-e5-small"     # le même qu'au notebook 06c
CONFIANCE = {"haute": 1.0, "moyenne": 0.5, "à vérifier": 0.25}
NUM_CTX = 4096                  # contexte du LLM : assez pour 8 extraits, et tient mieux dans les 4 Go du GPU
GARDER_EN_MEMOIRE = "30m"       # le LLM reste chargé 30 min après la dernière question

SYSTEME_ASSISTANT = (
    "Tu es un assistant qui répond à des questions sur les sociétés cotées à la Bourse de Tunis, "
    "uniquement à partir des extraits fournis. Cite les extraits utilisés entre crochets, par exemple [2]. "
    "Si les extraits ne permettent pas de répondre, dis-le. Attention : le dividende « au titre de "
    "l'exercice N » est décidé par l'assemblée générale de l'année N+1 ; ne confonds pas les années. "
    "Réponds en français, de façon courte et précise."
)


def normaliser(texte) -> str:
    t = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c
                for c in unicodedata.normalize("NFKD", str(texte)))
    return " ".join(t.encode("ascii", "ignore").decode().upper().split())


# =========================================================================== #
# 1. RAG
# =========================================================================== #
class MoteurRAG:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.passages = pd.read_parquet(D_RAG / "passages.parquet")
        self.passages["date"] = pd.to_datetime(self.passages["date"])
        self.vecteurs = np.load(D_RAG / "vecteurs.npy").astype("float32")
        assert len(self.vecteurs) == len(self.passages), "vecteurs et passages ne correspondent pas"
        self.societes_norm = self.passages["societe"].map(normaliser)
        self.emb = SentenceTransformer(MODELE_EMBEDDINGS, device="cpu")

    def encoder_question(self, question: str) -> np.ndarray:
        return self.emb.encode(["query: " + question], normalize_embeddings=True)[0].astype("float32")

    def rechercher(self, question: str, k: int = 5, societe: str | None = None,
                   annee_ag: int | None = None) -> pd.DataFrame:
        filtre = np.ones(len(self.passages), dtype=bool)
        if societe:
            filtre &= self.societes_norm.str.contains(normaliser(societe), regex=False).values
        if annee_ag:
            filtre &= self.passages["annee_ag"].eq(annee_ag).values
        idx = np.flatnonzero(filtre)
        if not len(idx):
            return self.passages.iloc[0:0].assign(score=[])
        q = self.encoder_question(question)
        s = self.vecteurs[idx] @ q
        rang = s.copy()
        if "dividend" in normaliser(question).lower():
            # Comme au 06c (section 8) : priorité aux passages où les règles ont vu un montant « par action »
            sous = self.passages.iloc[idx]
            rang += 0.03 * sous["montant_par_action"].fillna(False).astype(bool).values \
                + 0.01 * sous["parle_dividende"].fillna(False).astype(bool).values
        ordre = np.argsort(-rang)[:k]
        res = self.passages.iloc[idx[ordre]].copy()
        res["score"] = s[ordre]
        return res

    @staticmethod
    def construire_prompt(question: str, trouves: pd.DataFrame) -> str:
        extraits = "\n\n".join(
            f"[{n}] ({r['societe']}, bulletin du {r['date']:%d/%m/%Y}, page {r['page']})\n{r['texte']}"
            for n, (_, r) in enumerate(trouves.iterrows(), start=1))
        return f"Extraits :\n{extraits}\n\nQuestion : {question}"


def modeles_qwen_ollama() -> list[tuple[str, float]]:
    """Modèles Qwen installés dans Ollama, du plus gros (le plus capable) au plus petit."""
    import ollama
    try:
        liste = ollama.list()
    except Exception:
        return []
    modeles = getattr(liste, "models", None) or liste.get("models", [])
    res = []
    for m in modeles:
        nom = getattr(m, "model", None) or m.get("model") or m.get("name")
        taille = getattr(m, "size", None) or m.get("size") or 0
        if nom and "qwen" in nom.lower():
            res.append((nom, taille / 1e9))
    return sorted(res, key=lambda x: -x[1])


def repondre_flux(modele: str, prompt: str, max_jetons: int = 350, systeme: str | None = None):
    """Génère la réponse du LLM mot à mot (streaming) via Ollama, sans « réflexion » cachée."""
    import ollama
    messages = [{"role": "system", "content": systeme or SYSTEME_ASSISTANT}, {"role": "user", "content": prompt}]
    options = {"temperature": 0, "num_predict": max_jetons, "num_ctx": NUM_CTX}
    try:
        flux = ollama.chat(model=modele, messages=messages, stream=True, think=False, options=options,
                           keep_alive=GARDER_EN_MEMOIRE)
        premier = next(flux)
    except Exception as exc:
        if "think" not in str(exc).lower():
            raise
        flux = ollama.chat(model=modele, messages=messages, stream=True, options=options,
                           keep_alive=GARDER_EN_MEMOIRE)
        premier = next(flux)
    for morceau in _chain([premier], flux):
        texte = morceau["message"]["content"]
        if texte:
            yield texte


def prechauffer(modele: str) -> None:
    """Charge le LLM en mémoire (GPU) à l'avance, pour que la 1re question de la démo soit rapide."""
    import ollama
    ollama.generate(model=modele, prompt="", keep_alive=GARDER_EN_MEMOIRE, options={"num_ctx": NUM_CTX})


def _chain(*iterables):
    for it in iterables:
        yield from it


# =========================================================================== #
# 2. Prédiction du dividende (modèle retenu au 06d)
# =========================================================================== #
class MoteurPrediction:
    def __init__(self):
        import joblib

        self.notice = json.loads((D_FINAL / "modele_retenu" / "notice.json").read_text(encoding="utf-8"))
        self.modele = joblib.load(D_FINAL / "modele_retenu" / "modele.joblib")
        self.variables = self.notice["variables"]
        self.classes = self.notice["classes"]
        self.variation = self.notice["variation_habituelle_par_classe"]
        self.base = pd.read_csv(D_FINAL / "base_modele.csv")
        self.dividendes = pd.read_csv(D_FINAL / "dividendes.csv")
        self.predictions_06d = pd.read_csv(D_FINAL / "predictions_tous_modeles.csv")

    # Variables qui viennent des comptes (inconnus pour l'exercice à venir) : hypothèse « comme l'an dernier »
    VARIABLES_COMPTES = ["rentabilite_cp", "marge_nette", "croissance_benefice", "croissance_revenus", "solidite",
                         "tresorerie_actifs", "flux_sur_benefice", "taille", "perte"]

    @property
    def dernier_exercice(self) -> int:
        return int(self.dividendes.loc[self.dividendes["dpa"].notna(), "exercice"].max())

    def base_futur(self) -> pd.DataFrame:
        """Une ligne par société pour l'exercice À VENIR (dernier exercice connu + 1), construite comme au 06d :
        - variables de dividende : vraies (dernier dividende voté, son évolution, années d'affilée) ;
        - variables de comptes : comptes de l'exercice à venir pas encore publiés → hypothèse « comme le dernier
          exercice connu » (modifiable dans l'application)."""
        N = self.dernier_exercice                     # dernier dividende voté (ex. exercice 2025, voté en 2026)
        div = (self.dividendes[self.dividendes["dpa"].notna()]
               .sort_values("exercice").drop_duplicates(["isin", "exercice"], keep="last"))
        dpa = div.pivot_table(index="isin", columns="exercice", values="dpa", aggfunc="first")
        noms = div.drop_duplicates("isin", keep="last").set_index("isin")["societe"]
        conf = div[div["exercice"] == N].set_index("isin")["confiance"]
        isins = dpa.index[dpa.get(N).notna()] if N in dpa else []
        comptes = self.base[self.base["exercice"] == N].drop_duplicates("isin").set_index("isin")

        lignes = []
        for isin in isins:
            d_n = float(dpa.loc[isin, N])
            d_n1 = dpa.loc[isin, N - 1] if (N - 1) in dpa else np.nan
            serie = 0                                         # années de dividende d'affilée jusqu'à N inclus
            for an in range(N, int(dpa.columns.min()) - 1, -1):
                v = dpa.loc[isin, an] if an in dpa else np.nan
                if pd.notna(v) and v > 0:
                    serie += 1
                else:
                    break
            l = {"isin": isin, "societe": noms.get(isin), "exercice": N + 1, "dpa_prec": d_n,
                 "evolution_dpa_prec": np.clip((d_n - d_n1) / d_n1, -5, 5) if pd.notna(d_n1) and d_n1 else np.nan,
                 "annees_de_dividende": serie, "confiance": conf.get(isin), "dpa": np.nan}
            c = comptes.loc[isin] if isin in comptes.index else None
            for v in self.VARIABLES_COMPTES:
                l[v] = c[v] if c is not None else np.nan
            bpa = c["resultat_par_action"] if c is not None else np.nan
            rn = c["resultat_net"] if c is not None else np.nan
            dv = c["dividendes_verses"] if c is not None else np.nan
            # dividendes versés l'an prochain ≈ versés cette année × évolution du dividende, ÷ bénéfice de N
            dv_futur = dv * d_n / d_n1 if pd.notna(dv) and pd.notna(d_n1) and d_n1 else np.nan
            l["distribution_prec"] = np.clip(dv_futur / rn, -5, 5) if pd.notna(dv_futur) and pd.notna(rn) and rn \
                else (np.clip(d_n / bpa, -5, 5) if pd.notna(bpa) and bpa else np.nan)
            l["dpa_sur_bpa"] = np.clip(d_n / bpa, -5, 5) if pd.notna(bpa) and bpa else np.nan
            l["avec_comptes"] = c is not None and pd.notna(rn)
            lignes.append(l)
        return pd.DataFrame(lignes).sort_values("societe").reset_index(drop=True)

    def variations_par_classe(self) -> dict:
        """Variations réelles du dividende observées pour chaque classe (base d'apprentissage du 06d)."""
        b = self.base[(self.base["dpa_prec"] > 0) & self.base["classe"].notna()]
        var = (b["dpa"] / b["dpa_prec"] - 1).groupby(b["classe"]).apply(lambda s: s.values)
        res = {}
        for c in self.classes:
            v = np.asarray(var.get(c, [self.variation.get(c, 0.0)]), dtype=float)
            if len(v) >= 10:                   # on écarte les 5 % extrêmes (dividende mal lu, division du nominal…)
                lo, hi = np.percentile(v, [5, 95])
                v = v[(v >= lo) & (v <= hi)]
            res[c] = v
        res["aucun"] = np.array([-1.0])
        return res

    def trajectoires(self, ligne: pd.DataFrame, horizon: int = 3, croissance_benefice: float | None = None,
                     n: int = 400, graine: int = 0) -> pd.DataFrame:
        """Prévision sur plusieurs années, en enchaînant le modèle d'une année sur l'autre.

        - Trajectoire centrale : formule du 06d (dividende précédent × (1 + variation attendue)), appliquée
          année après année ; le dividende prévu devient le « dividende précédent » de l'année suivante.
        - Fourchette : 400 trajectoires simulées. Chaque année, la tendance est tirée selon les probabilités du
          modèle, puis l'ampleur selon les variations réellement observées pour cette tendance (2016-2025).
        - Comptes futurs : hypothèse « comme le dernier exercice connu » ; `croissance_benefice` (par an) modifie
          la croissance du bénéfice et le bénéfice par action.
        """
        rng = np.random.default_rng(graine)
        var_cl = self.variations_par_classe()
        var_moy = np.array([self.variation.get(c, 0.0) for c in self.classes])
        base = ligne.iloc[[0]].copy()
        if croissance_benefice is not None:
            base["croissance_benefice"] = croissance_benefice
        g = float(base["croissance_benefice"].iloc[0]) if pd.notna(base["croissance_benefice"].iloc[0]) else 0.0
        bpa0 = (base["dpa_prec"].iloc[0] / base["dpa_sur_bpa"].iloc[0]
                if pd.notna(base["dpa_sur_bpa"].iloc[0]) and base["dpa_sur_bpa"].iloc[0] else np.nan)
        an0 = int(base["exercice"].iloc[0])

        def avancer(etat: pd.DataFrame, nouveau: np.ndarray, pas: int) -> pd.DataFrame:
            e = etat.copy()
            ancien = e["dpa_prec"].values.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                e["evolution_dpa_prec"] = np.where(ancien > 0, np.clip(nouveau / ancien - 1, -5, 5), np.nan)
                e["distribution_prec"] = np.where(ancien > 0, e["distribution_prec"].values * nouveau / ancien,
                                                  e["distribution_prec"].values)
                bpa = bpa0 * (1 + g) ** pas if pd.notna(bpa0) else np.nan
                e["dpa_sur_bpa"] = np.clip(nouveau / bpa, -5, 5) if pd.notna(bpa) and bpa else e["dpa_sur_bpa"]
            e["distribution_prec"] = e["distribution_prec"].clip(-5, 5)
            e["annees_de_dividende"] = np.where(nouveau > 0, e["annees_de_dividende"].values + 1, 0)
            e["dpa_prec"] = nouveau
            return e

        # Trajectoire centrale (déterministe, formule du notebook)
        centre, etat, lignes = [], base.copy(), []
        for pas in range(horizon):
            r = self.predire(etat).iloc[0]
            centre.append(float(r["dpa_predit"]))
            lignes.append({"exercice": an0 + pas, "classe": r["classe_predite"], "confiance": float(r["proba_max"]),
                           **{f"p_{c}": float(r[c]) for c in self.classes}})
            etat = avancer(etat, np.array([r["dpa_predit"]]), pas + 1)

        # Fourchette (simulation)
        etat = pd.concat([base] * n, ignore_index=True)
        chemins = np.zeros((n, horizon))
        for pas in range(horizon):
            X = etat[self.variables].astype(float)
            proba = (np.mean([mm.predict_proba(X) for mm in self.modele.values()], axis=0)
                     if isinstance(self.modele, dict) else self.modele.predict_proba(X))
            u = rng.random(n)[:, None]
            k = (proba.cumsum(1) < u).sum(1).clip(0, len(self.classes) - 1)
            var = np.array([rng.choice(var_cl[self.classes[j]]) for j in k])
            nouveau = np.maximum(etat["dpa_prec"].values.astype(float) * (1 + var), 0).round(3)
            chemins[:, pas] = nouveau
            etat = avancer(etat, nouveau, pas + 1)

        res = pd.DataFrame(lignes)
        res["central"] = np.round(centre, 3)
        res["bas"] = np.percentile(chemins, 10, axis=0).round(3)
        res["haut"] = np.percentile(chemins, 90, axis=0).round(3)
        res["mediane"] = np.median(chemins, axis=0).round(3)
        res["proba_pas_de_dividende"] = (chemins == 0).mean(0).round(3)
        return res

    def predire(self, lignes: pd.DataFrame) -> pd.DataFrame:
        """Probabilité de chaque classe et dividende prédit = DPA précédent × (1 + variation attendue)."""
        X = lignes[self.variables].astype(float)
        if isinstance(self.modele, dict):                      # cas « ensemble » : moyenne des modèles
            proba = np.mean([m.predict_proba(X) for m in self.modele.values()], axis=0)
        else:
            proba = self.modele.predict_proba(X)
        var = np.array([self.variation.get(c, 0.0) for c in self.classes])
        res = pd.DataFrame(proba, columns=self.classes, index=lignes.index)
        res["classe_predite"] = np.array(self.classes)[proba.argmax(1)]
        res["proba_max"] = proba.max(1)
        res["dpa_predit"] = (lignes["dpa_prec"].astype(float) * (1 + proba @ var)).clip(lower=0).round(3)
        return res


# =========================================================================== #
# 3. Portefeuille (notebook 07)
# =========================================================================== #
class Marche:
    def __init__(self):
        panel = pd.read_csv(D_MARCHE / "panel_marche.csv", parse_dates=["date"])
        col = "cloture_propre" if "cloture_propre" in panel.columns else "cloture"
        self.prix = panel.pivot_table(index="date", columns="isin", values=col, aggfunc="last").sort_index()
        self.echange = (panel.assign(e=panel["etat"].eq("echange"))
                        .pivot_table(index="date", columns="isin", values="e", aggfunc="max")
                        .reindex(self.prix.index).fillna(False).astype(bool))
        self.capitaux = (panel.pivot_table(index="date", columns="isin", values="capitaux", aggfunc="sum")
                         .reindex(self.prix.index))
        ref = pd.read_csv(D_MARCHE / "referentiel_actions.csv").drop_duplicates("isin").set_index("isin")
        self.noms = ref["nom"]

    def univers(self, pred: pd.DataFrame, liquidite_min: float, part_seances_min: float,
                date_fin=None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Actions retenues (notebook 07, section 4). `pred` : index isin, colonnes dpa_predit/confiance/proba_max."""
        p = self.prix.loc[:date_fin]
        infos = pd.DataFrame({
            "nom": self.noms.reindex(p.columns),
            "part_seances_echangees": self.echange.loc[:date_fin].mean(),
            "capitaux_moyens": self.capitaux.loc[:date_fin].mean(),
            "cours": p.ffill().iloc[-1],
            "seances_avec_cours": p.notna().sum(),
        })
        infos["nom"] = infos["nom"].fillna(pred.get("societe", pd.Series(dtype=str)).reindex(infos.index))
        for c in ["dpa_predit", "confiance", "proba_max", "source_dpa"]:
            infos[c] = pred[c].reindex(infos.index) if c in pred else np.nan
        infos["rendement_dividende"] = infos["dpa_predit"] / infos["cours"]
        garde = ((infos["capitaux_moyens"] >= liquidite_min)
                 & (infos["part_seances_echangees"] >= part_seances_min)
                 & infos["rendement_dividende"].between(0, 0.20)
                 & (infos["seances_avec_cours"] >= 0.8 * len(p)))
        infos["motif_exclusion"] = np.select(
            [infos["rendement_dividende"].isna(), ~infos["rendement_dividende"].between(0, 0.20),
             infos["capitaux_moyens"] < liquidite_min, infos["part_seances_echangees"] < part_seances_min],
            ["pas de dividende prédit", "rendement de dividende invraisemblable", "pas assez liquide",
             "trop peu échangée"], "historique de cours incomplet")
        infos.loc[garde, "motif_exclusion"] = ""
        return infos[garde].copy(), infos

    def covariance(self, isins, date_fin=None):
        """Risque annuel + corrélations rapprochées de la moyenne (Ledoit-Wolf), rendements hebdomadaires."""
        p = self.prix.loc[:date_fin, isins].ffill(limit=10)
        r = np.log(p).diff().iloc[1:].clip(-0.07, 0.07).fillna(0.0)
        r_sem = r.groupby(np.arange(len(r)) // 5).sum()
        vol = r_sem.std().replace(0, 1e-4) * np.sqrt(52)
        z = (r_sem - r_sem.mean()) / r_sem.std().replace(0, 1e-4)
        brute = np.corrcoef(z.values.T)
        n = len(isins)
        cible = np.full((n, n), brute[np.triu_indices(n, 1)].mean())
        np.fill_diagonal(cible, 1.0)
        retrait = LedoitWolf().fit(z.values).shrinkage_
        corr = retrait * cible + (1 - retrait) * brute
        return pd.DataFrame(corr * np.outer(vol, vol), index=isins, columns=isins), retrait

    def rendement_cours(self, isins, date_fin=None):
        p = self.prix.loc[:date_fin, isins]
        return (p.ffill().iloc[-1] / p.bfill().iloc[0] - 1).values


def optimiser(mu, sigma, objectif, poids_max, aversion=2.5, taux_sans_risque=0.075, cible=None):
    n = len(mu)
    mu, S = np.asarray(mu), np.asarray(sigma)
    contraintes = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if objectif == "variance_min":
        f = lambda w: w @ S @ w
    elif objectif == "utilite":
        f = lambda w: -(w @ mu - aversion / 2 * w @ S @ w)
    elif objectif == "sharpe":
        f = lambda w: -(w @ mu - taux_sans_risque) / np.sqrt(w @ S @ w)
    elif objectif == "frontiere":
        f = lambda w: w @ S @ w
        contraintes.append({"type": "eq", "fun": lambda w: w @ mu - cible})
    elif objectif == "dividende_max":
        f = lambda w: -(w @ mu)
        risque_max = np.sqrt(np.ones(n) / n @ S @ (np.ones(n) / n))
        contraintes.append({"type": "ineq", "fun": lambda w: risque_max - np.sqrt(w @ S @ w)})
    poids_max = max(poids_max, 1.0 / n + 1e-6)          # sinon impossible de tout investir
    res = minimize(f, np.ones(n) / n, method="SLSQP", bounds=[(0, poids_max)] * n,
                   constraints=contraintes, options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def black_litterman(univ, sigma, aversion, tau, taux_sans_risque):
    S = sigma.values
    w_marche = univ["capitaux_moyens"].values / univ["capitaux_moyens"].sum()
    pi = aversion * S @ w_marche
    y = univ["rendement_dividende"].values
    q = pi + (y - w_marche @ y)
    c = univ["confiance"].map(CONFIANCE).fillna(0.25).values * univ["proba_max"].fillna(0.5).values
    omega = np.diag(tau * np.diag(S) / np.maximum(c, 0.05))
    a = np.linalg.inv(tau * S) + np.linalg.inv(omega)
    mu_bl = np.linalg.solve(a, np.linalg.inv(tau * S) @ pi + np.linalg.inv(omega) @ q)
    return pd.DataFrame({"nom": univ["nom"], "poids_marche": w_marche, "equilibre": taux_sans_risque + pi,
                         "opinion": taux_sans_risque + q, "confiance_opinion": c,
                         "rendement_BL": taux_sans_risque + mu_bl}, index=univ.index)


def caracteristiques(w, mu, sigma, dividende, taux_sans_risque):
    w = np.asarray(w)
    risque = float(np.sqrt(w @ np.asarray(sigma) @ w))
    rendement = float(w @ np.asarray(mu))
    return {"rendement attendu": rendement, "dont dividendes": float(w @ np.asarray(dividende)),
            "risque (volatilité)": risque, "ratio de Sharpe": (rendement - taux_sans_risque) / risque,
            "nombre d'actions (> 1 %)": int((w > 0.01).sum()), "poids maximal": float(w.max())}


def frontiere(mu, sigma, poids_max, n_points=20):
    S = np.asarray(sigma)
    w_min = optimiser(mu, sigma, "variance_min", poids_max)
    haut = np.sort(mu)[-max(1, int(round(1 / poids_max))):].mean()
    points = []
    for cible in np.linspace(w_min @ mu, haut, n_points):
        w = optimiser(mu, sigma, "frontiere", poids_max, cible=cible)
        if abs(w @ mu - cible) < 1e-3:
            points.append({"rendement": float(w @ mu), "risque": float(np.sqrt(w @ S @ w))})
    return pd.DataFrame(points)
