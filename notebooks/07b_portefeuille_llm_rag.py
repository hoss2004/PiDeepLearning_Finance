# %% [markdown]
# # 07b — Portefeuille avec LLM et RAG
#
# **Module 7** : optimiser la diversification et l'allocation d'un portefeuille — ici, avec un **LLM** et un **RAG**.
#
# Le notebook 07 construit le portefeuille par les mathématiques (Ledoit-Wolf, Markowitz, Black-Litterman).
# Celui-ci **garde exactement ce calcul** et ajoute trois rôles pour le LLM :
#
# | Étape | Qui fait quoi |
# |---|---|
# | ① Comprendre la demande | Le **LLM** transforme une phrase (« 50 000 DT, prudent, pas de banques ») en paramètres JSON, vérifiés ensuite par des règles |
# | ② Calculer les poids | **Black-Litterman** (notebook 07), à partir des dividendes prévus (module 6) — jamais le LLM |
# | ③ Expliquer | Le **LLM** explique le portefeuille à partir des vrais chiffres du calcul et des extraits retrouvés par le **RAG** |
# | ④ Surveiller | Le **RAG** cherche dans les bulletins du CMF les événements récents de chaque action ; le **LLM** les résume en alertes |
#
# **Règle de sécurité** : le LLM ne choisit aucun pourcentage. Chaque chiffre qu'il écrit est vérifié automatiquement
# contre les chiffres du calcul (section 9). InvestIQ informe, il ne conseille pas.
#
# **Entrées** : `clean_data` (cours et liquidité 2025, notebook 02) et `dividende_final` (dividendes lus, modèle retenu
# et passages des bulletins, notebooks 06c+06d).

# %% [markdown]
# ## 1. Installation
#
# **Settings → Internet : On**, **Accelerator : GPU T4**. Le LLM (Qwen2.5-3B-Instruct) et le modèle d'embeddings
# (multilingual-e5-small) sont téléchargés depuis Hugging Face.

# %%
import importlib.util, subprocess, sys
for paquet in ["sentence_transformers"]:
    if importlib.util.find_spec(paquet) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=False)

# %% [markdown]
# ## 2. Configuration

# %%
import os, re, json, time, difflib, unicodedata, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from IPython.display import display, Markdown

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.width", 200)


def _dossier_entree():
    if os.environ.get("BVMT_ENTREE"):
        return Path(os.environ["BVMT_ENTREE"])
    if Path("/kaggle/input").exists():
        return Path("/kaggle/input")
    return Path.cwd().parent / "data"          # exécution locale depuis notebooks/


CONFIG = {
    "entree": _dossier_entree(),
    "sortie": Path(os.environ.get("BVMT_SORTIE", "/kaggle/working/07b_llm_rag" if Path("/kaggle/working").exists()
                                  else "sorties_07b")),
    "taux_sans_risque": 0.075,           # TMM 2025 ≈ 7,50 % (BCT)
    "tau": 0.05,                         # incertitude sur l'équilibre du marché (Black-Litterman)
    "liquidite_min": 20_000,             # capitaux échangés moyens par séance (DT)
    "part_seances_min": 0.50,
    "profils": {"prudent": {"aversion": 6.0, "poids_max": 0.12},
                "equilibre": {"aversion": 2.5, "poids_max": 0.15},
                "dynamique": {"aversion": 1.0, "poids_max": 0.25}},
    "modele_embeddings": "intfloat/multilingual-e5-small",   # le même qu'au 06c
    "modele_llm": "Qwen/Qwen2.5-3B-Instruct",                 # le même qu'au 06c (sur GPU)
    "modele_llm_local": "qwen2.5:3b",                         # le même modèle via Ollama, pour tester sur un PC
}
CONFIG["sortie"].mkdir(parents=True, exist_ok=True)


def normaliser(texte):
    t = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in unicodedata.normalize("NFKD", str(texte)))
    return " ".join(t.encode("ascii", "ignore").decode().upper().split())


def trouver(nom):
    trouves = sorted(CONFIG["entree"].rglob(nom))
    return trouves[0] if trouves else None


print("Entrées :", CONFIG["entree"], "| sorties :", CONFIG["sortie"])

# %% [markdown]
# ## 3. Les données
#
# - **Cours et liquidité** 2025, séance par séance (notebook 02).
# - **Dividendes votés** lus dans les bulletins (06c) et **modèle retenu** (06d) pour prévoir le prochain dividende.
# - **Passages des bulletins du CMF** : la base du RAG.

# %%
panel = pd.read_csv(trouver("panel_marche.csv"), parse_dates=["date"])
col_prix = "cloture_propre" if "cloture_propre" in panel.columns else "cloture"
prix = panel.pivot_table(index="date", columns="isin", values=col_prix, aggfunc="last").sort_index()
echange = (panel.assign(e=panel["etat"].eq("echange")).pivot_table(index="date", columns="isin", values="e", aggfunc="max")
           .reindex(prix.index).fillna(False).astype(bool))
capitaux = panel.pivot_table(index="date", columns="isin", values="capitaux", aggfunc="sum").reindex(prix.index)
noms = pd.read_csv(trouver("referentiel_actions.csv")).drop_duplicates("isin").set_index("isin")["nom"]

dividendes = pd.read_csv(trouver("dividendes.csv"))
base = pd.read_csv(trouver("base_modele.csv"))
notice = json.loads(trouver("notice.json").read_text(encoding="utf-8"))
passages = pd.read_parquet(trouver("passages.parquet"))
passages["date"] = pd.to_datetime(passages["date"])
print(f"Cours : {prix.shape[1]} actions × {prix.shape[0]} séances ({prix.index.min():%d/%m/%Y} → {prix.index.max():%d/%m/%Y})")
print(f"Dividendes lus : {dividendes['dpa'].notna().sum()} | base du modèle : {len(base)} exemples | "
      f"passages du RAG : {len(passages):,}".replace(",", " "))

# %% [markdown]
# ## 4. Les secteurs
#
# Le référentiel de la BVMT ne donne pas le secteur. Il est indispensable pour comprendre une demande comme
# « pas de banques ». Le tableau ci-dessous est écrit à la main, société par société, pour qu'il puisse être vérifié.

# %%
SECTEURS = {
    "Banques": ["AMEN BANK", "ATB", "ATTUARI BANK", "BH BANK", "BIAT", "BNA", "BT", "BTE (ADP)", "STB", "UBCI", "UIB",
                "WIFACK INT BANK"],
    "Leasing": ["ATL", "ATTUARI LEASING", "BEST LEASE", "BH LEASING", "CIL", "HANNIBAL LEASE", "TUNISIE LEASING F"],
    "Assurances": ["ASSU MAGHREBIA VIE", "ASSUR MAGHREBIA", "ASTREE", "BH ASSURANCE", "BNA ASSURANCES", "STAR", "TUNIS RE"],
    "Sociétés d'investissement": ["PLAC. TSIE-SICAF", "SPDIT - SICAF", "TUNINVEST-SICAR"],
    "Agroalimentaire": ["SFBT", "DELICE HOLDING", "LAND OR", "POULINA GP HOLDING"],
    "Distribution": ["MONOPRIX", "MAGASIN GENERAL", "SOTUMAG"],
    "Automobile": ["ARTES", "CITY CARS", "ENNAKL AUTOMOBILES", "UADH", "STA", "STIP"],
    "Industrie et matériaux": ["CARTHAGE CEMENT", "CIMENTS DE BIZERTE", "SOMOCER", "SOTEMAIL", "SANIMED", "SOTUVER", "TPR",
                               "SOTIPAPIER", "ALKIMIA", "AIR LIQUIDE TSIE", "ICF", "MPBS", "ATELIER MEUBLE INT",
                               "OFFICEPLAST", "EURO-CYCLES"],
    "Équipements électriques": ["AETECH", "ASSAD", "SIAME", "ONE TECH HOLDING"],
    "Santé": ["UNIMED", "SIPHAT"],
    "Biens de consommation": ["SAH", "NEW BODY LINE"],
    "Technologie et télécoms": ["SOTETEL", "TELNET HOLDING", "SMART TUNISIE", "CELLCOM"],
    "Immobilier": ["ESSOUKNA", "SIMPAR", "SITS"],
    "Transport et énergie": ["TUNISAIR", "SOTRAPIL"],
    "Holdings diversifiées": ["TAWASOL GP HOLDING"],
}
FINANCE = ["Banques", "Leasing", "Assurances", "Sociétés d'investissement"]
secteur_de = {nom: s for s, liste in SECTEURS.items() for nom in liste}
secteurs = pd.DataFrame({"isin": noms.index, "nom": noms.values})
secteurs["secteur"] = secteurs["nom"].map(secteur_de).fillna("Autres")
secteurs["financier"] = secteurs["secteur"].isin(FINANCE)
print("Sociétés sans secteur :", secteurs.loc[secteurs["secteur"] == "Autres", "nom"].tolist() or "aucune")
display(secteurs["secteur"].value_counts().rename("sociétés").to_frame())
secteurs.to_csv(CONFIG["sortie"] / "secteurs.csv", index=False)

# %% [markdown]
# ## 5. Le prochain dividende de chaque action (module 6)
#
# Le modèle retenu au 06d prévoit le dividende de l'**exercice à venir** (voté l'année suivante). Les comptes de cet
# exercice n'étant pas encore publiés, on suppose qu'ils ressemblent à ceux du dernier exercice connu.

# %%
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

VARIABLES, CLASSES = notice["variables"], notice["classes"]
VARIATION = notice["variation_habituelle_par_classe"]
try:
    MODELE = joblib.load(trouver("modele.joblib"))
    origine_modele = "modele.joblib du 06d"
except Exception as exc:          # version de scikit-learn différente : on le réentraîne exactement comme au 06d
    y = base["classe"].map({c: k for k, c in enumerate(CLASSES)}).values
    poids = compute_sample_weight("balanced", y) * base["poids"].values
    MODELE = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
    MODELE.fit(base[VARIABLES], y, sample_weight=poids)
    origine_modele = f"réentraîné comme au 06d ({type(exc).__name__})"

N = int(dividendes.loc[dividendes["dpa"].notna(), "exercice"].max())
div = dividendes[dividendes["dpa"].notna()].sort_values("exercice").drop_duplicates(["isin", "exercice"], keep="last")
dpa = div.pivot_table(index="isin", columns="exercice", values="dpa", aggfunc="first")
comptes = base[base["exercice"] == N].drop_duplicates("isin").set_index("isin")
lignes = []
for isin in dpa.index[dpa[N].notna()]:
    d_n, d_n1 = float(dpa.loc[isin, N]), dpa.loc[isin, N - 1] if (N - 1) in dpa else np.nan
    serie = 0
    for an in range(N, int(dpa.columns.min()) - 1, -1):
        v = dpa.loc[isin, an] if an in dpa else np.nan
        if pd.notna(v) and v > 0:
            serie += 1
        else:
            break
    c = comptes.loc[isin] if isin in comptes.index else None
    l = {"isin": isin, "dpa_prec": d_n, "annees_de_dividende": serie,
         "evolution_dpa_prec": np.clip((d_n - d_n1) / d_n1, -5, 5) if pd.notna(d_n1) and d_n1 else np.nan,
         "confiance": div[(div["isin"] == isin) & (div["exercice"] == N)]["confiance"].iloc[0]}
    for v in ["rentabilite_cp", "marge_nette", "croissance_benefice", "croissance_revenus", "solidite",
              "tresorerie_actifs", "flux_sur_benefice", "taille", "perte"]:
        l[v] = c[v] if c is not None else np.nan
    bpa = c["resultat_par_action"] if c is not None else np.nan
    l["dpa_sur_bpa"] = np.clip(d_n / bpa, -5, 5) if pd.notna(bpa) and bpa else np.nan
    rn, dv = (c["resultat_net"], c["dividendes_verses"]) if c is not None else (np.nan, np.nan)
    dv_f = dv * d_n / d_n1 if pd.notna(dv) and pd.notna(d_n1) and d_n1 else np.nan
    l["distribution_prec"] = np.clip(dv_f / rn, -5, 5) if pd.notna(dv_f) and pd.notna(rn) and rn else l["dpa_sur_bpa"]
    lignes.append(l)
futur = pd.DataFrame(lignes).set_index("isin")
proba = MODELE.predict_proba(futur[VARIABLES].astype(float))
var = np.array([VARIATION.get(c, 0.0) for c in CLASSES])
futur["tendance"] = np.array(CLASSES)[proba.argmax(1)]
futur["proba_max"] = proba.max(1)
futur["dpa_predit"] = (futur["dpa_prec"] * (1 + proba @ var)).clip(lower=0).round(3)
futur["nom"] = noms.reindex(futur.index).fillna(div.drop_duplicates("isin", keep="last").set_index("isin")["societe"])
print(f"Modèle : {notice['modele']} ({origine_modele}) | prévisions de l'exercice {N + 1} : {len(futur)} sociétés")
display(futur[["nom", "dpa_prec", "dpa_predit", "tendance", "proba_max"]].sort_values("dpa_predit", ascending=False).head(10))

# %% [markdown]
# ## 6. Le calcul du portefeuille (repris du notebook 07)
#
# Univers investissable, risque (Ledoit-Wolf sur les rendements hebdomadaires), Black-Litterman et optimisation :
# les mêmes fonctions qu'au 07, regroupées dans `construire()`, qui accepte maintenant des **exclusions** de secteurs
# ou de sociétés et des **sociétés imposées** par l'investisseur.

# %%
def covariance(isins):
    p = prix[isins].ffill(limit=10)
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
    return pd.DataFrame(corr * np.outer(vol, vol), index=isins, columns=isins)


def optimiser(mu, S, objectif, poids_max, aversion):
    n = len(mu)
    mu, S = np.asarray(mu), np.asarray(S)
    poids_max = max(poids_max, 1 / n + 1e-6)
    contraintes = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if objectif == "dividendes":       # le plus de dividendes, sans dépasser le risque du portefeuille à poids égaux
        f = lambda w: -(w @ mu)
        risque_max = np.sqrt(np.ones(n) / n @ S @ (np.ones(n) / n))
        contraintes.append({"type": "ineq", "fun": lambda w: risque_max - np.sqrt(w @ S @ w)})
    else:                              # rendement − δ/2 × risque
        f = lambda w: -(w @ mu - aversion / 2 * w @ S @ w)
    res = minimize(f, np.ones(n) / n, method="SLSQP", bounds=[(0, poids_max)] * n, constraints=contraintes,
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


CONFIANCE = {"haute": 1.0, "moyenne": 0.5, "à vérifier": 0.25}


def construire(params):
    """Portefeuille pour des paramètres validés (voir section 8). Renvoie le détail par action et les totaux."""
    reg = CONFIG["profils"][params["profil"]]
    infos = pd.DataFrame({"nom": noms.reindex(prix.columns), "part_seances": echange.mean(),
                          "capitaux_moyens": capitaux.mean(), "cours": prix.ffill().iloc[-1],
                          "seances_avec_cours": prix.notna().sum()})
    infos = infos.join(futur[["dpa_prec", "dpa_predit", "tendance", "proba_max", "confiance"]], how="inner")
    infos = infos.join(secteurs.set_index("isin")[["secteur"]])
    infos["rendement_dividende"] = infos["dpa_predit"] / infos["cours"]
    impose = infos.index[infos["nom"].isin(params["inclure_societes"])]
    garde = ((infos["capitaux_moyens"] >= CONFIG["liquidite_min"]) & (infos["part_seances"] >= CONFIG["part_seances_min"])
             & infos["rendement_dividende"].between(0, 0.20) & (infos["seances_avec_cours"] >= 0.8 * len(prix)))
    garde |= infos.index.isin(impose)
    garde &= ~infos["secteur"].isin(params["exclure_secteurs"]) & ~infos["nom"].isin(params["exclure_societes"])
    univ = infos[garde].copy()
    if len(params["inclure_societes"]) >= 3:          # l'investisseur a donné sa liste : on s'y limite
        univ = univ.loc[univ.index.intersection(impose)]
    if len(univ) < 3:
        raise ValueError(f"Seulement {len(univ)} action(s) après les exclusions : impossible de diversifier.")
    isins = list(univ.index)
    S = covariance(isins)
    w_m = univ["capitaux_moyens"].values / univ["capitaux_moyens"].sum()
    pi = reg["aversion"] * S.values @ w_m
    y = univ["rendement_dividende"].values
    q = pi + (y - w_m @ y)
    c = univ["confiance"].map(CONFIANCE).fillna(0.25).values * univ["proba_max"].fillna(0.5).values
    tau = CONFIG["tau"]
    omega = np.diag(tau * np.diag(S.values) / np.maximum(c, 0.05))
    a = np.linalg.inv(tau * S.values) + np.linalg.inv(omega)
    mu_bl = np.linalg.solve(a, np.linalg.inv(tau * S.values) @ pi + np.linalg.inv(omega) @ q)
    rf = CONFIG["taux_sans_risque"]
    univ["rendement_bl"] = rf + mu_bl
    univ["equilibre"] = rf + pi
    mu = univ["rendement_dividende"].values if params["objectif"] == "dividendes" else univ["rendement_bl"].values
    w = optimiser(mu, S.values, params["objectif"], reg["poids_max"], reg["aversion"])
    univ["poids"] = w
    pf = univ[univ["poids"] > 0.005].sort_values("poids", ascending=False).copy()
    pf["poids"] = pf["poids"] / pf["poids"].sum()
    pf["actions"] = np.floor(params["montant"] * pf["poids"] / pf["cours"]).astype(int)
    pf["investi"] = (pf["actions"] * pf["cours"]).round(0)
    pf["dividende_attendu"] = (pf["actions"] * pf["dpa_predit"]).round(0)
    wv = univ["poids"].values
    totaux = {"montant": params["montant"], "investi": float(pf["investi"].sum()),
              "dividendes_attendus": float(pf["dividende_attendu"].sum()),
              "rendement_attendu": float(wv @ univ["rendement_bl"].values),
              "rendement_dividende": float(wv @ univ["rendement_dividende"].values),
              "risque": float(np.sqrt(wv @ S.values @ wv)), "nb_actions": int(len(pf)),
              "secteurs": pf.groupby("secteur")["poids"].sum().round(4).to_dict()}
    return pf, totaux


pf_test, tot_test = construire({"montant": 100_000, "profil": "equilibre", "objectif": "equilibre",
                                "exclure_secteurs": [], "exclure_societes": [], "inclure_societes": [], "horizon": 3})
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tot_test.items() if k != "secteurs"})
display(pf_test[["nom", "secteur", "poids", "actions", "dpa_predit", "rendement_dividende"]].head(8))

# %% [markdown]
# ## 7. Le RAG et le LLM
#
# - **R** : chaque passage des bulletins est encodé en vecteur (multilingual-e5-small, comme au 06c) ; une question est
#   comparée à tous les passages d'une société pour retrouver les plus proches.
# - **G** : Qwen2.5-3B-Instruct (comme au 06c) sur GPU. Sur un PC sans GPU, le même modèle via Ollama.

# %%
import torch
from sentence_transformers import SentenceTransformer

APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"
EMB = SentenceTransformer(CONFIG["modele_embeddings"], device=APPAREIL)


def encoder(textes, question=False):
    prefixe = "query: " if question else "passage: "
    return EMB.encode([prefixe + t for t in textes], batch_size=64, normalize_embeddings=True,
                      show_progress_bar=False).astype("float32")


t0 = time.perf_counter()
VECTEURS = None
for ancien in CONFIG["entree"].rglob("vecteurs.npy"):          # vecteurs déjà calculés au 06c, s'ils sont fournis
    pq = ancien.parent / "passages.parquet"
    if pq.exists() and pd.read_parquet(pq, columns=["texte"])["texte"].tolist() == passages["texte"].tolist():
        VECTEURS = np.load(ancien)
        break
origine_vecteurs = "repris du 06c" if VECTEURS is not None else "calculés ici"
if VECTEURS is None:
    VECTEURS = encoder(passages["texte"].tolist())
SOC_NORM = passages["societe"].map(normaliser)
print(f"{len(VECTEURS):,} passages, vecteurs {origine_vecteurs} en {time.perf_counter() - t0:.0f} s "
      f"(appareil : {APPAREIL})".replace(",", " "))


def rechercher(question, societe=None, depuis=None, k=4):
    filtre = np.ones(len(passages), dtype=bool)
    if societe:
        filtre &= SOC_NORM.str.contains(normaliser(societe), regex=False).values
    if depuis is not None:
        filtre &= (passages["date"] >= pd.Timestamp(depuis)).values
    idx = np.flatnonzero(filtre)
    if not len(idx):
        return passages.iloc[0:0].assign(score=[])
    s = VECTEURS[idx] @ encoder([question], question=True)[0]
    ordre = np.argsort(-s)[:k]
    res = passages.iloc[idx[ordre]].copy()
    res["score"] = s[ordre]
    return res


# --- LLM
def _ollama_disponible():
    try:
        import urllib.request
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


if APPAREIL == "cuda" or not _ollama_disponible():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(CONFIG["modele_llm"])
    LLM = AutoModelForCausalLM.from_pretrained(CONFIG["modele_llm"], dtype=torch.float16 if APPAREIL == "cuda"
                                               else torch.float32, device_map="auto" if APPAREIL == "cuda" else None).eval()
    BACKEND = f"transformers · {CONFIG['modele_llm']} · {APPAREIL}"

    def demander_llm(systeme, message, max_jetons=350):
        msgs = [{"role": "system", "content": systeme}, {"role": "user", "content": message}]
        entree = TOK.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                         return_dict=True).to(LLM.device)
        with torch.no_grad():
            sortie = LLM.generate(**entree, max_new_tokens=max_jetons, do_sample=False, pad_token_id=TOK.eos_token_id)
        return TOK.decode(sortie[0, entree["input_ids"].shape[1]:], skip_special_tokens=True).strip()
else:
    import ollama
    BACKEND = f"ollama · {CONFIG['modele_llm_local']} · PC sans GPU"

    def demander_llm(systeme, message, max_jetons=350):
        r = ollama.chat(model=CONFIG["modele_llm_local"], options={"temperature": 0, "num_predict": max_jetons,
                                                                   "num_ctx": 4096},
                        messages=[{"role": "system", "content": systeme}, {"role": "user", "content": message}])
        return r["message"]["content"].strip()


def lire_json(texte):
    """Premier objet JSON de la réponse du LLM (None s'il est illisible)."""
    m = re.search(r"\{.*\}", texte, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except json.JSONDecodeError:
            return None


t0 = time.perf_counter()
print("LLM :", BACKEND, "| test :", demander_llm("Réponds en un mot.", "Capitale de la Tunisie ?", 10),
      f"({time.perf_counter() - t0:.1f} s)")

# %% [markdown]
# ## 8. ① Comprendre la demande de l'investisseur
#
# Le LLM reçoit la phrase et renvoie un JSON. Un petit LLM (3 milliards de paramètres) se trompe souvent : il invente
# des exclusions, choisit un objectif par défaut, lit mal un montant. D'où le principe **« le LLM extrait, les règles
# décident »** : chaque champ n'est gardé que s'il s'appuie sur des mots **réellement présents dans la demande**.
#
# | Champ | Règle d'ancrage |
# |---|---|
# | montant | doit être l'un des montants écrits dans la phrase (« 50 000 DT », « 80k », « 1,5 million ») |
# | profil, objectif | doivent être justifiés par des mots de la phrase (« peu de risque », « revenus réguliers »…), sinon « équilibre » |
# | secteurs exclus | gardés seulement si le secteur est cité **après une négation** (« sans », « pas de », « évitez »…) |
# | sociétés | gardées seulement si leur nom est cité ; une société citée mais oubliée par le LLM est ajoutée |

# %%
NOMS_SOCIETES = sorted(set(noms.dropna()))
PROFILS, OBJECTIFS = tuple(CONFIG["profils"]), ("dividendes", "croissance", "equilibre")
SYSTEME_DEMANDE = f"""Tu convertis la demande d'un investisseur de la Bourse de Tunis en paramètres.
Réponds UNIQUEMENT par un objet JSON avec exactement ces clés :
- "montant" : nombre en dinars (convertis « 50 mille » en 50000, « 1,2 million » en 1200000, « 80k » en 80000) ; null si absent
- "profil" : "prudent" (peu de risque, sécurité, retraite), "equilibre" (par défaut) ou "dynamique" (accepte le risque, veut plus de rendement)
- "objectif" : "dividendes" (revenus réguliers, dividendes, rente), "croissance" ou "equilibre" (par défaut)
- "exclure_secteurs" : secteurs que l'investisseur REFUSE explicitement (« sans », « pas de », « évitez »), parmi {list(SECTEURS)} ; liste vide sinon
- "exclure_societes" : sociétés que l'investisseur refuse explicitement ; liste vide sinon
- "inclure_societes" : sociétés que l'investisseur veut explicitement ; liste vide sinon
- "horizon" : nombre d'années (1 à 5), 3 par défaut
N'invente rien qui n'est pas dans la demande."""
EXEMPLE = """Exemples :
Demande : « J'ai 30 mille dinars, je veux des revenus réguliers sans les assurances »
JSON : {"montant": 30000, "profil": "equilibre", "objectif": "dividendes", "exclure_secteurs": ["Assurances"], "exclure_societes": [], "inclure_societes": [], "horizon": 3}
Demande : « Placer 80 000 DT, je veux BNA et Delice »
JSON : {"montant": 80000, "profil": "equilibre", "objectif": "equilibre", "exclure_secteurs": [], "exclure_societes": [], "inclure_societes": ["BNA", "DELICE HOLDING"], "horizon": 3}
Demande : « 200k sur 4 ans »
JSON : {"montant": 200000, "profil": "equilibre", "objectif": "equilibre", "exclure_secteurs": [], "exclure_societes": [], "inclure_societes": [], "horizon": 4}"""

MOTS_PROFIL = {"prudent": r"prudent|peu de risque|risque faible|faible risque|s[ée]curit|retraite|perdre|sans risque|d[ée]bute",
               "dynamique": r"dynamique|risque accept|accepte\w* (le |du )?risque|agressi|rendement max|maximum de rendement"}
MOTS_OBJECTIF = {"dividendes": r"dividende|revenu|rente|r[ée]gulier", "croissance": r"croissance|plus.value|valoris"}
MOTS_SECTEUR = {"Banques": r"banque|bancaire", "Leasing": r"leasing", "Assurances": r"assurance",
                "Sociétés d'investissement": r"sicaf|sicar|soci[ée]t[ée]s? d.investissement",
                "Agroalimentaire": r"agro|alimentaire|boisson", "Distribution": r"distribution|grande surface",
                "Automobile": r"automobile|voiture", "Industrie et matériaux": r"industri|ciment|mat[ée]riau",
                "Équipements électriques": r"[ée]lectri", "Santé": r"sant[ée]|pharma|m[ée]dic",
                "Biens de consommation": r"consommation", "Technologie et télécoms": r"t[ée]l[ée]com|technolog|informatique",
                "Immobilier": r"immobili", "Transport et énergie": r"transport|[ée]nergie|a[ée]rien",
                "Holdings diversifiées": r"holdings? diversifi"}
NEGATION = r"\b(pas|sans|[ée]vit\w*|ni|hors|exclu\w*|aucun\w*|n.aime|refuse\w*|eviter)\b"
GENERIQUES = {"HOLDING", "GP", "BANK", "GROUP", "INT", "TSIE", "SICAF", "SICAR", "DE", "LA", "LE", "ADP", "TUNIS", "TUNISIE",
              "GENERAL", "NEW", "ONE", "LINE", "BODY", "CITY", "LAND", "VIE", "LEASING", "ASSURANCE", "ASSURANCES", "CIMENTS",
              "MEUBLE", "ATELIER", "PLAC"}


def _nie(texte, debut, fenetre=40):
    avant = re.split(r"[.;:!?]|\bmais\b|\bet je\b", texte[max(0, debut - fenetre):debut])[-1]
    return re.search(NEGATION, avant) is not None


def secteurs_exclus(demande):
    t, out = demande.lower(), set()
    if any(_nie(t, x.start()) for x in re.finditer(r"financ", t)):
        out |= set(FINANCE)
    for s, motif in MOTS_SECTEUR.items():
        if any(_nie(t, x.start()) for x in re.finditer(motif, t)):
            out.add(s)
    return out


def montants(demande):
    out = []
    for x in re.finditer(r"(\d+(?:[  .]\d{3})*(?:,\d+)?)\s*(k\b|mille|millions?|m\b|md\b)?", demande.lower()):
        v = float(x.group(1).replace(" ", "").replace(" ", "").replace(".", "").replace(",", "."))
        mult = {"k": 1e3, "mille": 1e3, "million": 1e6, "millions": 1e6, "m": 1e6, "md": 1e6}.get(x.group(2) or "", 1)
        if v * mult >= 1000:
            out.append(v * mult)
    return out


def _cite(nom, demande):
    t, n = f" {normaliser(demande)} ", normaliser(nom)
    if f" {n} " in t:
        return True
    return any(f" {w} " in t for w in n.split() if len(w) >= 3 and w not in GENERIQUES)


def rapprocher(nom, liste, seuil=0.72):
    n, norm = normaliser(nom), [normaliser(x) for x in liste]
    if n in norm:                                   # égalité d'abord (« SFBT » ne doit pas devenir « BT »)
        return liste[norm.index(n)]
    for x, nx in sorted(zip(liste, norm), key=lambda z: -len(z[1])):
        if len(n) >= 4 and len(nx) >= 4 and (n in nx or nx in n):
            return x
    r = difflib.get_close_matches(n, norm, n=1, cutoff=seuil)
    return liste[norm.index(r[0])] if r else None


def valider(brut, demande=None):
    """Sans `demande` : contrôle de format seulement (« LLM seul »). Avec : ancrage de chaque champ dans le texte."""
    p, notes, brut = {}, [], brut or {}
    try:
        p["montant"] = float(brut.get("montant"))
        assert 1_000 <= p["montant"] <= 50_000_000
    except Exception:
        p["montant"] = None
    p["profil"] = brut.get("profil") if brut.get("profil") in PROFILS else "equilibre"
    p["objectif"] = brut.get("objectif") if brut.get("objectif") in OBJECTIFS else "equilibre"
    sect = []
    for s in brut.get("exclure_secteurs") or []:
        if normaliser(s) in ("FINANCE", "SECTEUR FINANCIER", "FINANCIER"):
            sect += FINANCE
        elif rapprocher(s, list(SECTEURS)):
            sect.append(rapprocher(s, list(SECTEURS)))
    p["exclure_secteurs"] = sorted(set(sect))
    for cle in ("exclure_societes", "inclure_societes"):
        p[cle] = sorted({r for r in (rapprocher(s, NOMS_SOCIETES, 0.8) for s in brut.get(cle) or []) if r})
    try:
        p["horizon"] = int(min(5, max(1, int(brut.get("horizon") or 3))))
    except Exception:
        p["horizon"] = 3
    if demande is None:
        return p, notes
    t = demande.lower()
    cands = montants(demande)
    if cands and (p["montant"] is None or all(abs(p["montant"] - c) > 0.5 for c in cands)):
        if p["montant"] is not None:
            notes.append(f"montant corrigé : {p['montant']:,.0f} → {cands[0]:,.0f}".replace(",", " "))
        p["montant"] = cands[0]
    for cle, mots in (("profil", MOTS_PROFIL), ("objectif", MOTS_OBJECTIF)):
        val = next((k for k, mo in mots.items() if re.search(mo, t)), "equilibre")
        if p[cle] != val:
            notes.append(f"{cle} « {p[cle]} » non justifié → « {val} »")
            p[cle] = val
    texte_sect = secteurs_exclus(demande)
    if set(p["exclure_secteurs"]) - texte_sect:
        notes.append("exclusion inventée retirée : " + ", ".join(sorted(set(p["exclure_secteurs"]) - texte_sect)))
    if texte_sect - set(p["exclure_secteurs"]):
        notes.append("exclusion ajoutée : " + ", ".join(sorted(texte_sect - set(p["exclure_secteurs"]))))
    p["exclure_secteurs"] = sorted(texte_sect)
    for cle in ("exclure_societes", "inclure_societes"):
        faux = [s for s in p[cle] if not _cite(s, demande)]
        if faux:
            notes.append("société non citée retirée : " + ", ".join(faux))
        p[cle] = [s for s in p[cle] if s not in faux]
    t_norm = f" {normaliser(demande)} ".lower()
    for nom in NOMS_SOCIETES:                       # sociétés citées mais oubliées par le LLM
        if nom in p["exclure_societes"] or nom in p["inclure_societes"] or not _cite(nom, demande):
            continue
        n = normaliser(nom).lower()
        if f" {n} " not in t_norm and any(o != nom and f" {normaliser(o).lower()} " in t_norm
                                          and normaliser(o).lower() in n.split() for o in NOMS_SOCIETES):
            continue                                # « BNA » écrit seul désigne BNA, pas BNA ASSURANCES
        pos = t_norm.find(f" {n} ")
        if pos < 0:
            pos = min((t_norm.find(f" {w} ") for w in n.split() if f" {w} " in t_norm), default=-1)
        p["exclure_societes" if pos >= 0 and _nie(t_norm, pos) else "inclure_societes"].append(nom)
        notes.append(f"société ajoutée : {nom}")
    for cle in ("exclure_societes", "inclure_societes"):
        p[cle] = sorted(set(p[cle]))
    mh = re.search(r"(\d)\s*ans?\b", t)
    if mh and 1 <= int(mh.group(1)) <= 5:
        p["horizon"] = int(mh.group(1))
    return p, notes


def comprendre(demande):
    t0 = time.perf_counter()
    brut = lire_json(demander_llm(SYSTEME_DEMANDE, f"{EXEMPLE}\n\nDemande : « {demande} »\nJSON :", 200))
    seul, _ = valider(brut)
    params, notes = valider(brut, demande)
    return params, {"json_lisible": brut is not None, "llm_seul": seul, "notes": notes,
                    "duree_s": time.perf_counter() - t0}


# %% [markdown]
# ### Test : 20 demandes de conception + 10 demandes de validation
#
# Les **20 demandes de conception** ont servi à écrire les règles : leur score est donc optimiste. Les **10 demandes
# de validation** n'ont jamais été vues pendant la conception : c'est leur score qui mesure honnêtement la méthode.
# Pour chacune, on compare **le LLM seul** (sa réponse, simplement mise au bon format) et **le LLM + les règles**.

# %%
CONCEPTION = [
    ("Je veux placer 50 000 DT avec peu de risque, pas de banques.", {"montant": 50000, "profil": "prudent", "exclure_secteurs": ["Banques"]}),
    ("J'ai 100 mille dinars, je cherche des revenus réguliers.", {"montant": 100000, "objectif": "dividendes"}),
    ("Portefeuille dynamique de 200000 DT", {"montant": 200000, "profil": "dynamique"}),
    ("Investir 1,5 million en évitant tout le secteur financier", {"montant": 1500000, "exclure_secteurs": FINANCE}),
    ("Je prépare ma retraite avec 80k, je veux de la sécurité et des dividendes", {"montant": 80000, "profil": "prudent", "objectif": "dividendes"}),
    ("60 000 DT, je veux absolument SFBT, BIAT et Poulina", {"montant": 60000, "inclure_societes": ["BIAT", "POULINA GP HOLDING", "SFBT"]}),
    ("Je n'aime pas Tunisair, j'ai 25 mille", {"montant": 25000, "exclure_societes": ["TUNISAIR"]}),
    ("Placer 300 000 dinars sur 5 ans, risque accepté", {"montant": 300000, "profil": "dynamique", "horizon": 5}),
    ("40 mille dinars sans assurances ni leasing", {"montant": 40000, "exclure_secteurs": ["Assurances", "Leasing"]}),
    ("Je veux de la croissance avec 150000 DT", {"montant": 150000, "objectif": "croissance"}),
    ("Un portefeuille équilibré de 70 000 DT sur 2 ans", {"montant": 70000, "profil": "equilibre", "horizon": 2}),
    ("J'ai 20 mille, prudent, pas d'immobilier", {"montant": 20000, "profil": "prudent", "exclure_secteurs": ["Immobilier"]}),
    ("500k DT, maximum de dividendes, sans la STB", {"montant": 500000, "objectif": "dividendes", "exclure_societes": ["STB"]}),
    ("Investir 90 000 dinars dans l'industrie et la santé, pas dans les banques", {"montant": 90000, "exclure_secteurs": ["Banques"]}),
    ("Je veux Amen Bank, BNA et CIL avec 45000 DT", {"montant": 45000, "inclure_societes": ["AMEN BANK", "BNA", "CIL"]}),
    ("Je débute, 10 000 DT, je ne veux pas perdre d'argent", {"montant": 10000, "profil": "prudent"}),
    ("Placement de 2 millions de dinars, horizon 1 an", {"montant": 2000000, "horizon": 1}),
    ("Avec 35 mille dinars, évitez les télécoms et Monoprix", {"montant": 35000, "exclure_secteurs": ["Technologie et télécoms"], "exclure_societes": ["MONOPRIX"]}),
    ("Je cherche une rente : 120 000 DT, risque faible", {"montant": 120000, "profil": "prudent", "objectif": "dividendes"}),
    ("Investir 75000 DT sans l'agroalimentaire", {"montant": 75000, "exclure_secteurs": ["Agroalimentaire"]}),
]
VALIDATION = [
    ("Mon budget est de 65 000 dinars et je veux toucher des dividendes chaque année", {"montant": 65000, "objectif": "dividendes"}),
    ("Je mets 15k, je suis prêt à prendre des risques pour gagner plus", {"montant": 15000, "profil": "dynamique"}),
    ("Pas de leasing pour moi. Capital : 250 000 DT", {"montant": 250000, "exclure_secteurs": ["Leasing"]}),
    ("Je voudrais SOTUVER, Delice et Unimed pour 33 000 DT", {"montant": 33000, "inclure_societes": ["DELICE HOLDING", "SOTUVER", "UNIMED"]}),
    ("120 mille DT sur 4 ans, sans banques ni assurances", {"montant": 120000, "horizon": 4, "exclure_secteurs": ["Assurances", "Banques"]}),
    ("Je suis à la retraite, j'ai 400 000 DT et je veux un revenu stable", {"montant": 400000, "profil": "prudent", "objectif": "dividendes"}),
    ("Évitez Carthage Cement et Tunisair, 55 000 DT", {"montant": 55000, "exclure_societes": ["CARTHAGE CEMENT", "TUNISAIR"]}),
    ("Investissement de 1 million, croissance à long terme", {"montant": 1000000, "objectif": "croissance"}),
    ("J'ai 18 000 dinars, rien dans l'immobilier ni le transport", {"montant": 18000, "exclure_secteurs": ["Immobilier", "Transport et énergie"]}),
    ("Placement prudent de 90k avec BIAT obligatoire", {"montant": 90000, "profil": "prudent", "inclure_societes": ["BIAT"]}),
]
DEFAUT = {"montant": None, "profil": "equilibre", "objectif": "equilibre", "exclure_secteurs": [], "exclure_societes": [],
          "inclure_societes": [], "horizon": 3}


def juste(a, o):
    if isinstance(a, list):
        return sorted(a) == sorted(o)
    if isinstance(a, (int, float)) and isinstance(o, (int, float)):
        return abs(float(a) - float(o)) < 0.5
    return a == o


lignes_test = []
for jeu, liste in (("conception", CONCEPTION), ("validation", VALIDATION)):
    for demande, attendu in liste:
        params, info = comprendre(demande)
        att = {**DEFAUT, **attendu}
        l = {"jeu": jeu, "demande": demande, "json_lisible": info["json_lisible"], "duree_s": round(info["duree_s"], 1)}
        for champ in DEFAUT:
            l[f"seul_{champ}"] = juste(att[champ], info["llm_seul"][champ])
            l[f"regles_{champ}"] = juste(att[champ], params[champ])
        l["llm_seul_juste"] = all(l[f"seul_{c}"] for c in DEFAUT)
        l["llm_regles_juste"] = all(l[f"regles_{c}"] for c in DEFAUT)
        l["compris"] = json.dumps({k: v for k, v in params.items() if v not in ([], None)}, ensure_ascii=False)
        l["corrections_des_regles"] = "; ".join(info["notes"])
        lignes_test.append(l)
traces = pd.DataFrame(lignes_test)
traces.to_csv(CONFIG["sortie"] / "test_comprehension.csv", index=False)
print("LLM :", BACKEND)
display(traces[["jeu", "demande", "llm_seul_juste", "llm_regles_juste", "compris", "corrections_des_regles", "duree_s"]])

resume = pd.DataFrame({
    (jeu, quoi): {**{c: traces.loc[traces["jeu"] == jeu, f"{pre}_{c}"].mean() for c in DEFAUT},
                  "demande entièrement juste": traces.loc[traces["jeu"] == jeu, f"llm_{pre}_juste"].mean()}
    for jeu in ("conception", "validation") for quoi, pre in (("LLM seul", "seul"), ("LLM + règles", "regles"))
})
print("\nJustesse par champ (conception = a servi à écrire les règles ; validation = jamais vue) :")
display(resume.map("{:.0%}".format))

# %% [markdown]
# ## 9. ② + ③ Calculer, puis expliquer — avec vérification de chaque chiffre
#
# Pour trois demandes, on calcule le portefeuille (Black-Litterman), puis le LLM l'explique. Il reçoit :
# - un **tableau de faits** produit par le calcul (poids, dividendes, rendements, confiance) ;
# - les **extraits des bulletins** retrouvés par le RAG pour les principales actions (leur dernier dividende voté).
#
# Ensuite, **chaque nombre écrit par le LLM est comparé aux nombres du tableau et des extraits** : un nombre absent est
# compté comme « non vérifié ». C'est la mesure de fidélité.
#
# **Limite connue** : ce contrôle vérifie qu'un nombre **existe** dans les faits, pas qu'il est **bien utilisé**. Lors d'un
# premier essai, le LLM a écrit « SFBT a voté 0,923 DT, en hausse de 56,7 % » : 0,923 est le dividende *prévu* et 56,7 %
# la *probabilité* de la tendance. D'où un tableau de faits où chaque chiffre porte une étiquette sans ambiguïté, et
# l'interdiction de calculer des pourcentages. Il faut tout de même relire les explications ci-dessous.

# %%
SYSTEME_EXPLICATION = (f"Tu es l'assistant d'InvestIQ. Tu expliques un portefeuille d'actions de la Bourse de Tunis à un "
                       f"investisseur débutant, en français simple, en 6 à 8 phrases. Règles : (1) recopie les chiffres du "
                       f"tableau de faits tels quels, ne calcule AUCUN pourcentage ni aucune évolution ; (2) « voté » = "
                       f"dividende déjà décidé par l'assemblée pour {N}, « prévu » = prévision du modèle pour {N + 1} : ne "
                       f"les confonds pas ; (3) quand tu cites un dividende voté, recopie aussi sa référence entre "
                       f"crochets, par exemple [1] ; (4) termine par une phrase rappelant que ce n'est pas un conseil en "
                       f"investissement.")


def pct(x):
    return f"{x * 100:.1f} %".replace(".", ",")


def faits_portefeuille(params, pf, tot, refs=None):
    """Tableau de faits : chaque chiffre porte une étiquette sans ambiguïté ; refs = {société: numéro d'extrait}."""
    refs = refs or {}
    dec = lambda v: str(round(float(v), 3)).replace(".", ",")
    mil = lambda v: f"{v:,.0f}".replace(",", " ")          # 100 000 (séparateur des milliers seulement)
    lignes = [f"Montant à placer : {mil(tot['montant'])} DT ; montant investi : {mil(tot['investi'])} DT ; "
              f"profil : {params['profil']} ; objectif : {params['objectif']}",
              f"Nombre d'actions : {tot['nb_actions']} ; rendement attendu du portefeuille : {pct(tot['rendement_attendu'])} "
              f"(dont dividendes : {pct(tot['rendement_dividende'])}) ; risque (volatilité annuelle) : {pct(tot['risque'])} ; "
              f"dividendes prévus pour l'exercice {N + 1} : {mil(tot['dividendes_attendus'])} DT",
              "Exclusions demandées : " + (", ".join(params["exclure_secteurs"] + params["exclure_societes"]) or "aucune")]
    for _, r in pf.head(8).iterrows():
        ref = f" [{refs[r['nom']]}]" if r["nom"] in refs else ""
        lignes.append(f"- {r['nom']} ({r['secteur']}) : part du portefeuille {pct(r['poids'])} ; dividende voté pour {N} : "
                      f"{dec(r['dpa_prec'])} DT{ref} ; dividende prévu pour {N + 1} : {dec(r['dpa_predit'])} DT ; "
                      f"tendance prévue : {r['tendance']} (probabilité {pct(r['proba_max'])}) ; rendement de dividende "
                      f"prévu : {pct(r['rendement_dividende'])}")
    return "\n".join(lignes)


def nombres(texte):
    vus = set()
    for x in re.finditer(r"\d[\d\s ]*(?:[.,]\d+)?", texte):
        try:
            vus.add(round(float(x.group(0).strip().replace(" ", "").replace(" ", "").replace(",", ".")), 3))
        except ValueError:
            pass
    return vus


def verifier(reponse, faits, extraits):
    """Part des nombres de la réponse présents dans les faits ou les extraits (années et petits entiers exclus)."""
    permis, tous = nombres(faits) | nombres(extraits), nombres(reponse)
    a_verifier = [x for x in tous if x > 9 and not (2000 <= x <= 2035 and float(x).is_integer())]
    a_verifier += [x for x in tous if 0 < x <= 9 and not float(x).is_integer()]
    non = sorted(x for x in a_verifier if not any(abs(x - p) <= max(0.051, 0.005 * p) for p in permis))
    return (1 - len(non) / len(a_verifier)) if a_verifier else 1.0, non


def expliquer(params, pf, tot):
    extraits, refs = [], {}
    for _, r in pf.head(3).iterrows():
        for _, x in rechercher(f"dividende par action décidé par l'assemblée générale au titre de l'exercice {N}",
                               societe=r["nom"], depuis=f"{N + 1}-01-01", k=1).iterrows():
            refs[r["nom"]] = len(extraits) + 1
            extraits.append(f"[{len(extraits) + 1}] ({x['societe']}, bulletin du {x['date']:%d/%m/%Y}, page {x['page']})\n"
                            f"{x['texte'][:700]}")
    faits = faits_portefeuille(params, pf, tot, refs)
    ext = "\n\n".join(extraits)
    t0 = time.perf_counter()
    reponse = demander_llm(SYSTEME_EXPLICATION, f"Tableau de faits :\n{faits}\n\nExtraits des bulletins :\n{ext}\n\n"
                                                "Explique ce portefeuille.", 420)
    fid, non = verifier(reponse, faits, ext)
    return {"reponse": reponse, "duree_s": time.perf_counter() - t0, "fidelite": fid, "non_verifies": non,
            "cite_source": bool(re.search(r"\[\d\]", reponse)), "nb_extraits": len(extraits)}


cas = ["Je veux placer 50 000 DT avec peu de risque, pas de banques.",
       "J'ai 100 mille dinars, je cherche des revenus réguliers.",
       "60 000 DT, je veux absolument SFBT, BIAT et Poulina"]
explications = []
for demande in cas:
    params, _ = comprendre(demande)
    pf, tot = construire(params)
    e = expliquer(params, pf, tot)
    explications.append({"demande": demande, "parametres": params, **e})
    display(Markdown(f"---\n**Demande :** {demande}\n\n**Paramètres compris :** `{json.dumps(params, ensure_ascii=False)}`"))
    display(pf[["nom", "secteur", "poids", "actions", "investi", "dpa_predit", "rendement_dividende"]].head(8))
    display(Markdown(f"**Explication du LLM** ({e['duree_s']:.1f} s) :\n\n{e['reponse']}\n\n"
                     f"*Fidélité des chiffres : {e['fidelite']:.0%}" +
                     (f" — non vérifiés : {e['non_verifies']}" if e["non_verifies"] else "") +
                     f" · extraits fournis : {e['nb_extraits']} · source citée : {'oui' if e['cite_source'] else 'non'}*"))
json.dump(explications, open(CONFIG["sortie"] / "test_explications.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=str)

# %% [markdown]
# ## 10. ④ Veille des risques par le RAG
#
# Pour chaque action du portefeuille, le RAG cherche dans les bulletins **des 18 derniers mois** les événements qui
# comptent pour un actionnaire. Même principe que pour la demande : **le LLM extrait, les règles décident**.
#
# 1. Le LLM nomme l'**événement** (augmentation de capital, pertes, réserves des commissaires aux comptes, litige…)
#    et **recopie la phrase** de l'extrait qui le prouve.
# 2. Règle 1 : la phrase doit **exister mot pour mot** dans les extraits (8 mots consécutifs).
# 3. Règle 2 : la phrase doit **contenir les mots de l'événement** annoncé (« augmentation du capital »…).
# 4. Règle 3 : le **niveau** (« rien de notable », « à surveiller », « important ») est déduit de l'événement par
#    un tableau fixe, pas par le LLM. Si une preuve manque, l'alerte est marquée « non vérifié ».

# %%
EVENEMENTS = {"aucun": "rien de notable", "augmentation de capital": "à surveiller", "baisse du résultat": "à surveiller",
              "retard de publication": "à surveiller", "pertes": "important",
              "réserves des commissaires aux comptes": "important", "litige": "important",
              "report de l'assemblée": "important", "suspension de cotation": "important"}
PREUVE = {"augmentation de capital": r"augmentation (du|de|de son) capital|augmenter (le|son) capital",
          "baisse du résultat": r"baisse|diminution|recul|repli",
          "retard de publication": r"retard|d[ée]lai|n.a pas (publi|d[ée]pos)|non publi",
          "pertes": r"perte|d[ée]ficit|r[ée]sultat n[ée]gatif",
          "réserves des commissaires aux comptes": r"r[ée]serve|absence d.une situation|ne (sommes|pouvons) pas en mesure|refus de certifi",
          "litige": r"litige|contentieux|proc[èe]s|tribunal|redressement", "report de l'assemblée": r"report|ajourn",
          "suspension de cotation": r"suspen"}
SYSTEME_VEILLE = ("Tu lis des extraits du bulletin du CMF sur une société cotée à la Bourse de Tunis. Réponds UNIQUEMENT "
                  "par un JSON : {\"evenement\": un de " + json.dumps(list(EVENEMENTS), ensure_ascii=False) + ", "
                  "\"citation\": \"la phrase exacte de l'extrait qui prouve l'événement, recopiée mot pour mot\", "
                  "\"source\": numéro de l'extrait, \"resume\": \"une phrase simple\"}. Si les extraits ne parlent "
                  "que de communiqués ordinaires (comptes approuvés, dividende, assemblée tenue normalement, chiffres "
                  "en hausse), réponds \"aucun\" avec une citation vide. N'invente rien.")
QUESTION_VEILLE = ("augmentation de capital, report de l'assemblée générale, réserves des commissaires aux comptes, "
                   "pertes, litige, retard de publication des états financiers, baisse du résultat")
DEPUIS = (passages["date"].max() - pd.DateOffset(months=18)).normalize()


def normaliser_evenement(ev):
    """« Aucun événement », « Augmentation du capital »… → la clé connue la plus proche (None si rien ne correspond)."""
    if not isinstance(ev, str) or not ev.strip():
        return None
    n = normaliser(ev)
    if n.startswith("AUCUN") or n in ("RIEN", "RIEN DE NOTABLE", "NEANT"):
        return "aucun"
    for k in EVENEMENTS:
        if normaliser(k) == n or normaliser(k) in n or n in normaliser(k):
            return k
    r = difflib.get_close_matches(n, [normaliser(k) for k in EVENEMENTS], n=1, cutoff=0.7)
    return list(EVENEMENTS)[[normaliser(k) for k in EVENEMENTS].index(r[0])] if r else None


def citation_verifiee(citation, textes):
    c = normaliser(citation).split()
    if len(c) < 4:
        return False
    corpus, n = [f" {normaliser(t)} " for t in textes], min(8, len(c))
    return any(f" {' '.join(c[i:i + n])} " in t for i in range(len(c) - n + 1) for t in corpus)


def veiller(nom):
    trouves = rechercher(QUESTION_VEILLE, societe=nom, depuis=DEPUIS, k=4)
    if trouves.empty:
        return {"societe": nom, "evenement": None, "niveau": "aucun extrait récent", "llm_niveau_brut": None,
                "citation_existe": None, "preuve_coherente": None, "resume": "", "source": "", "duree_s": 0.0}
    ext = "\n\n".join(f"[{i}] (bulletin du {r['date']:%d/%m/%Y}, page {r['page']})\n{r['texte'][:600]}"
                      for i, (_, r) in enumerate(trouves.iterrows(), start=1))
    t0 = time.perf_counter()
    rep = lire_json(demander_llm(SYSTEME_VEILLE, f"Société : {nom}\n\nExtraits :\n{ext}", 200)) or {}
    ev = normaliser_evenement(rep.get("evenement"))
    cit = rep.get("citation", "") or ""
    existe = citation_verifiee(cit, [r["texte"][:600] for _, r in trouves.iterrows()]) if ev not in (None, "aucun") else None
    coherente = (re.search(PREUVE[ev], cit, re.I) is not None) if ev in PREUVE else None
    if ev is None:
        niveau = "réponse rejetée"
    elif ev == "aucun":
        niveau = EVENEMENTS[ev]
    else:
        niveau = EVENEMENTS[ev] if (existe and coherente) else "non vérifié"
    s = rep.get("source")
    src = (f"{trouves.iloc[s - 1]['date']:%d/%m/%Y} p.{trouves.iloc[s - 1]['page']}"
           if isinstance(s, int) and 1 <= s <= len(trouves) else "")
    return {"societe": nom, "evenement": ev, "niveau": niveau, "llm_niveau_brut": EVENEMENTS.get(ev),
            "citation_existe": existe, "preuve_coherente": coherente, "resume": rep.get("resume", ""),
            "citation": cit[:200], "source": src, "duree_s": round(time.perf_counter() - t0, 1)}


pf_veille, _ = construire({"montant": 100_000, "profil": "equilibre", "objectif": "equilibre", "exclure_secteurs": [],
                           "exclure_societes": [], "inclure_societes": [], "horizon": 3})
print(f"Veille sur les {len(pf_veille)} actions du portefeuille équilibré · bulletins depuis le {DEPUIS:%d/%m/%Y}")
alertes = pd.DataFrame([veiller(nom) for nom in pf_veille["nom"]])
alertes.to_csv(CONFIG["sortie"] / "test_veille.csv", index=False)
display(alertes[["societe", "evenement", "llm_niveau_brut", "citation_existe", "preuve_coherente", "niveau", "resume",
                 "source"]])
print("« llm_niveau_brut » = ce que le LLM aurait affiché seul ; « niveau » = ce qu'affiche InvestIQ après les règles.")

# %% [markdown]
# ## 11. Bilan des tests
#
# | Mesure | Ce qu'elle vérifie |
# |---|---|
# | Demandes entièrement comprises | les 7 champs justes, LLM seul puis LLM + règles, sur les demandes jamais vues |
# | JSON lisible | le LLM respecte le format |
# | Fidélité des chiffres | part des nombres de l'explication présents dans le calcul ou les extraits |
# | Explications avec source | au moins un extrait cité entre crochets |
# | Alertes prouvées | alerte « à surveiller » ou « important » dont la citation existe et prouve l'événement |
# | Temps de réponse | objectif de la présentation : moins de 5 s par réponse |

# %%
val = traces[traces["jeu"] == "validation"]
expl = pd.DataFrame(explications)
signalees = alertes[alertes["evenement"].notna() & (alertes["evenement"] != "aucun")]
duree = pd.concat([traces["duree_s"], expl["duree_s"], alertes.loc[alertes["duree_s"] > 0, "duree_s"]])
bilan = pd.DataFrame({"valeur": {
    "LLM": BACKEND,
    "Demandes comprises — LLM seul (validation)": f"{val['llm_seul_juste'].mean():.0%} ({int(val['llm_seul_juste'].sum())}/{len(val)})",
    "Demandes comprises — LLM + règles (validation)": f"{val['llm_regles_juste'].mean():.0%} ({int(val['llm_regles_juste'].sum())}/{len(val)})",
    "Demandes comprises — LLM + règles (conception)": f"{traces.loc[traces['jeu'] == 'conception', 'llm_regles_juste'].mean():.0%}",
    "JSON lisible": f"{traces['json_lisible'].mean():.0%}",
    "Fidélité des chiffres (explications)": f"{expl['fidelite'].mean():.0%}",
    "Explications avec source citée": f"{expl['cite_source'].mean():.0%}",
    "Alertes signalées par le LLM": f"{len(signalees)} sur {len(alertes)}",
    "… dont prouvées (citation exacte et cohérente)": (f"{(signalees['niveau'] != 'non vérifié').mean():.0%}"
                                                       if len(signalees) else "—"),
    "Temps de réponse médian": f"{duree.median():.1f} s",
}})
display(bilan)
bilan.to_csv(CONFIG["sortie"] / "bilan_tests.csv")
print("Fichiers :", sorted(p.name for p in CONFIG["sortie"].iterdir()))
