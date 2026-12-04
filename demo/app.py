"""
Démonstration en direct — Dividendes et portefeuille, Bourse de Tunis
Lancement :  python -m streamlit run demo/app.py
"""
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import moteur as m

st.set_page_config(page_title="Dividendes & portefeuille — BVMT", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- #
# Chargement (une seule fois)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Chargement de l'index RAG et du modèle d'embeddings…")
def rag():
    return m.MoteurRAG()


@st.cache_resource(show_spinner="Chargement du modèle de prédiction…")
def predicteur():
    return m.MoteurPrediction()


@st.cache_resource(show_spinner="Chargement des cours de bourse 2025…")
def marche():
    return m.Marche()


@st.cache_data(show_spinner="Prévision du prochain dividende de chaque société…")
def previsions_futur() -> pd.DataFrame:
    """Prévision du dividende de l'exercice à venir pour toutes les sociétés (hypothèse : comptes comme l'an dernier)."""
    P = predicteur()
    f = P.base_futur()
    return pd.concat([f, P.predire(f)], axis=1)


if "remplacements" not in st.session_state:
    st.session_state.remplacements = {}       # isin -> dividende recalculé à l'onglet 2

# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #
st.sidebar.title("📈 BVMT — démo en direct")
st.sidebar.caption("Module 6 : dividendes (LLM + RAG, prédiction) · Module 7 : diversification")
qwens = m.modeles_qwen_ollama()
if qwens:
    noms_llm = [n for n, _ in qwens]
    LLM = st.sidebar.selectbox("LLM (Ollama, local)", noms_llm, index=0,
                               format_func=lambda n: f"{n}  ({dict(qwens)[n]:.1f} Go)")

    @st.cache_resource(show_spinner=False)
    def _prechauffe(nom):
        m.prechauffer(nom)
        return True

    with st.sidebar:
        with st.spinner(f"Chargement de {LLM} sur le GPU…"):
            try:
                _prechauffe(LLM)
                st.success(f"{LLM} prêt", icon="✅")
            except Exception as exc:
                st.warning(f"Préchauffage impossible : {exc}")
else:
    LLM = None
    st.sidebar.error("Ollama ne répond pas : lancez l'application Ollama pour activer l'assistant.")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Chaîne démontrée**\n\n"
    "1. 🔎 **Assistant RAG** — lit les bulletins du CMF et répond avec ses sources\n"
    "2. 🔮 **Prévision** — le modèle retenu au 06d prévoit le **prochain** dividende de chaque action\n"
    "3. 💼 **Portefeuille** — Black-Litterman répartit votre argent selon ces prévisions\n\n"
    "Tout est recalculé à chaque action.")

tab_rag, tab_pred, tab_pf = st.tabs(["🔎 1. Assistant RAG", "🔮 2. Prévision du prochain dividende",
                                     "💼 3. Portefeuille diversifié"])

# =========================================================================== #
# 1. ASSISTANT RAG
# =========================================================================== #
with tab_rag:
    st.header("Assistant RAG : interroger les bulletins officiels du CMF")
    R = rag()
    st.caption(f"{len(R.passages):,} passages · {R.passages['societe'].nunique()} sociétés · assemblées "
               f"{R.passages['annee_ag'].min()}–{R.passages['annee_ag'].max()} · embeddings "
               f"`{m.MODELE_EMBEDDINGS}` · LLM `{LLM}`".replace(",", " "))

    exemples = ["Quel dividende par action l'assemblée générale a-t-elle décidé de distribuer ?",
                "Quel dividende la SFBT a-t-elle distribué au titre de l'exercice 2024, et quand a-t-il été mis en paiement ?",
                "Quelle est la date de mise en paiement du dividende ?",
                "La société a-t-elle décidé de ne pas distribuer de dividende ?"]
    c1, c2, c3, c4 = st.columns([4, 2, 1.2, 1])
    question = c1.text_area("Votre question", exemples[1], height=90)
    societes = ["(toutes)"] + sorted(R.passages["societe"].dropna().unique())
    societe = c2.selectbox("Société", societes, index=societes.index("SFBT") if "SFBT" in societes else 0)
    annees = ["(toutes)"] + sorted(R.passages["annee_ag"].dropna().unique().astype(int).tolist(), reverse=True)
    annee = c3.selectbox("Année de l'AG", annees, index=annees.index(2025) if 2025 in annees else 0)
    k = c4.slider("Extraits", 3, 8, 5)
    st.caption("Astuce : le dividende de l'exercice N est voté par l'assemblée générale de l'année N+1.")

    if st.button("🔎 Rechercher et répondre", type="primary"):
        t0 = time.perf_counter()
        trouves = R.rechercher(question, k=k, societe=None if societe == "(toutes)" else societe,
                               annee_ag=None if annee == "(toutes)" else int(annee))
        t_rech = time.perf_counter() - t0
        if trouves.empty:
            st.warning("Aucun passage pour ces filtres.")
        else:
            col_rep, col_src = st.columns([1.1, 1])
            with col_src:
                st.subheader(f"📚 Extraits retrouvés ({t_rech*1000:.0f} ms)")
                for n, (_, r) in enumerate(trouves.iterrows(), start=1):
                    with st.expander(f"[{n}] {r['societe']} — bulletin du {r['date']:%d/%m/%Y}, "
                                     f"p. {r['page']} · similarité {r['score']:.2f}", expanded=(n == 1)):
                        st.write(r["texte"])
            with col_rep:
                st.subheader("🤖 Réponse")
                if LLM is None:
                    st.error("LLM indisponible (Ollama).")
                else:
                    t1 = time.perf_counter()
                    try:
                        st.write_stream(m.repondre_flux(LLM, R.construire_prompt(question, trouves)))
                        st.caption(f"Générée par `{LLM}` en {time.perf_counter() - t1:.1f} s, "
                                   "uniquement à partir des extraits ci-contre.")
                    except Exception as exc:
                        st.error(f"Erreur du LLM : {exc}")

# =========================================================================== #
# 2. PRÉVISION DU PROCHAIN DIVIDENDE
# =========================================================================== #
with tab_pred:
    P = predicteur()
    MK = marche()
    FUT = previsions_futur()
    N = P.dernier_exercice
    date_cours = MK.prix.index.max()
    st.header("Faut-il investir ? La prévision du prochain dividende")
    st.info(f"📅 **Dernier dividende connu** : exercice {N}, voté par les assemblées du printemps {N + 1}.  \n"
            f"🔮 **Prévision** : dividende de l'exercice **{N + 1}**, qui sera voté au printemps **{N + 2}** "
            f"— c'est lui que touchera un investisseur qui achète l'action maintenant.")
    mode = st.radio("Vue", [f"🔮 Prévision {N + 1} (futur)", "🧪 Contrôle : le modèle s'est-il trompé dans le passé ?"],
                    horizontal=True, label_visibility="collapsed")

    if mode.startswith("🔮"):
        rf_ref = 0.075
        # ---------- A. Classement de toutes les sociétés
        st.subheader(f"Classement : rendement de dividende prévu pour l'exercice {N + 1}")
        tab = FUT.copy()
        tab["cours"] = [MK.prix[i].dropna().iloc[-1] if i in MK.prix and MK.prix[i].notna().any() else np.nan
                        for i in tab["isin"]]
        tab["rendement_prevu"] = tab["dpa_predit"] / tab["cours"]

        def verdict(r):
            if pd.isna(r["rendement_prevu"]):
                return "— pas de cours"
            if r["classe_predite"] == "aucun":
                return "🔴 pas de dividende prévu"
            if r["rendement_prevu"] >= rf_ref and r["classe_predite"] in ("hausse", "stable"):
                return "🟢 intéressant"
            if r["rendement_prevu"] >= rf_ref:
                return "🟡 rendement élevé mais baisse prévue"
            return "⚪ rapporte moins que le TMM"

        tab["verdict"] = tab.apply(verdict, axis=1)
        tab = tab.sort_values("rendement_prevu", ascending=False)
        st.caption(f"Rendement prévu = dividende prévu {N + 1} ÷ dernier cours disponible "
                   f"({date_cours:%d/%m/%Y}). Comparé au TMM ({rf_ref:.1%}) : ce que rapporte un placement sans risque.")
        st.dataframe(
            tab[["societe", "dpa_prec", "dpa_predit", "classe_predite", "proba_max", "cours", "rendement_prevu",
                 "verdict"]].rename(columns={
                "societe": "société", "dpa_prec": f"dividende {N} (voté)", "dpa_predit": f"dividende {N + 1} (prévu)",
                "classe_predite": "tendance", "proba_max": "confiance", "cours": "cours (DT)",
                "rendement_prevu": "rendement prévu"}).style.format({
                f"dividende {N} (voté)": "{:.3f}", f"dividende {N + 1} (prévu)": "{:.3f}", "confiance": "{:.0%}",
                "cours (DT)": "{:.2f}", "rendement prévu": "{:.1%}"}, na_rep="—"),
            use_container_width=True, hide_index=True, height=320)

        # ---------- B. Détail d'une société, avec scénarios
        st.markdown("---")
        liste = tab["isin"].tolist()
        noms_fut = tab.set_index("isin")["societe"]
        c1, c2 = st.columns([2, 1])
        choix = c1.selectbox("Analyser une société", liste, format_func=lambda i: noms_fut[i])
        ligne = FUT[FUT["isin"] == choix].iloc[[0]].copy()
        nom = ligne["societe"].iloc[0]

        g, d = st.columns([1, 1.25])
        with g:
            st.subheader(f"Hypothèses pour l'exercice {N + 1}")
            st.caption(f"Les comptes {N + 1} ne sont pas encore publiés : on part de l'hypothèse « comme en {N} ». "
                       "Modifiez-les pour tester un scénario (ex. `croissance_benefice` = -0.5 : bénéfice en chute de "
                       "50 %). Les variables de dividende, elles, sont les vraies valeurs. Case vide = inconnue.")
            if not bool(ligne["avec_comptes"].iloc[0]):
                st.warning(f"États financiers {N} non disponibles : la prévision repose sur l'historique du dividende.")
            sens = P.notice["signification_des_variables"]
            colonnes = st.columns(2)
            for n, v in enumerate(P.variables):
                depart = ligne[v].iloc[0]
                val = colonnes[n % 2].number_input(
                    v, value=None if pd.isna(depart) else float(depart), step=0.05, format="%.3f",
                    help=sens.get(v, ""), key=f"fut_{choix}_{v}", placeholder="inconnu")
                ligne[v] = np.nan if val is None else val
            if st.button("↺ Revenir à l'hypothèse « comme l'an dernier »"):
                for v in P.variables:
                    st.session_state.pop(f"fut_{choix}_{v}", None)
                st.rerun()

        res = P.predire(ligne).iloc[0]
        with d:
            st.subheader(f"{nom} — dividende de l'exercice {N + 1}")
            cours = MK.prix[choix].dropna().iloc[-1] if choix in MK.prix and MK.prix[choix].notna().any() else np.nan
            dernier = float(ligne["dpa_prec"].iloc[0])
            k1, k2 = st.columns(2)
            k1.metric(f"Dernier dividende voté ({N})", f"{dernier:.3f} DT")
            k2.metric(f"Dividende prévu ({N + 1})", f"{res['dpa_predit']:.3f} DT",
                      f"{res['dpa_predit'] - dernier:+.3f} DT ({(res['dpa_predit'] / dernier - 1) if dernier else 0:+.1%})")
            k3, k4 = st.columns(2)
            k3.metric("Tendance prévue", res["classe_predite"], f"confiance {res['proba_max']:.0%}", delta_color="off")
            rend = res["dpa_predit"] / cours if pd.notna(cours) and cours else np.nan
            k4.metric("Rendement de dividende prévu", f"{rend:.1%}" if pd.notna(rend) else "—",
                      f"{rend - rf_ref:+.1%} vs TMM" if pd.notna(rend) else None)
            if pd.notna(rend):
                v = verdict({"rendement_prevu": rend, "classe_predite": res["classe_predite"]})
                st.markdown(f"**Avis du modèle :** {v} — en achetant à {cours:.2f} DT, le dividende prévu rapporterait "
                            f"**{rend:.1%}** par an (contre {rf_ref:.1%} sans risque).")

            proba = pd.DataFrame({"classe": P.classes, "probabilité": [res[c] for c in P.classes]})
            st.altair_chart(alt.Chart(proba).mark_bar().encode(
                x=alt.X("probabilité:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("classe:N", sort=P.classes, title=None, axis=alt.Axis(labelOverlap=False)),
                color=alt.Color("classe:N", legend=None, scale=alt.Scale(
                    domain=["aucun", "baisse", "stable", "hausse"],
                    range=["#d03b3b", "#eb6834", "#9a9a9a", "#2e9e5b"])),
                tooltip=["classe", alt.Tooltip("probabilité:Q", format=".1%")]).properties(
                height=170, title=f"Probabilité de chaque tendance pour {N + 1}") + alt.Chart(proba).mark_text(
                align="left", dx=4).encode(x="probabilité:Q", y=alt.Y("classe:N", sort=P.classes),
                                           text=alt.Text("probabilité:Q", format=".0%")),
                use_container_width=True)

            hist = P.dividendes[(P.dividendes["isin"] == choix)][["exercice", "dpa"]].dropna()
            hist = hist.drop_duplicates("exercice", keep="last").assign(type="voté")
            pt = pd.DataFrame({"exercice": [N, N + 1], "dpa": [dernier, res["dpa_predit"]], "type": "prévu"})
            ch = alt.Chart(hist).mark_line(point=True, color="#2a78d6").encode(
                x=alt.X("exercice:O"), y=alt.Y("dpa:Q", title="dividende par action (DT)"),
                tooltip=["exercice", "dpa"])
            ch += alt.Chart(pt).mark_line(strokeDash=[5, 4], color="#eb6834").encode(x="exercice:O", y="dpa:Q")
            ch += alt.Chart(pt.tail(1)).mark_point(shape="diamond", size=240, color="#eb6834", filled=True).encode(
                x="exercice:O", y="dpa:Q", tooltip=[alt.Tooltip("dpa:Q", title="prévu", format=".3f")])
            st.altair_chart(ch.properties(height=220, title=f"Dividendes votés (lus par le RAG) et prévision {N + 1} ◆"),
                            use_container_width=True)
            st.caption("Dividende prévu = dernier dividende × (1 + variation habituelle de chaque tendance, "
                       f"pondérée par sa probabilité). Modèle appris sur {P.notice['appris_sur_les_exercices'][0]}–"
                       f"{P.notice['appris_sur_les_exercices'][1]} : il ne connaît pas {N + 1}.")

            if st.button(f"➡️ Utiliser ce scénario pour {nom} dans le portefeuille"):
                st.session_state.remplacements[choix] = {
                    "dpa_predit": float(res["dpa_predit"]), "proba_max": float(res["proba_max"]),
                    "confiance": ligne["confiance"].iloc[0], "societe": nom}
                st.success(f"Scénario de {nom} ({res['dpa_predit']:.3f} DT) envoyé à l'onglet Portefeuille.")

    else:
        # ---------- Contrôle honnête : prédictions faites année par année SANS connaître l'année prédite (06d)
        st.subheader("Le modèle s'est-il trompé dans le passé ?")
        st.caption("Pour chaque année, le notebook 06d a entraîné le modèle uniquement sur les années précédentes, "
                   "puis prédit l'année suivante : c'est exactement la situation d'un investisseur. "
                   "On compare ici ces prédictions au dividende réellement voté.")
        pr = P.predictions_06d
        modele_nom = P.notice["modele"]
        hist_pred = pr[pr["modele"] == modele_nom].copy()
        naif = pr[pr["modele"].str.contains("an dernier")].copy()
        ok = hist_pred.dropna(subset=["dpa"])
        bonne_tendance = (ok["classe"] == ok["classe_predite"]).mean()
        err_mod = (ok["dpa_predit"] - ok["dpa"]).abs().mean()
        okn = naif.dropna(subset=["dpa"])
        err_naif = (okn["dpa_predit"] - okn["dpa"]).abs().mean()
        k1, k2, k3 = st.columns(3)
        k1.metric("Tendance bien prévue", f"{bonne_tendance:.0%}", f"sur {len(ok)} prédictions", delta_color="off")
        k2.metric("Erreur moyenne du modèle", f"{err_mod:.3f} DT")
        k3.metric("Erreur « comme l'an dernier »", f"{err_naif:.3f} DT", "méthode naïve de référence",
                  delta_color="off")

        soc = hist_pred.drop_duplicates("isin").sort_values("societe")
        choix_p = st.selectbox("Société", soc["isin"], format_func=lambda i: soc.set_index("isin").loc[i, "societe"])
        h = hist_pred[hist_pred["isin"] == choix_p].sort_values("exercice")
        dd = pd.concat([h[["exercice", "dpa"]].rename(columns={"dpa": "valeur"}).assign(serie="voté (réel)"),
                        h[["exercice", "dpa_predit"]].rename(columns={"dpa_predit": "valeur"}).assign(
                            serie="prédit l'année d'avant")])
        st.altair_chart(alt.Chart(dd).mark_line(point=True).encode(
            x="exercice:O", y=alt.Y("valeur:Q", title="dividende par action (DT)"),
            color=alt.Color("serie:N", title=None, scale=alt.Scale(range=["#eb6834", "#2a78d6"])),
            tooltip=["exercice", "serie", alt.Tooltip("valeur:Q", format=".3f")]).properties(height=280),
            use_container_width=True)
        st.dataframe(h[["exercice", "dpa_prec", "dpa_predit", "dpa", "classe_predite", "classe", "proba_max"]]
                     .rename(columns={"dpa_prec": "dividende N-1", "dpa_predit": "prédit", "dpa": "réel",
                                      "classe_predite": "tendance prédite", "classe": "tendance réelle",
                                      "proba_max": "confiance"})
                     .style.format({"dividende N-1": "{:.3f}", "prédit": "{:.3f}", "réel": "{:.3f}",
                                    "confiance": "{:.0%}"}, na_rep="—"),
                     use_container_width=True, hide_index=True)

# =========================================================================== #
# 3. PORTEFEUILLE
# =========================================================================== #
with tab_pf:
    P = predicteur()
    MK = marche()
    N = P.dernier_exercice
    st.header("Construire un portefeuille diversifié")
    st.caption(f"Le rendement de dividende de chaque action est celui **prévu pour l'exercice {N + 1}** "
               f"(onglet 2), divisé par le dernier cours disponible ({MK.prix.index.max():%d/%m/%Y}).")

    c = st.columns(6)
    montant = c[0].number_input("Montant à placer (DT)", 1_000, 10_000_000, 100_000, step=5_000)
    poids_max = c[1].slider("Poids max par action", 0.05, 0.50, 0.15, 0.01, format="%.2f")
    aversion = c[2].slider("Aversion au risque δ", 0.5, 10.0, 2.5, 0.5)
    rf = c[3].slider("Taux sans risque (TMM)", 0.0, 0.12, 0.075, 0.0025, format="%.4f")
    liq_min = c[4].number_input("Liquidité min (DT/séance)", 0, 1_000_000, 20_000, step=5_000)
    tau = c[5].slider("τ Black-Litterman", 0.01, 0.20, 0.05, 0.01)

    pred = (previsions_futur().drop_duplicates("isin").set_index("isin")
            [["societe", "dpa_predit", "confiance", "proba_max"]].copy())
    pred["source_dpa"] = f"prévision {N + 1}"
    for isin, rmp in st.session_state.remplacements.items():
        for k_, v_ in rmp.items():
            pred.loc[isin, k_] = v_
        pred.loc[isin, "source_dpa"] = "scénario (onglet 2)"
    if st.session_state.remplacements:
        st.info("Scénarios de l'onglet 2 utilisés ici : " + ", ".join(
            f"{v['societe']} = {v['dpa_predit']:.3f} DT" for v in st.session_state.remplacements.values()))
        if st.button("Revenir aux prévisions de base"):
            st.session_state.remplacements = {}
            st.rerun()

    univ, toutes = MK.univers(pred, liq_min, 0.5)
    exclure = st.multiselect("Exclure des actions (choix de l'investisseur)", univ.index,
                             format_func=lambda i: univ.loc[i, "nom"])
    univ = univ.drop(index=exclure)

    if len(univ) < 3:
        st.warning("Moins de 3 actions dans l'univers : baissez la liquidité minimale ou retirez des exclusions.")
        st.stop()

    t0 = time.perf_counter()
    isins = list(univ.index)
    sigma, retrait = MK.covariance(isins)
    univ["volatilite"] = np.sqrt(np.diag(sigma))
    DIV = univ["rendement_dividende"].values
    MU_HIST = DIV + MK.rendement_cours(isins)
    BL = m.black_litterman(univ, sigma, aversion, tau, rf)
    MU_BL = BL["rendement_BL"].values
    opt = dict(poids_max=poids_max, aversion=aversion, taux_sans_risque=rf)
    pf = {
        "Poids égaux": np.ones(len(isins)) / len(isins),
        "Variance minimale": m.optimiser(MU_HIST, sigma, "variance_min", **opt),
        "Mean-variance (cours passés)": m.optimiser(MU_HIST, sigma, "utilite", **opt),
        "Dividende maximal": m.optimiser(DIV, sigma, "dividende_max", **opt),
        "Black-Litterman": m.optimiser(MU_BL, sigma, "utilite", **opt),
    }
    front = m.frontiere(MU_BL, sigma, poids_max)
    duree = time.perf_counter() - t0

    st.caption(f"Univers : **{len(univ)} actions** sur {len(toutes)} cotées "
               f"({(toutes['motif_exclusion'] != '').sum()} exclues par les règles, {len(exclure)} par vous) · "
               f"Ledoit-Wolf : corrélations rapprochées de la moyenne à {retrait:.0%} · "
               f"5 portefeuilles et frontière efficiente optimisés en **{duree:.1f} s**")

    bilan = pd.DataFrame({n: m.caracteristiques(w, MU_BL, sigma, DIV, rf) for n, w in pf.items()}).T
    g, d = st.columns([1, 1.15])
    with g:
        st.subheader("Rendement et risque de chaque portefeuille")
        pts_actions = pd.DataFrame({"risque": univ["volatilite"], "rendement": MU_BL, "nom": univ["nom"]})
        pts_pf = bilan.reset_index().rename(columns={"index": "portefeuille", "risque (volatilité)": "risque",
                                                     "rendement attendu": "rendement"})
        couleurs = alt.Scale(domain=list(pf), range=["#9a9a9a", "#2e9e5b", "#d03b3b", "#7b5cd6", "#eb6834"])
        graph = (alt.Chart(pts_actions).mark_circle(color="#c8c8c8", size=40).encode(
            x=alt.X("risque:Q", axis=alt.Axis(format="%"), title="risque (volatilité annuelle)"),
            y=alt.Y("rendement:Q", axis=alt.Axis(format="%"), title="rendement attendu (Black-Litterman)",
                    scale=alt.Scale(zero=False)),
            tooltip=["nom", alt.Tooltip("rendement:Q", format=".1%"), alt.Tooltip("risque:Q", format=".1%")]))
        if len(front):
            graph += alt.Chart(front).mark_line(color="#2a78d6", strokeWidth=2.5).encode(x="risque:Q", y="rendement:Q")
        graph += alt.Chart(pts_pf).mark_point(size=220, filled=True, stroke="white", strokeWidth=1.5).encode(
            x="risque:Q", y="rendement:Q",
            color=alt.Color("portefeuille:N", scale=couleurs,
                            legend=alt.Legend(orient="bottom", columns=3, title=None)),
            tooltip=["portefeuille", alt.Tooltip("rendement:Q", format=".1%"), alt.Tooltip("risque:Q", format=".1%"),
                     alt.Tooltip("ratio de Sharpe:Q", format=".2f")])
        graph += alt.Chart(pd.DataFrame({"y": [rf]})).mark_rule(color="#9a9a9a", strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(graph.properties(height=400), use_container_width=True)
    with d:
        st.subheader("Comparaison")
        court = bilan.rename(columns={"rendement attendu": "rendement", "dont dividendes": "dont div.",
                                      "risque (volatilité)": "risque", "ratio de Sharpe": "Sharpe",
                                      "nombre d'actions (> 1 %)": "actions", "poids maximal": "poids max"})
        st.dataframe(court.style.format({"rendement": "{:.1%}", "dont div.": "{:.1%}", "risque": "{:.1%}",
                                         "Sharpe": "{:.2f}", "actions": "{:.0f}", "poids max": "{:.0%}"}),
                     use_container_width=True)
        strategie = st.radio("Portefeuille à acheter", list(pf), index=4, horizontal=True)

    w = pd.Series(pf[strategie], index=isins)
    alloc = univ.assign(poids=w)
    alloc = alloc[alloc["poids"] > 0.005].sort_values("poids", ascending=False)
    alloc["montant_cible"] = alloc["poids"] * montant
    alloc["actions_a_acheter"] = np.floor(alloc["montant_cible"] / alloc["cours"]).astype(int)
    alloc["montant_investi"] = alloc["actions_a_acheter"] * alloc["cours"]
    alloc["dividende_attendu"] = alloc["actions_a_acheter"] * alloc["dpa_predit"]
    alloc["rendement_BL"] = BL["rendement_BL"].reindex(alloc.index)

    st.subheader(f"🧾 Ordre d'achat — {strategie}, {montant:,.0f} DT".replace(",", " "))
    k1, k2, k3, k4 = st.columns(4)
    investi = alloc["montant_investi"].sum()
    k1.metric("Investi", f"{investi:,.0f} DT".replace(",", " "), f"reste {montant - investi:,.0f} DT".replace(",", " "),
              delta_color="off")
    k2.metric("Dividendes attendus / an", f"{alloc['dividende_attendu'].sum():,.0f} DT".replace(",", " "),
              f"{alloc['dividende_attendu'].sum() / max(investi, 1):.1%} du montant investi", delta_color="off")
    k3.metric("Rendement attendu", f"{bilan.loc[strategie, 'rendement attendu']:.1%}")
    k4.metric("Risque", f"{bilan.loc[strategie, 'risque (volatilité)']:.1%}",
              f"{len(alloc)} actions", delta_color="off")

    g2, d2 = st.columns([1, 1.3])
    with g2:
        st.altair_chart(alt.Chart(alloc.reset_index()).mark_bar(color="#eb6834").encode(
            x=alt.X("poids:Q", axis=alt.Axis(format="%"), title="part du portefeuille"),
            y=alt.Y("nom:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
            tooltip=["nom", alt.Tooltip("poids:Q", format=".1%"), "actions_a_acheter",
                     alt.Tooltip("dpa_predit:Q", format=".3f")]).properties(height=max(200, 24 * len(alloc))),
            use_container_width=True)
    with d2:
        st.dataframe(alloc[["nom", "poids", "cours", "actions_a_acheter", "montant_investi", "dpa_predit",
                            "rendement_dividende", "dividende_attendu", "source_dpa"]]
                     .rename(columns={"dpa_predit": "dividende prévu (DT)", "rendement_dividende": "rdt dividende"})
                     .style.format({"poids": "{:.1%}", "cours": "{:.2f}", "montant_investi": "{:,.0f}",
                                    "dividende prévu (DT)": "{:.3f}", "rdt dividende": "{:.1%}",
                                    "dividende_attendu": "{:,.0f}"}),
                     use_container_width=True, hide_index=True, height=max(200, 36 * len(alloc) + 40))

    with st.expander("Black-Litterman : équilibre du marché, opinion (dividende prédit) et rendement retenu"):
        st.dataframe(BL.sort_values("rendement_BL", ascending=False).style.format(
            {"poids_marche": "{:.1%}", "equilibre": "{:.1%}", "opinion": "{:.1%}", "confiance_opinion": "{:.2f}",
             "rendement_BL": "{:.1%}"}), use_container_width=True)
    with st.expander("Actions exclues de l'univers et pourquoi"):
        st.dataframe(toutes[toutes["motif_exclusion"] != ""][["nom", "motif_exclusion", "capitaux_moyens",
                                                               "part_seances_echangees", "dpa_predit"]],
                     use_container_width=True)
