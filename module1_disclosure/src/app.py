"""
Démo Gradio autonome du Disclosure Reader (la même analyse que la page /documents d'InvestIQ).

On dépose un PDF d'indicateurs trimestriels : le modèle lit la page et affiche les chiffres clés,
une explication simple, le tableau complet (CSV) et la page annotée.

Usage (depuis la racine du dépôt) :
    python module1_disclosure/src/app.py --modele module1_disclosure/modele_disclosure_reader
"""
import argparse
import sys
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import disclosure_moteur as M  # noqa: E402

ICI = Path(__file__).resolve().parent.parent


def _df(t):
    return pd.DataFrame(t["lignes"], columns=t["colonnes"]) if t["lignes"] else pd.DataFrame()


def analyser(fichier, num_page):
    if fichier is None:
        raise gr.Error("Déposez d'abord un rapport PDF.")
    try:
        r = M.analyser_pdf(fichier, int(num_page or 0))
    except M.ErreurAnalyse as exc:
        raise gr.Error(str(exc))

    if not r["cartes"]:
        resume = ("Aucun chiffre comparable n'a été trouvé sur cette page. Le tableau est peut-être sur une "
                  "autre page : ouvrez « Options » et choisissez le numéro de page.")
        cartes = ""
    else:
        cartes = M.cartes_html([{"libelle": c["libelle"], "texte_n": c["valeur"], "periode": c["periode"],
                                 "texte_n1": c["valeur_avant"], "periode1": c["periode_avant"],
                                 "evol": c["evolution"], "texte_evol": c["evolution_texte"]} for c in r["cartes"]])
        resume = r["resume"]
        if r["resume_ia"]:
            resume += "\n\n<sub>✅ Texte rédigé par l'IA ; chaque chiffre a été vérifié dans le rapport.</sub>"

    csv = Path(tempfile.gettempdir()) / f"chiffres_{Path(fichier).stem}.csv"
    csv.write_text(r["csv"], encoding="utf-8-sig")
    import base64
    import io
    image = Image.open(io.BytesIO(base64.b64decode(r["image"])))
    entete = M.entete_html(r["societe"], r["titre_periode"], r["fiabilite"], r["unite"])
    return (gr.Column(visible=True), entete, cartes, resume, _df(r["tableau"]), str(csv), image,
            _df(r["tableau_regles"]))


def construire_interface():
    with gr.Blocks(title="Comprendre un rapport financier") as demo:
        gr.Markdown("# 📄 Comprendre un rapport financier\n"
                    "Chaque trimestre, les sociétés cotées à la Bourse de Tunis publient leurs chiffres dans un PDF "
                    "difficile à lire. **Déposez-le ici** : l'outil lit les chiffres et vous explique l'essentiel "
                    "en quelques phrases.")
        fichier = gr.File(label="Déposez le rapport PDF ici", file_types=[".pdf"], type="filepath")
        exemples = sorted((ICI / "exemples").glob("*.pdf"))[:4]
        if exemples:
            gr.Examples([[str(e)] for e in exemples], inputs=[fichier],
                        label="Pas de fichier sous la main ? Essayez un de ces rapports :")
        with gr.Accordion("Options", open=False):
            num_page = gr.Number(label="Numéro de page (0 = la page du tableau est trouvée automatiquement)",
                                 value=0, precision=0, minimum=0)
        bouton = gr.Button("Expliquer ce rapport", variant="primary", size="lg")

        with gr.Column(visible=False) as resultats:
            entete = gr.HTML()
            cartes = gr.HTML()
            gr.Markdown("### Ce qu'il faut retenir")
            resume = gr.Markdown()
            with gr.Accordion("📋 Voir tous les chiffres du rapport", open=False):
                table = gr.Dataframe(wrap=True, interactive=False)
                csv = gr.File(label="Télécharger ces chiffres (s'ouvre dans Excel)")
            with gr.Accordion("🔍 Voir comment l'outil a lu la page", open=False):
                gr.Markdown("Chaque cadre coloré montre ce que l'outil a reconnu :")
                gr.HTML(M.LEGENDE)
                image = gr.Image(show_label=False, type="pil")
            with gr.Accordion("⚙️ Pour les curieux : comparaison avec une méthode sans IA", open=False):
                gr.Markdown("La même page lue par des règles fixes, sans intelligence artificielle. "
                            "Elles se trompent dès que la présentation du tableau change.")
                table_regles = gr.Dataframe(wrap=True, interactive=False)

        bouton.click(analyser, [fichier, num_page],
                     [resultats, entete, cartes, resume, table, csv, image, table_regles])
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", default=str(ICI / "modele_disclosure_reader"))
    parser.add_argument("--partager", action="store_true", help="crée un lien public temporaire")
    args = parser.parse_args()
    try:
        M.charger_modele(args.modele)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    construire_interface().launch(inbrowser=True, share=args.partager, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
