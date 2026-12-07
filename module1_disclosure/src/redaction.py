"""
Partie 2 — Rédaction d'une explication simple par un LLM, à partir des chiffres VÉRIFIÉS du modèle.

Principe :
  1. on donne au LLM uniquement une liste de faits déjà calculés et formatés (+ définitions simples)
  2. il rédige en langage courant, sans conseil d'investissement
  3. on vérifie que CHAQUE nombre du texte existe dans les faits ; sinon le texte est rejeté

Compatible avec toute API au format OpenAI (Gemini, Groq, OpenAI, Ollama en local...).
Configuration par variables d'environnement :
    LLM_API_KEY   la clé (obligatoire, sauf Ollama)
    LLM_BASE_URL  par défaut : Gemini  https://generativelanguage.googleapis.com/v1beta/openai/
    LLM_MODEL     par défaut : gemini-2.5-flash
"""
import os
import re
import unicodedata

import httpx

BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODELE = os.environ.get("LLM_MODEL", "gemini-2.5-flash")
CLE = os.environ.get("LLM_API_KEY", "")

DEFINITIONS = [
    (r"produit net bancaire|\bpnb\b", "ce que la banque gagne grâce à son activité (intérêts et commissions), avant ses frais"),
    (r"produits? d.exploitation bancaire", "tout ce que la banque encaisse grâce à son activité"),
    (r"charges? d.exploitation bancaire", "ce que la banque paie pour obtenir son argent (intérêts versés aux déposants…)"),
    (r"depot", "l'argent que les clients ont confié à la banque"),
    (r"credit|creances sur la clientele", "l'argent que la banque a prêté à ses clients"),
    (r"capitaux propres", "l'argent qui appartient aux actionnaires de la société"),
    (r"charges operatoires|charges generales|frais de personnel", "les frais de fonctionnement (salaires, loyers, etc.)"),
    (r"chiffre d.affaires|\bca\b|revenus?|ventes?", "le total de ce que la société a vendu"),
    (r"production", "ce que la société a fabriqué"),
    (r"investissement", "l'argent dépensé pour préparer l'avenir (machines, bâtiments…)"),
    (r"endettement|emprunt|dette", "l'argent que la société doit rembourser"),
    (r"primes? emises?", "ce que les clients ont payé à l'assurance pour être couverts"),
    (r"sinistre", "ce que l'assurance a payé à ses clients après des accidents ou dommages"),
    (r"mises? en force", "les nouveaux contrats de leasing qui ont démarré"),
    (r"approbation", "les contrats de leasing accordés"),
    (r"tresorerie", "l'argent disponible immédiatement"),
    (r"portefeuille", "les titres financiers (actions, obligations) détenus"),
]

CONSIGNES = """Tu expliques les résultats trimestriels d'une société cotée à la Bourse de Tunis à une personne \
qui ne connaît rien à la finance.

Règles OBLIGATOIRES :
- Utilise UNIQUEMENT les faits fournis. N'invente rien, ne calcule aucun nouveau chiffre, n'arrondis pas autrement.
- Recopie les montants et pourcentages EXACTEMENT comme ils sont écrits dans les faits.
- Écris en français simple : phrases courtes, aucun jargon. Remplace chaque terme technique par sa définition simple.
- Aucun conseil d'investissement, aucune prédiction (ne dis jamais d'acheter, vendre ou que l'action va monter).
- Format : un titre d'une ligne, puis 4 à 6 phrases courtes, puis une phrase de conclusion neutre \
qui résume la tendance générale (plutôt en progression, en recul ou contrastée).
- Pas de liste à puces, pas de tableau."""


def sans_accents(t):
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)).lower()


def definition(libelle):
    cle = sans_accents(libelle)
    for motif, d in DEFINITIONS:
        if re.search(motif, cle):
            return d
    return ""


def formater_faits(societe, titre_periode, constats):
    lignes = [f"Société : {societe or 'non précisée'}", f"Période : {titre_periode}", "Faits :"]
    for c in constats:
        d = definition(c["libelle"])
        fait = f"- {c['libelle']}" + (f" (= {d})" if d else "") + f" : {c['texte_n']} {c['periode']}"
        if c.get("texte_n1"):
            fait += f" ; {c['texte_n1']} {c['periode1']}"
        if c.get("texte_evol"):
            fait += f" ; évolution : {c['texte_evol']}"
        lignes.append(fait)
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Vérification : chaque nombre du texte doit exister dans les faits
# ---------------------------------------------------------------------------
RE_NOMBRE = re.compile(r"(?<![\w,])\d{1,3}(?:[  ]\d{3})+(?:,\d+)?|\d+(?:[,.]\d+)?")


def nombres(texte):
    return {re.sub(r"[  ]", "", n).replace(".", ",") for n in RE_NOMBRE.findall(texte)}


RE_POURCENT = re.compile(r"(\d+(?:[,.]\d+)?)\s?%")


def pourcentages(texte):
    return {p.replace(".", ",") for p in RE_POURCENT.findall(texte)}


def verifier(texte, faits):
    """Renvoie la liste des nombres du texte absents des faits (liste vide = texte fiable)."""
    autorises = nombres(faits) | {str(i) for i in range(0, 13)}  # petits entiers : "3e trimestre", "9 mois"...
    intrus = {n for n in nombres(texte) if n not in autorises}
    # un pourcentage doit exister tel quel dans les faits (même un petit nombre comme "7 %")
    intrus |= {p + " %" for p in pourcentages(texte) if p not in pourcentages(faits)}
    return sorted(intrus)


# ---------------------------------------------------------------------------
# Appel du LLM
# ---------------------------------------------------------------------------
def appeler_llm(faits, cle=None, base_url=None, modele=None, client=None):
    cle = cle if cle is not None else CLE
    url = (base_url or BASE_URL).rstrip("/") + "/chat/completions"
    corps = {
        "model": modele or MODELE,
        "temperature": 0.2,
        "messages": [{"role": "system", "content": CONSIGNES},
                     {"role": "user", "content": faits}],
    }
    entetes = {"Authorization": f"Bearer {cle}"} if cle else {}
    client = client or httpx.Client(timeout=60)
    r = client.post(url, json=corps, headers=entetes)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def rediger(societe, titre_periode, constats, **kwargs):
    """Renvoie (texte, statut). statut : 'ok', 'rejete', 'indisponible'."""
    if not constats:
        return "", "indisponible"
    if not (kwargs.get("cle") or CLE) and "localhost" not in (kwargs.get("base_url") or BASE_URL):
        return "", "indisponible"
    faits = formater_faits(societe, titre_periode, constats)
    for tentative in range(2):
        try:
            texte = appeler_llm(faits if tentative == 0 else
                                faits + "\n\nATTENTION : recopie les chiffres exactement, sans en ajouter.", **kwargs)
        except Exception as e:  # réseau, clé invalide, quota...
            return f"{type(e).__name__}: {e}", "indisponible"
        intrus = verifier(texte, faits)
        if not intrus:
            return texte, "ok"
    return f"Chiffres non trouvés dans les faits : {', '.join(intrus)}", "rejete"
