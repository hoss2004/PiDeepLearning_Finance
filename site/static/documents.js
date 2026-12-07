/* InvestIQ — Module 1 : comprendre un rapport financier (Disclosure Reader) */
(() => {
  const {$, esc} = IQ;
  const input = $('#docFichier'), drop = $('#docDrop'), btn = $('#docBtn'), statut = $('#docStatut');
  let fichier = null, urlCsv = null;

  /* ---------- État du serveur : modèle installé ? LLM configuré ? ---------- */
  fetch('/api/documents/etat').then(r => r.json()).then(E => {
    $('#docEtat').innerHTML = !E.modele_present
      ? `<div class="doc-err">Le modèle n'est pas encore installé sur ce serveur. Lancez <code>${esc(E.commande)}</code> à la racine du projet, puis rechargez la page.</div>`
      : E.llm_configure ? 'Explication rédigée par l\'IA, chaque chiffre vérifié dans le rapport.'
                        : 'Explication calculée directement à partir des chiffres lus (aucune IA générative configurée).';
  }).catch(() => { $('#docEtat').textContent = 'Serveur injoignable.'; });

  /* ---------- Choix du fichier (clic ou glisser-déposer) ---------- */
  const choisir = f => {
    if (!f) return;
    if (!/\.pdf$/i.test(f.name)) { IQ.toast('Choisissez un fichier PDF.'); return; }
    fichier = f; $('#docNom').textContent = f.name; btn.disabled = false;
  };
  input.addEventListener('change', () => choisir(input.files[0]));
  ['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => choisir(e.dataTransfer.files[0]));

  /* ---------- Petit rendu Markdown (gras, listes, paragraphes) ---------- */
  const md = t => {
    const ligne = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/&lt;\/?sub&gt;/g, '');
    let html = '', liste = false;
    for (const l of String(t || '').split('\n')) {
      const m = l.match(/^\s*[-*•]\s+(.*)/);
      if (m) { if (!liste) { html += '<ul>'; liste = true; } html += `<li>${ligne(m[1])}</li>`; continue; }
      if (liste) { html += '</ul>'; liste = false; }
      if (l.trim()) html += `<p>${ligne(l.replace(/^#+\s*/, ''))}</p>`;
    }
    return html + (liste ? '</ul>' : '');
  };

  const tableau = (el, T) => {
    if (!T.lignes.length) { el.innerHTML = '<tr><td class="note">Aucun tableau reconnu sur cette page.</td></tr>'; return; }
    const iType = T.colonnes.indexOf('Type');
    el.innerHTML = `<thead><tr>${T.colonnes.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${
      T.lignes.map(l => `<tr class="${l[iType] === 'Section' ? 'section' : ''}">${l.map(v => `<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody>`;
  };

  const carte = c => {
    const e = c.evolution;
    const [cls, txt] = e == null ? ['flat', ''] : Math.abs(e) <= 1 ? ['flat', '= stable'] : e > 0 ? ['up', `▲ ${c.evolution_texte}`] : ['down', `▼ ${c.evolution_texte}`];
    return `<div class="doc-card"><div class="t">${esc(c.libelle)}</div><div class="d">${esc(c.definition)}</div>
      <div class="v">${esc(c.valeur)}</div><div class="p">${esc(c.periode)}</div>
      <div class="e ${cls}">${esc(txt)}</div><div class="p">contre ${esc(c.valeur_avant)} ${esc(c.periode_avant)}</div></div>`;
  };

  /* ---------- Analyse ---------- */
  async function analyser() {
    if (!fichier) return;
    const fd = new FormData();
    fd.append('fichier', fichier);
    fd.append('page', String(parseInt($('#docPage').value, 10) || 0));
    btn.disabled = true;
    statut.innerHTML = '<span class="doc-spin"></span>Lecture du rapport… (la première fois, le chargement du modèle prend un peu plus de temps)';
    try {
      const r = await fetch('/api/documents/analyser', {method: 'POST', body: fd});
      const R = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(R.detail || `Erreur ${r.status}`);
      afficher(R);
      statut.textContent = `Page ${R.page} sur ${R.nb_pages} analysée.`;
    } catch (e) {
      statut.innerHTML = `<span class="doc-err" style="display:inline-block">${esc(e.message)}</span>`;
    } finally { btn.disabled = false; }
  }
  btn.addEventListener('click', analyser);

  function afficher(R) {
    $('#docSociete').textContent = R.societe;
    $('#docPeriode').textContent = `Résultats du ${R.titre_periode}`;
    const f = {'élevée': ['ok', 'Lecture fiable'], 'moyenne': ['moy', 'Lecture à vérifier'], 'faible': ['bas', 'Lecture incertaine']}[R.fiabilite];
    $('#docFiab').className = `doc-badge ${f[0]}`; $('#docFiab').textContent = f[1];
    $('#docUnite').textContent = R.unite && R.unite !== 'DT' ? `Montants convertis en dinars (le rapport est en ${R.unite_texte})` : 'Montants en dinars';

    $('#docCartes').innerHTML = R.cartes.map(carte).join('');
    $('#docResume').innerHTML = R.cartes.length ? md(R.resume)
      : '<p>Aucun chiffre comparable n\'a été trouvé sur cette page. Le tableau est peut-être sur une autre page : indiquez son numéro ci-dessus et relancez.</p>';
    $('#docSource').textContent = !R.cartes.length ? '' : R.resume_ia
      ? 'Texte rédigé par l\'IA à partir des chiffres lus ; chaque chiffre a été vérifié dans le rapport.'
      : 'Phrases calculées directement à partir des chiffres lus par le modèle : aucun chiffre n\'est inventé.';

    tableau($('#docTable'), R.tableau);
    tableau($('#docTableRegles'), R.tableau_regles);
    if (urlCsv) URL.revokeObjectURL(urlCsv);
    urlCsv = URL.createObjectURL(new Blob(['﻿' + R.csv], {type: 'text/csv;charset=utf-8'}));
    $('#docCsv').href = urlCsv; $('#docCsv').download = `chiffres_${(R.fichier || 'rapport').replace(/\.pdf$/i, '')}.csv`;
    $('#docCsv').style.display = R.csv ? '' : 'none';
    $('#docImage').src = `data:image/jpeg;base64,${R.image}`;
    $('#docLegende').innerHTML = R.legende.map(l => `<span style="border-color:${l.couleur}">${esc(l.nom)}</span>`).join('');

    $('#docResultats').style.display = '';
    $('#docResultats').scrollIntoView({behavior: IQ.reduit ? 'auto' : 'smooth', block: 'start'});
  }
})();
