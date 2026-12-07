/* InvestIQ — page Portefeuille (LLM/RAG du 07b) : décrire, calculer, comprendre, décider */
(() => {
  const {$, $$, fr, pct, dt, esc, icon, panier, toast, marche, lireFlux, post, anim, G} = IQ;
  const S = {M: null, profil: 'equilibre', pfH: 3, objectif: 'equilibre', exclSect: [], exclSoc: [], inclSoc: [], pf: null, retirees: new Set()};
  const COUL = ['#8b6cff', '#b9a6ff', '#3ecf8e', '#f2b84b', '#ff6b5e', '#5bc0eb', '#e86bd6', '#9b98a8', '#6d6a7a'];
  const objLabel = {equilibre: 'équilibre', dividendes: 'revenus (dividendes)', croissance: 'croissance'};

  anim.page();
  const etape = n => $$('#stepper span').forEach(s => { const k = +s.dataset.s; s.classList.toggle('on', k === n); s.classList.toggle('done', k < n); });

  /* ---------- Formulaire ---------- */
  $$('#profil button').forEach(b => b.addEventListener('click', () => { $$('#profil button').forEach(x => x.classList.toggle('on', x === b)); S.profil = b.dataset.p; }));
  $$('#pfHorizon button').forEach(b => b.addEventListener('click', () => { $$('#pfHorizon button').forEach(x => x.classList.toggle('on', x === b)); S.pfH = +b.dataset.h; }));
  $('#montant').addEventListener('input', e => { const v = e.target.value.replace(/\D/g, ''); e.target.value = v ? (+v).toLocaleString((window.IQ_LOC||'fr-FR')) : ''; });
  $('#build').addEventListener('click', () => construire());

  function panierRendu() {
    if (!S.M) return;
    const noms = new Map(S.M.actions.map(a => [a.isin, a.nom]));
    const L = panier.liste().filter(i => noms.has(i));
    $('#basket').innerHTML = L.length ? L.map(i => `<span class="chip on">${esc(noms.get(i))}<button type="button" aria-label="Retirer ${esc(noms.get(i))}" data-isin="${i}">${icon.x}</button></span>`).join('')
      : '<span class="note">Vide : InvestIQ choisit parmi les actions assez échangées.</span>';
    $('#basketNote').textContent = L.length >= 3 ? `(${L.length} actions : le portefeuille se limite à votre sélection)` : L.length ? '(au moins 3 pour limiter le portefeuille à votre sélection)' : '';
    $$('#basket button').forEach(b => b.addEventListener('click', () => panier.basculer(b.dataset.isin, noms.get(b.dataset.isin))));
  }
  document.addEventListener('iq:panier', panierRendu);

  /* ---------- ① Comprendre la demande (LLM) ---------- */
  const exemples = ['50 000 DT, peu de risque, pas de banques', '100 mille dinars, je veux des revenus réguliers', '60 000 DT, je veux absolument SFBT, BIAT et Poulina'];
  $('#exDemandes').innerHTML = exemples.map(e => `<button class="chip" type="button">${esc(e)}</button>`).join('');
  $$('#exDemandes .chip').forEach(b => b.addEventListener('click', () => { $('#demande').value = b.textContent; comprendre(); }));
  $('#demandeForm').addEventListener('submit', e => { e.preventDefault(); comprendre(); });

  function compris(info) {
    const chip = (t, k, v) => `<span class="chip on">${esc(t)}${k ? `<button type="button" aria-label="Retirer ${esc(t)}" data-k="${k}" data-v="${esc(v)}">${icon.x}</button>` : ''}</span>`;
    const L = [chip('objectif : ' + objLabel[S.objectif])]
      .concat(S.exclSect.map(s => chip('sans ' + s, 'exclSect', s)), S.exclSoc.map(s => chip('sans ' + s, 'exclSoc', s)), S.inclSoc.map(s => chip('avec ' + s, 'inclSoc', s)));
    $('#compris').innerHTML = (info ? `<span class="note">Compris en ${info.duree_s} s par ${esc(info.llm)} · vérifié par des règles</span>` : '') +
      `<div class="row2">${L.join('')}</div>` + (info && info.notes && info.notes.length ? `<span class="note warn">${esc(info.notes.join(' · '))}</span>` : '');
    $$('#compris .chip button').forEach(b => b.addEventListener('click', () => { S[b.dataset.k] = S[b.dataset.k].filter(x => x !== b.dataset.v); compris(); }));
    anim.entree($$('#compris .chip'), {y: 8, stagger: .04, d: .4});
  }
  async function comprendre() {
    const demande = $('#demande').value.trim(); if (!demande) return;
    const btn = $('#comprendreBtn'); btn.textContent = 'Lecture…'; btn.disabled = true;
    try {
      const r = await post('/api/portefeuille/comprendre', {demande});
      const R = await r.json();
      if (!r.ok) { toast(R.detail); return; }
      const p = R.parametres;
      if (p.montant) $('#montant').value = Math.round(p.montant).toLocaleString((window.IQ_LOC||'fr-FR'));
      S.profil = p.profil; $$('#profil button').forEach(x => x.classList.toggle('on', x.dataset.p === p.profil));
      S.pfH = p.horizon >= 4 ? 5 : p.horizon >= 2 ? 3 : 1; $$('#pfHorizon button').forEach(x => x.classList.toggle('on', +x.dataset.h === S.pfH));
      S.objectif = p.objectif; S.exclSect = p.exclure_secteurs; S.exclSoc = p.exclure_societes; S.inclSoc = p.inclure_societes;
      compris(R); construire();
    } catch (e) { toast('Le serveur ne répond pas.'); }
    finally { btn.textContent = 'Comprendre'; btn.disabled = false; }
  }

  /* ---------- ② Calculer ---------- */
  async function construire() {
    const montant = +$('#montant').value.replace(/\D/g, '') || 0;
    if (montant < 1000) { toast('Indiquez au moins 1 000 DT'); return; }
    etape(2);
    const res = $('#pfRes'); res.classList.add('skeleton'); $('#build').textContent = 'Calcul en cours…'; $('#build').disabled = true;
    const sel = panier.liste();
    let r, P;
    try {
      r = await post('/api/portefeuille', {montant, profil: S.profil, panier: sel.length >= 3 ? sel : [], horizon: S.pfH, objectif: S.objectif,
                                            exclure_secteurs: S.exclSect, exclure_societes: S.exclSoc, inclure_societes: S.inclSoc});
      P = await r.json();
    } catch (e) { P = {detail: 'Le serveur ne répond pas.'}; r = {ok: false}; }
    res.classList.remove('skeleton'); $('#build').textContent = 'Construire mon portefeuille'; $('#build').disabled = false;
    if (!r.ok) { res.innerHTML = `<div class="empty" style="margin:auto"><b>Impossible</b>${esc(P.detail)}</div>`; return; }
    S.pf = P; S.retirees = new Set();
    resultat(); etape(3);
    if (innerWidth < 1080) res.scrollIntoView({behavior: IQ.reduit ? 'auto' : 'smooth'});
  }

  /* Les modules se vérifient entre eux : liquidité, groupes d'actionnaires, contagion, risque IA */
  async function controle(P) {
    const el = $('#ctl'); if (!el) return;
    try {
      const r = await post('/api/hub/portefeuille/controle', {lignes: P.lignes, risque: true});
      const C = await r.json(); if (!r.ok) throw new Error(C.detail);
      if (S.pf !== P) return;
      const ton = t => ({pos: 'up', neg: 'down', neu: 'warn'}[t] || 'warn');
      const L = C.liquidite;
      el.innerHTML = (L ? `<div class="kpi-grid" style="margin-bottom:12px">
          <div class="kcard"><small>Revendable en 1 séance</small><b class="num">${fr(L.vendu_1, 0)} %</b></div>
          <div class="kcard"><small>en 5 séances</small><b class="num">${fr(L.vendu_5, 0)} %</b></div>
          <div class="kcard"><small>en 10 séances</small><b class="num">${fr(L.vendu_10, 0)} %</b></div>
          <div class="kcard"><small>Ligne la plus lente</small><b style="font-size:15px">${esc(L.goulot || '—')}</b><div class="note">${L.goulot_seances ?? '—'} séances</div></div></div>` : '') +
        `<ul class="ia-verdict">${C.alertes.map(a => `<li class="${ton(a.ton)}"><b>${esc(a.module)}</b>${esc(a.texte)}</li>`).join('')}</ul>
        <div class="ia-tags" style="margin-top:10px">${P.lignes.map(l => { const x = C.lignes[l.isin] || {};
          return `<a class="tag" href="/action/${l.isin}">${esc(l.nom)}${x.seances != null ? ` · ${x.seances} séance${x.seances > 1 ? 's' : ''}` : ''}${x.risque ? ` · risque ${({LOW: 'faible', MODERATE: 'modéré', ELEVATED: 'élevé', MEDIUM: 'moyen', HIGH: 'élevé'})[x.risque]}` : ''}${x.groupe && x.groupe !== l.nom ? ` · groupe ${esc(x.groupe)}` : ''}</a>`; }).join('')}</div>
        <button class="btn btn-ghost btn-sm" type="button" style="margin-top:12px" data-ask="Explique-moi les risques croisés de mon portefeuille : ${esc(P.lignes.slice(0, 6).map(l => l.nom).join(', '))}">${icon.chat} En parler à l'assistant</button>`;
      anim.entree($$('#ctl li, #ctl .kcard'), {y: 10, stagger: .05});
    } catch (e) { el.innerHTML = `<span class="note">Contrôle croisé indisponible : ${esc(e.message || '')}</span>`; }
  }

  function donut(secteurs) {
    const E = Object.entries(secteurs).sort((a, b) => b[1] - a[1]);
    const R = 74, C = 2 * Math.PI * R; let off = 0;
    const arcs = E.map(([s, w], i) => { const l = w * C; const a = `<circle class="arc" cx="100" cy="100" r="${R}" fill="none" stroke="${COUL[i % COUL.length]}" stroke-width="22" stroke-dasharray="${Math.max(0, l - 2)} ${C}" stroke-dashoffset="${-off}" transform="rotate(-90 100 100)"><title>${esc(s)} : ${pct(w)}</title></circle>`; off += l; return a; });
    return {svg: `<svg class="donut" viewBox="0 0 200 200" role="img" aria-label="Répartition par secteur">${arcs.join('')}
      <text x="100" y="96" text-anchor="middle" font-size="30" font-weight="500" letter-spacing="-1">${E.length}</text><text x="100" y="118" text-anchor="middle" font-size="11" fill="#9b98a8" style="fill:#9b98a8">secteurs</text></svg>`,
      leg: E.map(([s, w], i) => `<div><i style="background:${COUL[i % COUL.length]}"></i><span>${esc(s)}</span><em class="num">${pct(w)}</em></div>`).join('')};
  }

  function resultat() {
    const P = S.pf, res = $('#pfRes');
    const maxW = Math.max(...P.lignes.map(l => l.poids)), maxRev = Math.max(...P.revenus.map(x => x.dividendes), 1);
    const D = donut(P.secteurs);
    res.innerHTML = `
      <div class="kpi-grid">
        <div class="kcard"><small>Investi</small><b class="num">${dt(P.investi)}</b><div class="note">reste ${dt(P.reste)}</div></div>
        <div class="kcard"><small>Rendement attendu</small><b class="num">${pct(P.rendement_attendu)}</b><div class="note">dont dividendes ${pct(P.dont_dividendes)}</div></div>
        <div class="kcard"><small>Risque (volatilité)</small><b class="num">${pct(P.risque)}</b><div class="note">${P.nb_actions} actions · profil ${esc(P.profil)}</div></div>
        <div class="kcard"><small>Dividendes ${P.revenus[0].exercice}</small><b class="num">${dt(P.revenus[0].dividendes)}</b><div class="note">versés en ${P.revenus[0].exercice + 1}</div></div>
      </div>
      <div class="pf-split">${D.svg}<div><span class="eyebrow">Diversification par secteur</span><div class="sect-leg" style="margin-top:14px">${D.leg}</div></div></div>
      <div><div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:baseline"><span class="eyebrow">Répartition et ordre d'achat</span><span class="note">« Retirer » une action que vous refusez, puis recalculer</span></div>
        <div class="alloc" style="margin-top:12px">${P.lignes.map(l => `<div class="al" data-nom="${esc(l.nom)}">
          <a href="/action/${l.isin}" title="${esc(l.secteur)} · fiche 360°">${esc(l.nom)}</a><span class="t"><span style="width:${l.poids / maxW * 100}%"></span></span>
          <em class="num">${pct(l.poids)}</em><em class="num inv">${l.actions.toLocaleString((window.IQ_LOC||'fr-FR'))} × ${fr(l.cours, 2)}</em>
          <button type="button" class="keep">Retirer</button></div>`).join('')}</div></div>
      <div class="llm-block" id="ctlBlock">
        <div class="hd"><span class="eyebrow">Contrôle croisé des modules</span><span class="note">Liquidité · Actionnariat · Contagion · Risque IA · Dividendes</span></div>
        <div id="ctl"><span class="note"><span class="ia-dots"><i></i><i></i><i></i></span> Les autres modules vérifient vos lignes…</span></div>
      </div>
      <div><span class="eyebrow">Dividendes prévus de ce portefeuille</span>
        <div class="rev">${P.revenus.map(x => `<div><b class="num">${dt(x.dividendes)}</b><span style="height:${Math.max(6, Math.round(x.dividendes / maxRev * 90))}px"></span>${x.exercice}</div>`).join('')}</div>
        <p class="note">Exercice ${P.revenus[0].exercice} = dividendes votés et versés au printemps ${P.revenus[0].exercice + 1}. Trajectoire centrale de chaque action.</p></div>
      <div class="llm-block">
        <div class="hd"><span class="eyebrow">Pourquoi ce portefeuille ?</span><button class="btn btn-ghost btn-sm" id="explBtn" type="button">${icon.chat} Expliquer avec le LLM</button></div>
        <div class="llm-text" id="explTxt"><span class="note">Le LLM explique la répartition à partir des chiffres ci-dessus et des bulletins du CMF. Chaque nombre qu'il écrit est vérifié.</span></div>
        <div id="explCtl"></div>
      </div>
      <div class="llm-block">
        <div class="hd"><span class="eyebrow">Veille des risques</span><button class="btn btn-ghost btn-sm" id="veilleBtn" type="button">Analyser les bulletins récents</button></div>
        <div id="veille" style="display:flex;flex-direction:column;gap:8px"><span class="note">Le RAG cherche, pour les principales actions, les événements des 18 derniers mois (augmentation de capital, report d'assemblée, réserves des commissaires aux comptes…). Une alerte n'est affichée que si la phrase citée existe et prouve l'événement.</span></div>
      </div>
      <div class="decide" id="decision">
        <span class="eyebrow">④ Votre décision</span>
        <h4>Investir ou pas : c'est vous qui choisissez.</h4>
        <p id="decRetire">Retirez d'abord les actions que vous refusez (secteur, conviction, boycott…). Le filtre charia automatique arrivera bientôt.</p>
        <button class="btn btn-ghost btn-sm" id="recalc" type="button" style="display:none;width:max-content">Recalculer sans les actions retirées</button>
        <ul class="check" id="check">
          <li><label><input type="checkbox"> Je comprends que les dividendes affichés sont des prévisions, pas des promesses.</label></li>
          <li><label><input type="checkbox"> Je peux laisser cet argent placé au moins ${P.revenus.length} an${P.revenus.length > 1 ? 's' : ''} sans en avoir besoin.</label></li>
          <li><label><input type="checkbox"> J'accepte qu'il puisse baisser d'environ ${pct(P.risque, 0)} sur une année difficile.</label></li>
        </ul>
        <div class="opts">
          <button class="btn btn-solid" id="oui" type="button" disabled>${icon.check} J'investis : télécharger l'ordre d'achat</button>
          <button class="btn btn-ghost" id="non" type="button">Je n'investis pas maintenant</button>
        </div>
        <div id="verdict"></div>
      </div>`;
    controle(P);
    $('#explBtn').addEventListener('click', expliquer);
    $('#veilleBtn').addEventListener('click', veille);
    $$('.al .keep').forEach(b => b.addEventListener('click', () => retirer(b.closest('.al'))));
    $('#recalc').addEventListener('click', recalculer);
    $$('#check input').forEach(c => c.addEventListener('change', () => { $('#oui').disabled = !$$('#check input').every(x => x.checked); etape(4); }));
    $('#oui').addEventListener('click', investir);
    $('#non').addEventListener('click', attendre);

    if (anim.actif) {
      const tl = G.timeline({defaults: {ease: 'power3.out'}});
      tl.from('#pfRes .kcard', {y: 20, autoAlpha: 0, duration: .6, stagger: .07, clearProps: 'transform,opacity,visibility'})
        .fromTo('#pfRes .arc', {strokeDasharray: (i, el) => `0 ${2 * Math.PI * 74}`}, {strokeDasharray: (i, el) => el.getAttribute('stroke-dasharray'), duration: 1, stagger: .08}, '-=.3')
        .from('.sect-leg div', {x: -10, autoAlpha: 0, duration: .4, stagger: .05, clearProps: 'transform,opacity,visibility'}, '<.2')
        .from('.al .t span', {width: 0, duration: .9, stagger: .04}, '-=.6')
        .from('.rev span', {scaleY: 0, duration: .8, stagger: .08, ease: 'back.out(1.6)'}, '-=.6')
        .from('#pfRes .llm-block, #decision', {y: 20, autoAlpha: 0, duration: .6, stagger: .1, clearProps: 'transform,opacity,visibility'}, '-=.5');
    }
  }

  /* ---------- ③ Comprendre : explication et veille ---------- */
  async function expliquer() {
    const box = $('#explTxt'), ctl = $('#explCtl'), btn = $('#explBtn'); btn.disabled = true;
    box.innerHTML = '<span class="cursor"></span>'; ctl.innerHTML = '';
    const t0 = performance.now(); let txt = '', src = [];
    try {
      const r = await post('/api/portefeuille/expliquer', {portefeuille: S.pf});
      if (!r.ok) { box.textContent = (await r.json()).detail; return; }
      await lireFlux(r, ev => {
        if (ev.type === 'sources') src = ev.sources;
        else if (ev.type === 'texte') { txt += ev.t; box.innerHTML = esc(txt).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>') + '<span class="cursor"></span>'; }
        else if (ev.type === 'controle') {
          box.innerHTML = esc(txt).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
          const ok = ev.fidelite >= .999;
          ctl.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">
            <span class="badge-ok ${ok ? '' : 'badge-ko'}">Chiffres vérifiés : ${Math.round(ev.fidelite * 100)} %${ev.non_verifies.length ? ' · non trouvés : ' + ev.non_verifies.join(', ') : ''}</span>
            <span class="note">${(performance.now() - t0) / 1000 | 0} s · sources : ${src.map(s => `[${s.n}] ${esc(s.societe)} ${s.date} p.${s.page}`).join(' · ') || 'aucune'}</span></div>`;
          anim.entree($$('#explCtl > div'));
        } else if (ev.type === 'erreur') box.textContent = 'Erreur : ' + ev.t;
      });
    } catch (e) { box.textContent = 'Le serveur ne répond pas.'; }
    finally { btn.disabled = false; }
  }
  async function veille() {
    const box = $('#veille'), btn = $('#veilleBtn'); btn.disabled = true;
    const noms = S.pf.lignes.slice(0, 6).map(l => l.nom);
    box.innerHTML = `<span class="note" id="veilleEtat">Analyse de ${noms.length} sociétés…</span>`;
    const cls = n => n === 'important' ? 'important' : n === 'à surveiller' ? 'surveiller' : n === 'rien de notable' ? 'rien' : 'autre';
    try {
      const r = await post('/api/portefeuille/veille', {societes: noms});
      if (!r.ok) { box.textContent = (await r.json()).detail; return; }
      let n = 0;
      await lireFlux(r, a => {
        n++; $('#veilleEtat').textContent = `${n} / ${noms.length} sociétés analysées`;
        const detail = a.niveau === 'non vérifié' ? `Le LLM a signalé « ${esc(a.evenement)} », mais la phrase citée ne le prouve pas : alerte écartée.` : (esc(a.resume) || '<span class="note">—</span>');
        box.insertAdjacentHTML('beforeend', `<div class="alerte"><div><b style="font-weight:500">${esc(a.societe)}</b><div class="niv ${cls(a.niveau)}">${esc(a.niveau)}</div></div>
          <div>${detail}${a.citation ? `<q style="display:block;color:var(--muted);font-style:italic;margin-top:6px">${esc(a.citation)}</q>` : ''}${a.sources && a.sources.length ? `<small>Preuve : bulletin du ${a.sources.map(s => `${s.date}, p.${s.page}`).join(' · ')}</small>` : ''}</div></div>`);
        anim.entree([box.lastElementChild], {y: 12});
      });
    } catch (e) { box.textContent = 'Le serveur ne répond pas.'; }
    finally { btn.disabled = false; }
  }

  /* ---------- ④ Décider ---------- */
  function retirer(ligne) {
    const nom = ligne.dataset.nom;
    if (S.retirees.has(nom)) S.retirees.delete(nom); else S.retirees.add(nom);
    ligne.classList.toggle('out', S.retirees.has(nom));
    $('.keep', ligne).textContent = S.retirees.has(nom) ? 'Garder' : 'Retirer';
    const n = S.retirees.size;
    $('#recalc').style.display = n ? '' : 'none';
    $('#recalc').textContent = `Recalculer sans ${n} action${n > 1 ? 's' : ''}`;
    $('#decRetire').textContent = n ? `Vous refusez : ${[...S.retirees].join(', ')}. Recalculez pour répartir leur part sur les autres actions.`
      : 'Retirez d\'abord les actions que vous refusez (secteur, conviction, boycott…). Le filtre charia automatique arrivera bientôt.';
    etape(4);
  }
  async function recalculer() {
    const avant = S.pf.revenus[0].dividendes, retirees = [...S.retirees];
    S.exclSoc = [...new Set([...S.exclSoc, ...retirees])];
    // Une action retirée ne doit plus être imposée par la sélection.
    const noms = new Map(S.M.actions.map(a => [a.nom, a.isin]));
    const sortir = retirees.map(n => noms.get(n)).filter(Boolean);
    if (sortir.length) panier.fixer(panier.liste().filter(i => !sortir.includes(i)));
    S.inclSoc = S.inclSoc.filter(n => !retirees.includes(n));
    compris(); await construire();
    if (S.pf) {
      const d = S.pf.revenus[0].dividendes - avant;
      $('#verdict').innerHTML = `<div class="verdict">Recalculé sans ${esc(retirees.join(', '))}. Dividendes ${S.pf.revenus[0].exercice} : ${dt(S.pf.revenus[0].dividendes)} (${d >= 0 ? '+' : ''}${dt(d)} par rapport à avant).</div>`;
      $('#decision').scrollIntoView({behavior: IQ.reduit ? 'auto' : 'smooth', block: 'center'});
    }
  }
  function investir() {
    const P = S.pf, lignes = P.lignes.filter(l => !S.retirees.has(l.nom));
    const csv = ['Société;ISIN;Secteur;Nombre d\'actions;Cours (DT);Montant (DT);Part;Dividende prévu (DT/action)']
      .concat(lignes.map(l => [l.nom, l.isin, l.secteur, l.actions, fr(l.cours, 2), l.investi, pct(l.poids), fr(l.dividende_prevu)].join(';')))
      .concat(['', `Total investi;;;;;${lignes.reduce((s, l) => s + l.investi, 0)};;`, `Profil;${P.profil}`, 'InvestIQ informe, il ne conseille pas. Ordre à transmettre à votre intermédiaire en bourse.']).join('\n');
    const url = URL.createObjectURL(new Blob(['﻿' + csv], {type: 'text/csv;charset=utf-8'}));
    const a = document.createElement('a'); a.href = url; a.download = `ordre_achat_investiq_${new Date().toISOString().slice(0, 10)}.csv`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    $('#verdict').innerHTML = `<div class="verdict ok">${icon.check.replace('<svg', '<svg width="16" height="16" style="vertical-align:-3px;color:var(--up)"')} Ordre d'achat téléchargé : ${lignes.length} actions pour ${dt(lignes.reduce((s, l) => s + l.investi, 0))}. Transmettez-le à votre intermédiaire en bourse ; InvestIQ ne passe aucun ordre à votre place.</div>`;
    anim.entree($$('#verdict > div'));
  }
  function attendre() {
    const P = S.pf;
    localStorage.setItem('iq-scenario', JSON.stringify({date: new Date().toISOString(), montant: P.montant, profil: P.profil, lignes: P.lignes.map(l => [l.nom, l.poids])}));
    $('#verdict').innerHTML = `<div class="verdict no">C'est une décision tout aussi valable. Ce scénario est gardé sur cet ordinateur : revenez quand vous voulez. En attendant, un placement sans risque rapporte environ ${pct(S.M.tmm)} par an (TMM).</div>`;
    anim.entree($$('#verdict > div'));
  }

  /* ---------- Démarrage ---------- */
  marche().then(M => {
    S.M = M; panierRendu(); anim.reveals();
    if (location.hash === '#decision') toast('Construisez d\'abord un portefeuille, puis décidez.');
  }).catch(() => { $('#pfRes').innerHTML = '<div class="empty" style="margin:auto"><b>Serveur injoignable</b>Lancez le serveur InvestIQ puis rechargez la page.</div>'; });
  $('#demande').addEventListener('focus', () => etape(1));
})();
