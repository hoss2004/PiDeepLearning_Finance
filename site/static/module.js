/* InvestIQ — page d'un module (modèle commun aux modules en développement) */
(() => {
  const {$, $$, esc, pct, MODULES, lienModule, marche, anim, G} = IQ;
  const n = Math.min(9, Math.max(1, +(location.pathname.match(/\/module\/(\d+)/) || [])[1] || 1));
  const m = MODULES[n - 1], prev = MODULES[n - 2], next = MODULES[n];
  document.title = `Module ${n} · ${m.titre} — InvestIQ`;
  const avance = {ok: 100, part: 45, dev: 12}[m.etat];
  const etat = m.etat === 'ok' ? 'En ligne' : m.etat === 'part' ? 'En partie en ligne' : 'En développement';

  /* Aperçus propres à certains modules */
  const apercu = {
    2: `<div class="panel" style="padding:24px" data-reveal><span class="eyebrow">Aperçu en direct · score de liquidité 2025</span>
         <p class="note" style="margin-top:10px">Rang de la part des séances où l'action a été échangée et des capitaux moyens. Déjà utilisé pour filtrer le portefeuille.</p>
         <div class="liq-list" id="liqList"><span class="note">Chargement…</span></div></div>`,
    8: `<div class="panel" style="padding:24px" data-reveal><span class="eyebrow">Aperçu de la méthode · filtre charia</span>
         <ul class="why" style="margin-top:16px">
           <li><span><b style="font-weight:500;color:#fff">Activité</b> : banques et assurances classiques, alcool, tabac, jeux exclus.</span></li>
           <li><span><b style="font-weight:500;color:#fff">Dette</b> / capitalisation boursière &lt; 30 % (norme AAOIFI), à partir des bilans lus par TATR.</span></li>
           <li><span><b style="font-weight:500;color:#fff">Liquidités</b> / capitalisation boursière &lt; 30 %.</span></li>
           <li><span><b style="font-weight:500;color:#fff">Purification</b> : part du dividende prévu (module 6) issue de revenus non conformes, à donner.</span></li>
         </ul>
         <p class="note" style="margin-top:14px">En attendant, la page Portefeuille vous laisse retirer vous-même les actions que vous refusez, puis recalculer.</p></div>`,
  };

  $('#mod').innerHTML = `
    <div class="page-head">
      <div class="glow"></div>
      <div class="wrap mod-hero">
        <div>
          <div class="crumbs" data-in><a href="/">Accueil</a><span>/</span><a href="/#plateforme">Modules</a><span>/</span><span>${esc(m.pilier)}</span></div>
          <div style="margin-top:22px" data-in><span class="mod-tag ${m.etat === 'dev' ? 'dev' : ''}"><b>M${n}</b>${etat}</span></div>
          <h1 data-in>${esc(m.titre)}</h1>
          <p class="lede" data-in>${esc(m.objectif)}</p>
          ${m.lien ? `<div data-in style="margin-top:26px"><a class="btn btn-solid btn-lg" href="${m.lien}">Ouvrir la partie en ligne</a></div>` : ''}
        </div>
        <div class="mod-num" aria-hidden="true">${n}</div>
      </div>
    </div>
    <section style="padding-top:10px">
      <div class="wrap">
        <div class="panel" style="padding:22px 24px;display:grid;grid-template-columns:1fr auto;gap:18px;align-items:center" data-reveal>
          <div><span class="eyebrow">Avancement</span><div class="progress" style="margin-top:12px"><span id="prog" style="width:${avance}%"></span></div></div>
          <span class="status ${m.etat === 'ok' ? 'ok' : m.etat === 'part' ? 'part' : ''}" style="font-size:13px"><i></i>${esc(m.etat_txt)}</span>
        </div>
        <div class="mod-grid">
          <div class="panel" data-reveal><span class="eyebrow">Modèles prévus</span><ul>${m.modeles.map(x => `<li><span>${esc(x)}</span></li>`).join('')}</ul></div>
          <div class="panel" data-reveal><span class="eyebrow">Ce qu'il vous apportera</span><ul>${m.apporte.map(x => `<li><span>${esc(x)}</span></li>`).join('')}</ul></div>
          <div class="panel" data-reveal><span class="eyebrow">Relié à</span>
            <p style="color:var(--fg2);font-size:14px">${m.deja ? esc(m.deja) : 'Ce module est en cours de construction. Sa page est prête : elle s\'allumera dès que le modèle sera branché.'}</p>
            ${m.nourrit.length ? `<div class="chips" style="margin-top:4px">${m.nourrit.map(k => `<a class="chip" href="${lienModule(MODULES[k - 1])}">nourrit M${k} · ${esc(MODULES[k - 1].court)}</a>`).join('')}</div>` : ''}</div>
        </div>
        ${apercu[n] ? `<div style="margin-top:14px">${apercu[n]}</div>` : ''}
        <div class="mod-nav">
          ${prev ? `<a href="${lienModule(prev)}"><small>← Module ${prev.n}</small><b style="font-weight:500">${esc(prev.titre)}</b></a>` : '<span></span>'}
          ${next ? `<a class="next" href="${lienModule(next)}"><small>Module ${next.n} →</small><b style="font-weight:500">${esc(next.titre)}</b></a>` : ''}
        </div>
        <div style="margin-top:60px"><span class="eyebrow">Les neuf modules</span>
          <div class="allmods">${MODULES.map(x => `<a href="${lienModule(x)}" class="${x.n === n ? 'cur' : ''}"><span class="status ${x.etat === 'ok' ? 'ok' : x.etat === 'part' ? 'part' : ''}"><i></i>Module ${x.n} · ${esc(x.etat_txt)}</span><b>${esc(x.titre)}</b></a>`).join('')}</div></div>
      </div>
    </section>`;

  if (n === 2) marche().then(M => {
    const L = M.actions.filter(a => a.liquidite != null).sort((a, b) => b.liquidite - a.liquidite);
    const ligne = a => `<div><span>${esc(a.nom)}</span><span class="meter"><span style="width:${a.liquidite}%;background:${a.liquidite >= 70 ? 'var(--up)' : a.liquidite >= 40 ? 'var(--accent2)' : 'var(--warn)'}"></span></span><span class="num note" style="text-align:right">${a.liquidite}</span></div>`;
    $('#liqList').innerHTML = `<p class="note" style="margin:14px 0 4px">Les plus échangées</p>${L.slice(0, 5).map(ligne).join('')}<p class="note" style="margin:14px 0 4px">Les moins échangées</p>${L.slice(-4).map(ligne).join('')}`;
    if (anim.actif) G.from('#liqList .meter > span', {width: 0, duration: 1, ease: 'power3.out', stagger: .05});
  }).catch(() => { $('#liqList').innerHTML = '<span class="note">Serveur injoignable.</span>'; });

  anim.page(); anim.reveals();
  if (anim.actif) {
    G.from('.mod-num', {yPercent: 30, autoAlpha: 0, rotation: -6, duration: 1.4, ease: 'expo.out', delay: .2});
    G.from('#prog', {width: 0, duration: 1.4, ease: 'power3.out', delay: .5});
  }
})();
