/* InvestIQ — page Dividendes : recherche, fiche action, prévision 1 à 5 ans, opportunités */
(() => {
  const {$, $$, fr, pct, esc, norm, icon, panier, toast, marche, recherche, htmlRecherche, anim, G} = IQ;
  const sigIcon = {favorable: icon.up, attention: icon.warn, negatif: icon.down, neutre: icon.flat};
  const sigLabel = {favorable: 'Signal favorable', attention: 'À surveiller', negatif: 'Signal défavorable', neutre: 'Signal neutre'};
  const S = {M: null, isin: null, horizon: 3, croissance: null, A: null, filtre: 'tout'};

  $('#search').innerHTML = htmlRecherche(innerWidth < 900 ? 'BNA, SFBT, Amen Bank…' : undefined);
  recherche($('#search .search'), isin => ouvrir(isin));
  anim.page();

  /* ---------- État vide : mode d'emploi + suggestions ---------- */
  function vide() {
    const M = S.M;
    const sugg = M ? M.actions.filter(a => a.signal === 'favorable').slice(0, 4) : [];
    $('#fiche').innerHTML = `<div class="fiche-empty">
      <div class="panel"><span class="eyebrow">Comment lire une fiche</span>
        <ol class="howto">
          <li><span><b style="font-weight:500;color:var(--hi)">Le passé, prouvé.</b> Chaque dividende voté depuis 2016 est lu dans les bulletins du CMF, avec la phrase et la page.</span></li>
          <li><span><b style="font-weight:500;color:var(--hi)">La prévision, avec sa marge.</b> Le modèle prévoit l'an prochain ; au-delà, la prévision s'enchaîne et la fourchette s'élargit.</span></li>
          <li><span><b style="font-weight:500;color:var(--hi)">Un scénario à vous.</b> Changez la croissance du bénéfice et voyez le dividende réagir.</span></li>
          <li><span><b style="font-weight:500;color:var(--hi)">Vers le portefeuille.</b> Ajoutez l'action à votre sélection, puis répartissez votre montant.</span></li>
        </ol></div>
      <div class="panel"><span class="eyebrow">Suggestions : signal favorable</span>
        <div style="display:flex;flex-direction:column;gap:8px;margin-top:16px">${sugg.map(a => `
          <button class="src" style="text-align:left;cursor:pointer" data-isin="${a.isin}"><div class="y"><span>${esc(a.nom)}</span><span class="num up">${pct(a.rendement)}</span></div>
          <div class="ref">${fr(a.dernier_dividende)} → ${fr(a.dividende_prevu)} DT prévu · ${esc(a.signal_texte)}</div></button>`).join('') || '<p class="note">Chargement…</p>'}</div>
        <p class="note" style="margin-top:12px">Rendement prévu au-dessus du TMM, tendance stable ou en hausse, action assez échangée. Une information, pas un conseil.</p></div>
    </div>`;
    $$('#fiche [data-isin]').forEach(b => b.addEventListener('click', () => ouvrir(b.dataset.isin)));
    anim.entree($$('#fiche .panel'), {y: 24, stagger: .1});
  }

  /* ---------- Fiche action ---------- */
  async function ouvrir(isin, opts = {}) {
    S.isin = isin; if (!opts.garder) S.croissance = null;
    history.replaceState(null, '', `/dividendes?isin=${encodeURIComponent(isin)}`);
    const fiche = $('#fiche'); fiche.classList.add('skeleton');
    if (!opts.sansScroll) $('#action').scrollIntoView({behavior: IQ.reduit ? 'auto' : 'smooth'});
    const p = new URLSearchParams({horizon: S.horizon}); if (S.croissance != null) p.set('croissance', S.croissance);
    const r = await fetch(`/api/action/${isin}?${p}`);
    fiche.classList.remove('skeleton');
    if (!r.ok) { fiche.innerHTML = `<div class="panel empty"><b>Pas de prévision</b>${esc((await r.json()).detail)}</div>`; return; }
    S.A = await r.json(); rendre(!opts.garder);
  }

  function rendre(animer) {
    const A = S.A, f = A.previsions, M = S.M, dans = panier.contient(A.isin);
    const questionDiv = `Quel dividende ${A.nom} a-t-elle distribué au titre de l'exercice ${M.dernier_exercice}, et quand a-t-il été mis en paiement ?`;
    const crois = A.hypotheses.croissance_benefice ?? 0;
    $('#fiche').innerHTML = `
      <div class="fiche-head">
        <div><h3>${esc(A.nom)}</h3><div class="isin">${A.isin} · BVMT</div></div>
        <div class="kpis">
          <div class="kpi"><small>Dernier cours</small><b class="num">${fr(A.cours, 2)} DT</b>${A.variation_cours_annee != null ? `<span class="d ${A.variation_cours_annee >= 0 ? 'up' : 'down'}">${A.variation_cours_annee >= 0 ? '+' : ''}${pct(A.variation_cours_annee)} en 2025</span>` : ''}</div>
          <div class="kpi"><small>Dividende voté ${M.dernier_exercice}</small><b class="num">${fr(A.dernier_dividende)} DT</b></div>
          <div class="kpi"><small>Liquidité</small><b class="num">${A.liquidite ?? '—'}<span style="font-size:13px;color:var(--muted)">/100</span></b><span class="d" style="color:var(--muted)">${A.liquidite_niveau}</span></div>
        </div>
      </div>
      <div class="grid-fiche">
        <div class="panel chart-card">
          <div class="chart-top">
            <div><h4>Dividende par action : voté puis prévu</h4><p>Ligne pleine : votes des assemblées · pointillés : prévision · zone : 8 cas sur 10</p></div>
            <div class="seg" id="horizon" aria-label="Horizon de prévision">${[1, 2, 3, 4, 5].map(h => `<button data-h="${h}" class="${h === S.horizon ? 'on' : ''}">${h} an${h > 1 ? 's' : ''}</button>`).join('')}</div>
          </div>
          <div class="chart" id="chart"></div>
          <div class="legend"><span><i></i>Dividende voté</span><span><i class="f"></i>Prévision centrale</span><span><i class="b"></i>Fourchette probable</span></div>
          <div class="scenario">
            <label for="crois">Scénario : croissance du bénéfice par an</label>
            <input type="range" id="crois" min="-60" max="60" step="1" value="${Math.round(crois * 100)}" aria-describedby="croisOut">
            <output id="croisOut" class="num">${crois >= 0 ? '+' : ''}${Math.round(crois * 100)} %</output>
            <button class="btn btn-ghost btn-sm" id="croisReset" ${S.croissance == null ? 'disabled' : ''}>Réinitialiser</button>
          </div>
          <table class="prev-table num">
            <thead><tr><th>Exercice (voté l'année suivante)</th><th>Tendance</th><th>Prévu</th><th>Fourchette</th><th class="c-r">Rendement</th></tr></thead>
            <tbody>${f.map(p => `<tr><td>${p.exercice}</td><td><span class="pill ${p.classe}">${p.classe} · ${Math.round(p.confiance * 100)} %</span></td><td>${fr(p.central)} DT</td><td style="color:var(--muted)">${fr(p.bas)} – ${fr(p.haut)}</td><td class="c-r">${pct(p.rendement)}</td></tr>`).join('')}</tbody>
          </table>
        </div>
        <div class="panel signal-card">
          <div class="sig ${A.signal}"><span class="dot">${sigIcon[A.signal]}</span><div><small>Lecture InvestIQ pour ${f[0].exercice}</small><b>${sigLabel[A.signal]}</b></div></div>
          <div><div class="big num"><span id="rendBig">${pct(A.rendement)}</span><small>rendement prévu</small></div><p class="note" style="margin-top:8px">${esc(A.signal_texte)} · TMM ${pct(M.tmm)}</p></div>
          <div><div style="display:flex;justify-content:space-between;font-size:12.5px;color:var(--muted);margin-bottom:6px"><span>Confiance du modèle (${f[0].exercice})</span><span class="num">${Math.round(A.confiance * 100)} %</span></div><div class="meter"><span id="meter" style="width:${Math.round(A.confiance * 100)}%"></span></div></div>
          <div><span class="eyebrow">Pourquoi</span><ul class="why" style="margin-top:12px">${A.explications.map(t => `<li><span>${esc(t)}</span></li>`).join('')}</ul></div>
          <div class="actions-row">
            <button class="btn ${dans ? 'btn-ghost' : 'btn-solid'} btn-sm" id="addPf">${dans ? icon.check + ' Dans ma sélection' : icon.plus + ' Ajouter au portefeuille'}</button>
            <a class="btn btn-ghost btn-sm" id="askAbout" href="/?chat=1&q=${encodeURIComponent(questionDiv)}" data-ask="${esc(questionDiv)}">${icon.chat} Demander à l'assistant</a>
          </div>
          ${panier.liste().length ? `<a class="note" href="/portefeuille" style="color:var(--accent2)">Votre sélection compte ${panier.liste().length} action${panier.liste().length > 1 ? 's' : ''} → construire le portefeuille</a>` : ''}
          <p class="note">Information, pas un conseil. Comptes ${M.exercice_prevu} supposés « comme ${M.dernier_exercice} »${A.hypotheses.comptes_disponibles ? '' : ' (non publiés pour cette société)'}.</p>
        </div>
      </div>
      <div class="panel sources">
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;align-items:baseline"><span class="eyebrow">Dividendes votés, lus dans les bulletins</span><span class="note">OCR, TATR puis RAG + LLM, vérifiés par des règles</span></div>
        <div class="src-list">${A.historique.slice().reverse().map(h => `<div class="src"><div class="y"><span>Exercice ${h.exercice}</span><span class="num">${fr(h.dpa)} DT</span></div>${h.citation ? `<q>${esc(h.citation)}</q>` : ''}<div class="ref">Confiance ${esc(h.confiance)}${h.paiement ? ' · paiement ' + esc(h.paiement) : ''}${h.bulletin ? ' · réf. ' + esc(h.bulletin) + (h.page ? ' p.' + h.page : '') : ''}</div></div>`).join('')}</div>
      </div>`;
    dessiner(animer);
    $$('#horizon button').forEach(b => b.addEventListener('click', () => { S.horizon = +b.dataset.h; ouvrir(S.isin, {garder: true, sansScroll: true}); }));
    const sl = $('#crois'), out = $('#croisOut');
    const majSl = () => { sl.style.setProperty('--p', ((+sl.value + 60) / 120 * 100) + '%'); out.textContent = (sl.value >= 0 ? '+' : '') + sl.value + ' %'; };
    majSl(); sl.addEventListener('input', majSl);
    sl.addEventListener('change', () => { S.croissance = sl.value / 100; ouvrir(S.isin, {garder: true, sansScroll: true}); });
    $('#croisReset').addEventListener('click', () => { S.croissance = null; ouvrir(S.isin, {garder: true, sansScroll: true}); });
    $('#addPf').addEventListener('click', () => { panier.basculer(A.isin, A.nom); rendre(false); });
    if (animer && anim.actif) {
      G.timeline({defaults: {ease: 'power3.out'}})
        .from('.fiche-head > *', {y: 24, autoAlpha: 0, duration: .7, stagger: .08, clearProps: 'transform,opacity,visibility'})
        .from('.grid-fiche > .panel', {y: 30, autoAlpha: 0, duration: .8, stagger: .1, clearProps: 'transform,opacity,visibility'}, '-=.45')
        .from('#meter', {width: 0, duration: 1}, '-=.5')
        .from('.why li', {x: -12, autoAlpha: 0, duration: .5, stagger: .05, clearProps: 'transform,opacity,visibility'}, '-=.8')
        .from('.sources .src', {y: 16, autoAlpha: 0, duration: .5, stagger: .03, clearProps: 'transform,opacity,visibility'}, '-=.5');
    }
  }

  function dessiner(animer) {
    const A = S.A, el = $('#chart'); if (!el) return;
    const W = el.clientWidth || 700, H = el.clientHeight || 320, pad = {l: 44, r: 16, t: 16, b: 30};
    const hist = A.historique.filter(h => h.dpa != null), prev = A.previsions;
    const xs = [...hist.map(h => h.exercice), ...prev.map(p => p.exercice)];
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const ymax = Math.max(...hist.map(h => h.dpa), ...prev.map(p => p.haut), 0.001) * 1.1;
    const X = v => pad.l + (x1 === x0 ? .5 : (v - x0) / (x1 - x0)) * (W - pad.l - pad.r);
    const Y = v => H - pad.b - (v / ymax) * (H - pad.t - pad.b);
    const last = hist[hist.length - 1];
    const grid = [...Array(5)].map((_, i) => ymax / 4 * i);
    const band = last ? [[last.exercice, last.dpa, last.dpa], ...prev.map(p => [p.exercice, p.bas, p.haut])] : prev.map(p => [p.exercice, p.bas, p.haut]);
    const area = band.map(b => `${X(b[0])},${Y(b[2])}`).join(' ') + ' ' + band.slice().reverse().map(b => `${X(b[0])},${Y(b[1])}`).join(' ');
    const lineH = hist.map((h, i) => `${i ? 'L' : 'M'}${X(h.exercice)},${Y(h.dpa)}`).join('');
    const lineP = (last ? `M${X(last.exercice)},${Y(last.dpa)}` : '') + prev.map((p, i) => `${(!last && !i) ? 'M' : 'L'}${X(p.exercice)},${Y(p.central)}`).join('');
    const sep = last ? X(last.exercice + .5) : null;
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Dividendes votés et prévisions de ${esc(A.nom)}">
      <defs><linearGradient id="gb" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#8b6cff" stop-opacity=".38"/><stop offset="1" stop-color="#8b6cff" stop-opacity=".06"/></linearGradient></defs>
      ${grid.map(g => `<line x1="${pad.l}" x2="${W - pad.r}" y1="${Y(g)}" y2="${Y(g)}" style="stroke:rgba(var(--ink),.07)"/><text x="${pad.l - 8}" y="${Y(g) + 4}" fill="#6d6a7a" font-size="11" text-anchor="end">${fr(g, g < 1 ? 2 : 1)}</text>`).join('')}
      ${sep ? `<rect x="${sep}" y="${pad.t}" width="${W - pad.r - sep}" height="${H - pad.t - pad.b}" fill="rgba(139,108,255,.04)"/><text x="${sep + 8}" y="${pad.t + 12}" fill="#b9a6ff" font-size="11" letter-spacing="1.5">PRÉVISION</text>` : ''}
      <polygon id="cBand" points="${area}" fill="url(#gb)"/>
      <path id="cHist" d="${lineH}" fill="none" stroke="#f4f2fa" stroke-width="2.2" stroke-linejoin="round"/>
      <path id="cPrev" d="${lineP}" fill="none" stroke="#b9a6ff" stroke-width="2.2" stroke-dasharray="6 5" stroke-linejoin="round"/>
      ${hist.map(h => `<circle class="cH" cx="${X(h.exercice)}" cy="${Y(h.dpa)}" r="3.5" fill="#07060b" stroke="#f4f2fa" stroke-width="2"><title>${h.exercice} : ${fr(h.dpa)} DT voté</title></circle>`).join('')}
      ${prev.map(p => `<circle class="cP" cx="${X(p.exercice)}" cy="${Y(p.central)}" r="4.5" fill="#8b6cff" stroke="#07060b" stroke-width="2"><title>${p.exercice} : ${fr(p.central)} DT prévu (${fr(p.bas)} – ${fr(p.haut)})</title></circle>`).join('')}
      ${xs.filter((v, i, a) => a.indexOf(v) === i).map(v => `<text x="${X(v)}" y="${H - 8}" fill="#6d6a7a" font-size="11" text-anchor="middle">${v}</text>`).join('')}
    </svg>`;
    if (!animer || !anim.actif) return;
    // L'historique se trace, puis la prévision et sa fourchette apparaissent.
    const h = $('#cHist'), L = h.getTotalLength();
    G.timeline({defaults: {ease: 'power2.out'}})
      .fromTo(h, {strokeDasharray: L, strokeDashoffset: L}, {strokeDashoffset: 0, duration: 1.1, clearProps: 'strokeDasharray,strokeDashoffset'})
      .from('#chart .cH', {scale: 0, transformOrigin: 'center', duration: .3, stagger: .04}, '<.2')
      .from('#cBand', {autoAlpha: 0, scaleY: .2, transformOrigin: '50% 50%', duration: .7}, '-=.2')
      .from('#cPrev', {autoAlpha: 0, duration: .5}, '<')
      .from('#chart .cP', {scale: 0, transformOrigin: 'center', duration: .35, stagger: .08, ease: 'back.out(2)'}, '<.1');
  }
  let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => S.A && dessiner(false), 150); });

  /* ---------- Opportunités ---------- */
  function lignes() {
    const M = S.M, f = S.filtre;
    let L = M.actions;
    if (f === 'favorable') L = L.filter(a => a.signal === 'favorable');
    if (f === 'hausse') L = L.filter(a => a.tendance === 'hausse');
    if (f === 'liquide') L = L.filter(a => (a.liquidite ?? 0) >= 60);
    const maxR = Math.max(...M.actions.map(a => a.rendement || 0), M.tmm * 1.5);
    $('#oppCount').textContent = `${L.length} action${L.length > 1 ? 's' : ''} · ${M.nb_favorables} signaux favorables`;
    $('#rows').innerHTML = `<div class="row head"><span>Société</span><span>Dividende ${M.dernier_exercice} → ${M.exercice_prevu}</span><span class="c-tend">Tendance</span><span class="c-bar">Rendement prévu vs TMM</span><span class="c-liq">Liquidité</span><span>Signal</span></div>` +
      L.map(a => {
        const liq = Math.round((a.liquidite ?? 0) / 20);
        return `<button class="row" data-isin="${a.isin}">
          <span class="nm">${esc(a.nom)}</span>
          <span class="num">${fr(a.dernier_dividende)} <span class="arrow">→</span> <b style="font-weight:500">${fr(a.dividende_prevu)}</b> DT</span>
          <span class="c-tend"><span class="pill ${a.tendance}">${a.tendance}</span></span>
          <span class="c-bar bar-wrap"><span class="bar"><span class="fill" style="width:${Math.min(100, (a.rendement || 0) / maxR * 100)}%"></span><i class="tmm" style="left:${M.tmm / maxR * 100}%"></i></span><span class="num" style="font-size:13px">${pct(a.rendement)}</span></span>
          <span class="c-liq liq" aria-label="Liquidité ${a.liquidite}/100">${[0, 1, 2, 3, 4].map(k => `<i class="${k < liq ? 'on' : ''}"></i>`).join('')}</span>
          <span class="sigtxt ${a.signal}"><i></i>${esc(a.signal_texte)}</span>
        </button>`;
      }).join('');
    $$('#rows button.row').forEach(b => b.addEventListener('click', () => ouvrir(b.dataset.isin)));
    if (anim.actif) G.from('#rows .bar .fill', {width: 0, duration: .9, ease: 'power3.out', stagger: .015});
  }
  $$('#filters button').forEach(b => b.addEventListener('click', () => {
    $$('#filters button').forEach(x => x.classList.toggle('on', x === b)); S.filtre = b.dataset.f; lignes();
  }));

  marche().then(M => {
    S.M = M;
    $('#oppSub').innerHTML = `Rendement prévu = dividende prévu pour l'exercice ${M.exercice_prevu} (voté en ${M.exercice_prevu + 1}) ÷ dernier cours (${M.date_cours}). La ligne blanche marque le TMM (${pct(M.tmm)}) : ce que rapporte un placement sans risque.`;
    lignes();
    const isin = new URLSearchParams(location.search).get('isin');
    if (isin) ouvrir(isin, {sansScroll: true}); else vide();
    anim.reveals();
  }).catch(() => {
    $('#fiche').innerHTML = '';
    $('#rows').innerHTML = '<div class="empty"><b>Serveur injoignable</b>Lancez le serveur InvestIQ puis rechargez la page.</div>';
  });
  document.addEventListener('iq:panier', () => {});
})();
