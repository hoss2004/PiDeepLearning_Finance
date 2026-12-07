/* InvestIQ — fiche 360° : une action vue par tous les modules à la fois */
(() => {
  const {$, $$, fr, pct, esc, icon, panier, toast, post, anim, G} = IQ;
  const isin = decodeURIComponent(location.pathname.split('/').pop()).toUpperCase();
  const signe = (v, d = 1) => v == null ? '—' : (v > 0 ? '+' : '') + fr(v, d) + ' %';
  const ton = t => ({pos: 'up', neg: 'down', neu: 'warn'}[t] || 'warn');
  const niveau = n => ({LOW: 'Faible', MODERATE: 'Modéré', ELEVATED: 'Élevé', MEDIUM: 'Moyen', HIGH: 'Élevé'}[n] || n || '—');
  let F = null;
  anim.page();

  const demander = q => IQ.chat ? IQ.chat.demander(q) : setTimeout(() => demander(q), 200);
  document.addEventListener('click', e => {
    const b = e.target.closest('[data-q]'); if (b) { e.preventDefault(); demander(b.dataset.q); }
  });
  $('#fxAsk').addEventListener('click', () => IQ.chat && IQ.chat.ouvrir());

  /* ---------- En-tête ---------- */
  function entete(f) {
    document.title = `${f.nom} — fiche 360° · InvestIQ`;
    $('#fxNom').innerHTML = esc(f.nom);
    const o = f.actionnariat || {}, g = o.groupe || {};
    $('#fxId').innerHTML = [f.mnemo && `<span class="tag">${esc(f.mnemo)}</span>`, `<span class="tag">${esc(f.isin)}</span>`,
      o.secteur && `<span class="tag">${esc(o.secteur)}</span>`,
      g.tete && g.tete_id !== f.isin && `<span class="tag">Groupe ${esc(g.tete)}</span>`,
      g.membres > 1 && `<span class="tag">${g.membres} entités dans le groupe</span>`].filter(Boolean).join('');
    const tous = [['dividende', 'Dividendes'], ['marche', 'Marché'], ['liquidite', 'Liquidité'], ['risque', 'Risque IA'], ['actionnariat', 'Actionnariat']];
    $('#fxMods').innerHTML = tous.map(([k, t]) => `<span class="${f[k] || (k === 'risque' && f.risque_disponible) ? 'on' : ''}" data-m="${k}">${t}</span>`).join('') +
      '<span class="on">Assistant</span>';
    const mk = f.marche || {};
    $('#fxPrix').textContent = mk.dernier != null ? `${fr(mk.dernier, mk.dernier >= 1000 ? 2 : 3)} DT` : '—';
    $('#fxVar').innerHTML = mk.variation_an != null ? `<span class="${mk.variation_an >= 0 ? 'up' : 'down'}">${signe(mk.variation_an * 100)}</span> <span class="note">sur un an</span>` : '';
    $('#fxDate').textContent = mk.date ? `Dernière séance : ${mk.date}` : '';
    const dans = panier.contient(f.isin);
    $('#fxActions').innerHTML = `<button class="btn btn-solid btn-sm" type="button" data-q="Parle-moi de ${esc(f.nom)}">${icon.chat} Analyse par l'assistant</button>
      <button class="btn btn-ghost btn-sm" type="button" id="fxAdd">${dans ? icon.check + ' Dans ma sélection' : icon.plus + ' Ajouter au portefeuille'}</button>`;
    $('#fxAdd').addEventListener('click', () => { panier.basculer(f.isin, f.nom); entete(f); });
    $('#fxAskT').textContent = `Posez une question sur ${f.nom} : dividende, risque, actionnaires, contagion…`;
    if (f.mnemo) $('#lnMarche').href = `/marche?mnemo=${encodeURIComponent(f.mnemo)}`;
    $('#lnDiv').href = `/dividendes?isin=${encodeURIComponent(f.isin)}`;
    $('#lnOwn').href = `/actionnariat?id=${encodeURIComponent(f.isin)}`;
    IQ.chat?.sujet(f.isin, f.nom);
  }

  function verdict(v) {
    $('#fxVerdict').innerHTML = v.length ? v.map(x => `<div class="fx-v ${ton(x.ton)}"><small>${esc(x.module)}</small>${esc(x.texte)}</div>`).join('')
      : '<p class="note">Aucun module ne couvre encore cette action.</p>';
    anim.entree($$('#fxVerdict .fx-v'), {y: 16, stagger: .06});
  }

  /* ---------- Cours ---------- */
  async function graphique(f) {
    const el = $('#fxChart');
    if (!f.mnemo || !window.LightweightCharts) { el.innerHTML = '<p class="note">Pas de cours disponible.</p>'; return; }
    try {
      const r = await fetch(`/api/marche/action/${encodeURIComponent(f.mnemo)}`); if (!r.ok) throw 0;
      const D = await r.json(), LW = LightweightCharts;
      const ch = LW.createChart(el, {autoSize: true, layout: {background: {type: 'solid', color: 'transparent'}, textColor: '#9b98a8', fontFamily: 'Inter, system-ui, sans-serif', fontSize: 11},
        grid: {vertLines: {visible: false}, horzLines: {color: 'rgba(255,255,255,.05)'}}, rightPriceScale: {borderVisible: false}, timeScale: {borderVisible: false},
        crosshair: {mode: 1}});
      if (D.bougies && D.bougies.length > 30) {
        const s = ch.addCandlestickSeries({upColor: '#3ecf8e', downColor: '#ff6b5e', borderVisible: false, wickUpColor: '#3ecf8e', wickDownColor: '#ff6b5e'});
        s.setData(D.bougies.slice(-260));
        const v = ch.addHistogramSeries({priceScaleId: 'v', priceFormat: {type: 'volume'}, lastValueVisible: false, priceLineVisible: false});
        ch.priceScale('v').applyOptions({scaleMargins: {top: .82, bottom: 0}});
        v.setData(D.bougies.slice(-260).map(b => ({time: b.time, value: b.volume || 0, color: b.close >= b.open ? 'rgba(62,207,142,.35)' : 'rgba(255,107,94,.35)'})));
      } else {
        const s = ch.addAreaSeries({lineColor: '#b9a6ff', topColor: 'rgba(139,108,255,.35)', bottomColor: 'rgba(139,108,255,0)', lineWidth: 2});
        s.setData(D.clotures.slice(-260));
      }
      ch.timeScale().fitContent();
    } catch (_) { el.innerHTML = '<p class="note">Graphique indisponible.</p>'; }
  }

  /* ---------- Dividende ---------- */
  function dividende(d) {
    const c = $('#cDiv'), h3 = $('h3', c).outerHTML;
    if (!d) { c.innerHTML = h3 + '<p class="note" style="margin-top:12px">Pas de prévision : aucun dividende récent pour cette société.</p>'; return; }
    const hist = (d.historique || []).slice(-4), prev = d.previsions || [];
    const max = Math.max(...hist.map(x => x.dpa || 0), ...prev.map(x => x.haut || x.central || 0), .001);
    const barre = (val, lab, cls = '', bas, haut) => `<div><b>${fr(val)}</b><i class="${cls}" style="height:${Math.max(4, val / max * 100)}%">${haut != null ? `<em style="bottom:${(bas / val) * 100 - 100}%;top:${100 - (haut / val) * 100}%"></em>` : ''}</i><span>${lab}</span></div>`;
    c.innerHTML = h3 + `<div class="kpis" style="margin-top:12px">
        <div class="kpi"><small>Prévu (${prev[0] ? prev[0].exercice : ''})</small><b class="num">${fr(d.dividende_prevu)} DT</b></div>
        <div class="kpi"><small>Rendement</small><b class="num ${d.rendement >= .075 ? 'up' : ''}">${pct(d.rendement)}</b></div>
        <div class="kpi"><small>Tendance</small><b><span class="pill ${esc(d.tendance)}">${esc(d.tendance)}</span></b></div>
        <div class="kpi"><small>Confiance</small><b class="num">${pct(d.confiance, 0)}</b></div></div>
      <div class="fx-bars">${hist.map(x => barre(x.dpa, x.exercice)).join('')}${prev.map(p => barre(p.central, p.exercice, 'prev')).join('')}</div>
      <p class="note" style="margin-top:8px">Gris : dividendes votés (bulletins CMF). Violet : prévision du modèle. TMM : 7,5 %.</p>
      <button class="ask" type="button" data-q="Pourquoi le dividende de ${esc(F.nom)} devrait-il évoluer ainsi ?">Demander pourquoi →</button>`;
    if (anim.actif) G.from($$('.fx-bars i', c), {scaleY: 0, transformOrigin: 'bottom', duration: .9, stagger: .06, ease: 'power3.out', clearProps: 'transform',
      scrollTrigger: {trigger: c, start: 'top 85%', once: true}});
  }

  /* ---------- Liquidité (curseur de montant -> moteur de liquidité) ---------- */
  const PALIERS = [5e3, 10e3, 20e3, 50e3, 100e3, 200e3, 500e3, 1e6];
  function liquidite(l) {
    const c = $('#cLiq'), h3 = $('h3', c).outerHTML;
    if (!l) { c.innerHTML = h3 + '<p class="note" style="margin-top:12px">Pas de prévision de liquidité pour cette action.</p>'; return; }
    c.innerHTML = h3 + `<div class="fx-slider"><span>Montant</span><input type="range" min="0" max="${PALIERS.length - 1}" step="1" value="3" id="liqR" aria-label="Montant à revendre"><b class="num" id="liqM" style="color:var(--hi);min-width:90px;text-align:right"></b></div>
      <div class="big"><span id="liqS">—</span> <small class="note">séances en général</small></div><p class="note" id="liqP90"></p>
      <div class="fx-ladder"><div><small>vendu en 1 séance</small><b id="l1">—</b></div><div><small>en 5 séances</small><b id="l5">—</b></div><div><small>en 10 séances</small><b id="l10">—</b></div></div>
      <p class="note" style="margin-top:8px">Prévision des volumes BVMT, en ne prenant pas plus de 15 % des échanges du jour.</p>
      <button class="ask" type="button" id="liqAsk">Demander à l'assistant →</button>`;
    let t;
    const maj = async () => {
      const m = PALIERS[+$('#liqR').value];
      $('#liqM').textContent = Math.round(m).toLocaleString((window.IQ_LOC||'fr-FR')) + ' DT';
      $('#liqAsk').dataset.q = `Combien de temps pour revendre ${Math.round(m).toLocaleString((window.IQ_LOC||'fr-FR'))} DT de ${F.nom} ?`;
      clearTimeout(t);
      t = setTimeout(async () => {
        try {
          const r = await post('/api/liquidite/analyser', {positions: [{isin: F.isin, amount_tnd: m}], participation_cap: 0.15});
          const R = await r.json(); if (!r.ok) throw new Error(R.detail);
          const p = R.positions[0];
          $('#liqS').textContent = p.sessions_p50;
          $('#liqP90').textContent = `${p.sessions_p90} séances dans un cas défavorable (1 fois sur 10) · ${Math.round(p.forecast_daily_value_tnd).toLocaleString((window.IQ_LOC||'fr-FR'))} DT échangés par jour (prévision)`;
          [['l1', '1'], ['l5', '5'], ['l10', '10']].forEach(([id, k]) => { $('#' + id).textContent = fr(p.p_exit[k], 0) + ' %'; });
          if (anim.actif) G.fromTo('#liqS, .fx-ladder b', {y: 6, opacity: .2}, {y: 0, opacity: 1, duration: .35, stagger: .03, overwrite: true, clearProps: 'all'});
        } catch (e) { $('#liqP90').textContent = e.message || 'Moteur de liquidité indisponible.'; }
      }, 180);
    };
    $('#liqR').addEventListener('input', maj); maj();
  }

  /* ---------- Risque IA (chargé à part : modèle plus lent) ---------- */
  async function risque(f) {
    const c = $('#cRisque'), h3 = $('h3', c).outerHTML;
    if (!f.risque_disponible) {
      c.innerHTML = h3 + `<p class="note" style="margin-top:12px">Le modèle de risque multimodal couvre les 15 valeurs les plus liquides ; ${esc(f.nom)} n'en fait pas partie.</p>
        <p style="margin-top:12px;font-size:13.5px;color:var(--fg2)">À la place : volatilité et liquidité dans les autres cartes, et l'exposition par l'actionnariat ci-dessous.</p>`;
      return;
    }
    try {
      const r = await fetch(`/api/hub/risque/${encodeURIComponent(f.isin)}`); const R = await r.json();
      if (!r.ok) throw new Error(R.detail);
      const k = R.risque, p = k.proba_baisse || 0, ang = Math.PI * (1 - Math.min(1, p / .3));
      const col = {LOW: '#3ecf8e', MODERATE: '#f2b84b', ELEVATED: '#ff6b5e', MEDIUM: '#f2b84b', HIGH: '#ff6b5e'}[k.niveau] || '#b9a6ff';
      c.innerHTML = h3 + `<div class="fx-gauge"><svg viewBox="0 0 130 78" role="img" aria-label="Probabilité de forte baisse ${pct(p, 1)}">
          <path d="M10 70 A55 55 0 0 1 120 70" fill="none" style="stroke:rgba(var(--ink),.08)" stroke-width="10" stroke-linecap="round"/>
          <path d="M10 70 A55 55 0 0 1 120 70" fill="none" stroke="${col}" stroke-width="10" stroke-linecap="round" pathLength="100" stroke-dasharray="${Math.min(100, p / .3 * 100)} 100" class="g"/>
          <line x1="65" y1="70" x2="${65 + 44 * Math.cos(ang)}" y2="${70 - 44 * Math.sin(ang)}" style="stroke:var(--hi)" stroke-width="2" stroke-linecap="round"/><circle cx="65" cy="70" r="4" style="fill:var(--hi)"/></svg>
          <div><div class="big" style="margin:0;color:${col}">${niveau(k.niveau)}</div><p class="note">sur ${k.horizon || 20} séances · au ${esc(k.date || '')}</p></div></div>
        <div style="margin-top:12px"><div class="fx-row"><span>Probabilité de forte baisse</span><b>${pct(p, 1)}</b></div>
        <div class="fx-row"><span>Volatilité annualisée prévue</span><b>${fr(k.volatilite, 1)} %</b></div>
        <div class="fx-row"><span>Régime du marché</span><b>${esc(k.regime)}</b></div></div>
        <button class="ask" type="button" data-q="Quel est le risque de ${esc(f.nom)} ?">Faire expliquer par l'assistant →</button>`;
      if (anim.actif) G.from($('.g', c), {strokeDasharray: '0 100', duration: 1.2, ease: 'power3.out'});
      verdict(R.verdict);
    } catch (e) { c.innerHTML = h3 + `<p class="note" style="margin-top:12px">${esc(e.message || 'Modèle de risque indisponible.')}</p>`; }
  }

  /* ---------- Réseau : actionnaires, sociétés cotées liées, contagion ---------- */
  function reseau(o) {
    const c = $('#cNet'), h3 = $('h3', c).outerHTML;
    if (!o) { c.innerHTML = h3 + '<p class="note" style="margin-top:12px">Pas de données d\'actionnariat pour cette société.</p>'; return; }
    const W = 780, H = 340, cx = 390, cy = 170;
    const eff = Object.fromEntries(o.contagion.map(x => [x.id, x]));
    const liees = o.liees.slice(0, 8), own = o.proprietaires.slice(0, 4);
    const pos = (i, n, a0, a1, R) => { const a = n === 1 ? (a0 + a1) / 2 : a0 + (a1 - a0) * i / (n - 1); return [cx + R * Math.cos(a), cy + R * Math.sin(a)]; };
    const court = s => s.length > 22 ? s.slice(0, 20) + '…' : s;
    let svg = '';
    own.forEach((p, i) => {
      const [x, y] = pos(i, own.length, Math.PI * .7, Math.PI * 1.3, 170);
      svg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="rgba(185,166,255,.35)" stroke-width="${1 + Math.min(4, (p.pct || 0) / 15)}" class="ln"/>
        <g><circle cx="${x}" cy="${y}" r="6" fill="#171421" stroke="rgba(185,166,255,.6)"/><text x="${x - 12}" y="${y + 4}" text-anchor="end">${esc(court(p.nom))}${p.pct ? ` · ${fr(p.pct, 0)} %` : ''}</text></g>`;
    });
    liees.forEach((l, i) => {
      const [x, y] = pos(i, liees.length, -Math.PI * .34, Math.PI * .34, 170), e = eff[l.id];
      svg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" style=\"stroke:${e ? '#ff6b5e' : 'rgba(var(--ink),.22)'}\" stroke-width="${e ? 2.5 : 1.2}" ${e ? '' : 'stroke-dasharray="4 4"'} class="ln"/>
        <a href="/action/${esc(l.id)}"><circle cx="${x}" cy="${y}" r="${e ? 9 : 7}" style="fill:${e ? 'rgba(255,107,94,.25)' : 'var(--card2)'}" style=\"stroke:${e ? '#ff6b5e' : 'rgba(var(--ink),.4)'}\"/>
        <text x="${x + 14}" y="${y + 4}">${esc(court(l.nom))}${e && e.effet != null ? ` <tspan fill="#ff6b5e">${signe(e.effet)}</tspan>` : ''}</text></a>`;
    });
    svg += `<g class="c"><circle cx="${cx}" cy="${cy}" r="34" fill="url(#gC)" stroke="#b9a6ff"/><text x="${cx}" y="${cy + 4}" text-anchor="middle">${esc(court(F.mnemo || F.nom))}</text></g>`;
    c.innerHTML = h3 + `<svg class="fx-net" viewBox="0 0 ${W} ${H}" role="img" aria-label="Actionnaires à gauche, sociétés cotées liées à droite ; en rouge, celles où une chute de ${esc(F.nom)} se transmet.">
        <defs><radialGradient id="gC"><stop offset="0" stop-color="#8b6cff"/><stop offset="1" stop-color="#2b1d66"/></radialGradient></defs>${svg}</svg>
      <div class="fx-legend"><span><i style="background:rgba(185,166,255,.6)"></i>actionnaire (épaisseur = % du capital)</span><span><i style="background:#ff6b5e"></i>contagion mesurée si ${esc(F.nom)} chute de 10 % (6 séances)</span><span><i style="background:rgba(var(--ink),.4)"></i>lien sans effet mesurable</span></div>
      ${!liees.length && !own.length ? '<p class="note">Aucun lien connu.</p>' : ''}
      <button class="ask" type="button" data-q="Si ${esc(F.nom)} chute de 10 %, qui est touché ?">Simuler la contagion avec l'assistant →</button>`;
    if (anim.actif) {
      const tl = G.timeline({scrollTrigger: {trigger: c, start: 'top 85%', once: true}});
      $$('.ln', c).forEach(l => tl.fromTo(l, {attr: {x2: cx, y2: cy}}, {attr: {x2: +l.getAttribute('x2'), y2: +l.getAttribute('y2')}, duration: .9, ease: 'power3.out'}, 0));
      tl.fromTo($$('.fx-net a, .fx-net g', c), {opacity: 0}, {opacity: 1, duration: .6, stagger: .04}, .3);
    }
  }

  function proprietaires(o) {
    const c = $('#cOwn'), h3 = $('h3', c).outerHTML;
    if (!o) { c.innerHTML = h3 + '<p class="note" style="margin-top:12px">Pas de données d\'actionnariat.</p>'; return; }
    const g = o.groupe || {};
    c.innerHTML = h3 + `<div style="margin-top:10px">${o.proprietaires.map(p => `<div class="fx-row"><span>${esc(p.nom)}</span><div class="fx-bar"><i style="width:${Math.min(100, p.pct || 0)}%"></i></div><b>${p.pct != null ? fr(p.pct, 1) + ' %' : '—'}</b></div>`).join('') || '<p class="note">Aucun actionnaire connu.</p>'}</div>
      ${g.tete ? `<p class="note" style="margin-top:12px">Tête de groupe : <b style="color:var(--hi)">${esc(g.tete)}</b> · ${g.membres} entités, dont ${g.cotees} cotée(s).</p>` : ''}
      ${o.prochaine_publication ? `<p class="note">Prochaine publication officielle : ${esc(o.prochaine_publication)}</p>` : ''}
      <button class="ask" type="button" data-q="Qui sont les actionnaires de ${esc(F.nom)} ?">Qui contrôle vraiment ? Demander →</button>`;
  }

  function chocs(o) {
    const c = $('#cChocs'), h3 = $('h3', c).outerHTML;
    if (!o || !o.chocs.length) { c.innerHTML = h3 + '<p class="note" style="margin-top:12px">Aucun choc de cours récent détecté.</p>'; return; }
    c.innerHTML = h3 + `<div style="margin-top:8px">${o.chocs.map(x => `<div class="fx-shock"><span class="note">${esc(x.date)}</span>
        <b class="${x.sens === 'up' ? 'up' : 'down'} num">${signe(x.ecart)}</b><p><b style="color:var(--hi)">${esc(x.cause || '')}</b> — ${esc(x.resume || '')}</p></div>`).join('')}</div>
      <button class="ask" type="button" data-q="Pourquoi le cours de ${esc(F.nom)} a-t-il bougé récemment ?">Demander à l'assistant →</button>`;
  }

  /* ---------- Chargement ---------- */
  fetch(`/api/hub/action/${encodeURIComponent(isin)}`).then(r => r.ok ? r.json() : r.json().then(e => { throw new Error(e.detail); }))
    .then(f => {
      F = f;
      entete(f); verdict(f.verdict); graphique(f);
      dividende(f.dividende); liquidite(f.liquidite); reseau(f.actionnariat); proprietaires(f.actionnariat); chocs(f.actionnariat);
      risque(f);
      anim.reveals();
    })
    .catch(e => {
      $('#fxNom').textContent = 'Action introuvable';
      $('#fxVerdict').innerHTML = `<p class="note">${esc(e.message || 'Le serveur ne répond pas.')} <a href="/marche" style="color:var(--accent2)">Retour au marché</a></p>`;
    });
})();
