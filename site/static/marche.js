/* InvestIQ — page Marché : bougies TUNINDEX et actions (TradingView Lightweight Charts), volumes, moyennes mobiles */
(() => {
  const {$, $$, fr, pct, esc, norm, icon, panier, anim, G} = IQ;
  const LW = window.LightweightCharts;
  const S = {liste: [], actuel: null, donnees: null, periode: 252, unite: 'j', calques: {mm20: true, mm50: true, vol: true}};
  const VERT = '#3ecf8e', ROUGE = '#ff6b5e';
  anim.page(); anim.reveals();

  if (!LW) { $('#chart').innerHTML = '<div class="empty"><b>Graphique indisponible</b>La bibliothèque de graphiques ne s\'est pas chargée (connexion internet ?).</div>'; return; }

  /* ---------- Graphique ---------- */
  const el = $('#chart');
  const chart = LW.createChart(el, {
    autoSize: true,
    layout: {background: {type: 'solid', color: 'transparent'}, textColor: '#9b98a8', fontFamily: 'Inter, system-ui, sans-serif', fontSize: 12},
    grid: {vertLines: {color: 'rgba(255,255,255,.04)'}, horzLines: {color: 'rgba(255,255,255,.05)'}},
    rightPriceScale: {borderColor: 'rgba(255,255,255,.1)', scaleMargins: {top: .08, bottom: .26}},
    timeScale: {borderColor: 'rgba(255,255,255,.1)', rightOffset: 4, barSpacing: 8},
    crosshair: {mode: LW.CrosshairMode.Normal, vertLine: {color: 'rgba(185,166,255,.5)', labelBackgroundColor: '#8b6cff'},
                horzLine: {color: 'rgba(185,166,255,.5)', labelBackgroundColor: '#8b6cff'}},
    localization: {locale: (window.IQ_LOC||'fr-FR'), priceFormatter: p => p.toLocaleString((window.IQ_LOC||'fr-FR'), {minimumFractionDigits: 2, maximumFractionDigits: 3})},
  });
  const bougies = chart.addCandlestickSeries({upColor: VERT, downColor: ROUGE, borderUpColor: VERT, borderDownColor: ROUGE, wickUpColor: VERT, wickDownColor: ROUGE});
  const ligne = chart.addLineSeries({color: '#b9a6ff', lineWidth: 2, lineStyle: LW.LineStyle.Dashed, priceLineVisible: false});
  const mm20 = chart.addLineSeries({color: '#f2b84b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
  const mm50 = chart.addLineSeries({color: '#3ad1ff', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
  const vol = chart.addHistogramSeries({priceScaleId: 'vol', priceFormat: {type: 'volume'}, lastValueVisible: false, priceLineVisible: false});
  chart.priceScale('vol').applyOptions({scaleMargins: {top: .8, bottom: 0}});

  /* Agrégation en semaines (lundi = début) */
  function semaines(B) {
    const out = [];
    for (const b of B) {
      const d = new Date(b.time + 'T00:00:00Z'), lundi = new Date(d); lundi.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
      const k = lundi.toISOString().slice(0, 10), w = out[out.length - 1];
      if (w && w.time === k) { w.high = Math.max(w.high, b.high); w.low = Math.min(w.low, b.low); w.close = b.close; w.volume += b.volume || 0; }
      else out.push({time: k, open: b.open, high: b.high, low: b.low, close: b.close, volume: b.volume || 0});
    }
    return out;
  }
  const moyenne = (B, n) => B.map((b, i) => i < n - 1 ? null : {time: b.time, value: B.slice(i - n + 1, i + 1).reduce((s, x) => s + x.close, 0) / n}).filter(Boolean);

  function tracer() {
    const D = S.donnees; if (!D) return;
    const B = S.unite === 's' ? semaines(D.bougies) : D.bougies;
    bougies.setData(B.map(({time, open, high, low, close}) => ({time, open, high, low, close})));
    vol.setData(S.calques.vol ? B.map(b => ({time: b.time, value: b.volume || 0, color: b.close >= b.open ? 'rgba(62,207,142,.35)' : 'rgba(255,107,94,.35)'})) : []);
    mm20.setData(S.calques.mm20 ? moyenne(B, 20) : []);
    mm50.setData(S.calques.mm50 ? moyenne(B, 50) : []);
    ligne.setData(D.clotures || []);
    // Le dividende prévu, en repère horizontal : à côté du cours, il donne le rendement d'un coup d'œil.
    if (S.repere) { bougies.removePriceLine(S.repere); S.repere = null; }
    cadrer();
    legende();
  }
  function cadrer() {
    const D = S.donnees, tout = [...D.bougies.map(b => b.time), ...(D.clotures || []).map(c => c.time)].sort();
    if (!tout.length) return;
    if (!S.periode) { chart.timeScale().fitContent(); return; }
    const fin = new Date(tout[tout.length - 1]), debut = new Date(fin); debut.setDate(debut.getDate() - Math.round(S.periode * 365 / 252));
    chart.timeScale().setVisibleRange({from: debut.toISOString().slice(0, 10), to: tout[tout.length - 1]});
  }

  /* Légende O H L C V qui suit le curseur */
  function legende(p) {
    const D = S.donnees; if (!D) return;
    let b = p && p.seriesData && p.seriesData.get(bougies);
    if (!b) { const B = D.bougies; b = B[B.length - 1]; }
    if (!b) { $('#ohlc').innerHTML = ''; return; }
    const v = p && p.seriesData && p.seriesData.get(vol);
    const c = b.close >= b.open ? 'up' : 'down', f = x => fr(x, x >= 1000 ? 2 : 3);
    $('#ohlc').innerHTML = `<span>${esc(b.time)}</span><span>O <b class="${c}">${f(b.open)}</b></span><span>H <b class="${c}">${f(b.high)}</b></span>
      <span>B <b class="${c}">${f(b.low)}</b></span><span>C <b class="${c}">${f(b.close)}</b></span>${v ? `<span>Vol <b>${Math.round(v.value).toLocaleString((window.IQ_LOC||'fr-FR'))}</b></span>` : ''}`;
  }
  chart.subscribeCrosshairMove(legende);

  /* ---------- En-tête, chiffres, dividende ---------- */
  function entete(D) {
    const s = D.stats || {}, lc = (D.clotures || []).slice(-1)[0];
    const dernier = lc && (!s.date || lc.time > s.date.split('/').reverse().join('-')) ? lc.value : s.dernier;
    $('#cNom').textContent = D.nom;
    $('#cSub').textContent = D.mnemo ? `${D.mnemo} · ${D.isin || ''} · ${s.nb ? `${s.nb.toLocaleString((window.IQ_LOC||'fr-FR'))} séances depuis ${s.debut}` : ''}` : `Indice · ${s.nb.toLocaleString((window.IQ_LOC||'fr-FR'))} séances depuis ${s.debut}`;
    $('#cPrix').textContent = fr(dernier, dernier >= 1000 ? 2 : 3);
    const vj = s.variation_jour, viaPanel = dernier !== s.dernier;
    $('#cVar').className = 'num ' + (viaPanel || vj == null ? '' : vj >= 0 ? 'up' : 'down');
    $('#cVar').textContent = viaPanel ? `clôture du ${lc.time.split('-').reverse().join('/')} (sans bougie)`
      : vj == null ? '' : `${vj >= 0 ? '+' : ''}${pct(vj, 2)} · séance du ${s.date}`;
    const liq = S.actuel && S.liste.find(a => a.mnemo === S.actuel)?.liquidite;
    const cell = (t, v, cls = '') => `<div><small>${t}</small><b class="num ${cls}">${v}</b></div>`;
    $('#cStats').innerHTML = [
      cell('Plus haut 1 an', fr(s.haut_an, 2)), cell('Plus bas 1 an', fr(s.bas_an, 2)),
      cell('Variation 1 an', s.variation_an == null ? '—' : (s.variation_an >= 0 ? '+' : '') + pct(s.variation_an), s.variation_an >= 0 ? 'up' : 'down'),
      cell('Volatilité annuelle', pct(s.volatilite)), cell('Volume moyen', s.volume_moyen == null ? '—' : Math.round(s.volume_moyen).toLocaleString((window.IQ_LOC||'fr-FR'))),
      D.mnemo ? cell('Liquidité', liq == null ? '—' : `${liq}/100`) : ''].join('');
    $('#cNotes').innerHTML = (D.notes || []).map(n => `<p class="note warn" style="margin-top:10px">${esc(n)}</p>`).join('');
    const dv = D.dividende;
    $('#cDiv').innerHTML = dv ? `
      <div class="mk-divcard"><div><small>Dividende prévu · exercice ${dv.exercice}</small>
        <b class="num">${fr(dv.prevu)} DT</b><span class="pill ${dv.tendance}">${esc(dv.tendance)}</span>
        <span class="note">dernier voté ${fr(dv.dernier)} DT${dernier ? ` · rendement ${pct(dv.prevu / dernier)}` : ''}</span></div>
        <div class="actions-row"><a class="btn btn-solid btn-sm" href="/action/${D.isin}">Fiche 360°</a><a class="btn btn-ghost btn-sm" href="/dividendes?isin=${D.isin}">Prévision du dividende</a>
        <button class="btn btn-ghost btn-sm" id="cAdd" type="button">${panier.contient(D.isin) ? icon.check + ' Dans ma sélection' : icon.plus + ' Ajouter au portefeuille'}</button></div></div>`
      : (D.mnemo ? '<p class="note" style="margin-top:12px">Pas de dividende prévu pour cette action (aucun dividende récent).</p>' : '');
    $('#cAdd')?.addEventListener('click', () => { panier.basculer(D.isin, D.nom); entete(D); });
    if (anim.actif) G.from('#cStats > div, #cDiv > *', {y: 12, autoAlpha: 0, duration: .5, stagger: .04, ease: 'power3.out', clearProps: 'transform,opacity,visibility'});
  }

  /* ---------- Chargement ---------- */
  async function ouvrir(mnemo) {
    S.actuel = mnemo;
    $$('#mkRows button').forEach(b => b.classList.toggle('on', b.dataset.m === mnemo));
    $('#ixBtn').classList.toggle('on', !mnemo);
    el.classList.add('skeleton');
    const r = await fetch(mnemo ? `/api/marche/action/${encodeURIComponent(mnemo)}` : '/api/marche/tunindex');
    el.classList.remove('skeleton');
    if (!r.ok) { $('#cNotes').innerHTML = `<p class="note warn">${esc((await r.json()).detail)}</p>`; return; }
    S.donnees = await r.json();
    history.replaceState(null, '', mnemo ? `/marche?action=${encodeURIComponent(mnemo)}` : '/marche');
    entete(S.donnees); tracer();
    if (anim.actif) G.fromTo(el, {autoAlpha: .3}, {autoAlpha: 1, duration: .5});
  }

  function rangees() {
    const q = norm($('#mkQ').value.trim());
    const L = S.liste.filter(a => !q || norm(a.nom).includes(q) || norm(a.mnemo).includes(q));
    $('#mkRows').innerHTML = L.map(a => `<button type="button" data-m="${esc(a.mnemo)}" class="${a.mnemo === S.actuel ? 'on' : ''}">
        <span><b>${esc(a.mnemo)}</b><small>${esc(a.nom)}${a.bougies_recentes ? '' : ' · 2025'}</small></span>
        <span class="num">${fr(a.dernier, 2)}</span>
        <span class="num ${a.variation_an == null ? '' : a.variation_an >= 0 ? 'up' : 'down'}">${a.variation_an == null ? '—' : (a.variation_an >= 0 ? '+' : '') + pct(a.variation_an, 1)}</span></button>`).join('')
      || '<p class="note" style="padding:14px">Aucune action.</p>';
    $$('#mkRows button').forEach(b => b.addEventListener('click', () => { ouvrir(b.dataset.m); if (innerWidth < 1080) $('.mk-chart').scrollIntoView({behavior: 'smooth'}); }));
  }

  /* ---------- Commandes ---------- */
  $$('#periodes button').forEach(b => b.addEventListener('click', () => { $$('#periodes button').forEach(x => x.classList.toggle('on', x === b)); S.periode = +b.dataset.p; cadrer(); }));
  $$('#unite button').forEach(b => b.addEventListener('click', () => { $$('#unite button').forEach(x => x.classList.toggle('on', x === b)); S.unite = b.dataset.u; tracer(); }));
  $$('#calques input').forEach(c => c.addEventListener('change', () => { S.calques[c.dataset.c] = c.checked; tracer(); }));
  $('#mkQ').addEventListener('input', rangees);
  $('#ixBtn').addEventListener('click', () => ouvrir(null));

  fetch('/api/marche/liste').then(async r => {
    const R = await r.json();
    if (!r.ok) throw new Error(R.detail);
    S.liste = R.actions;
    const t = R.tunindex;
    $('#ixVal').textContent = fr(t.dernier, 2);
    $('#ixVar').className = 'num ' + (t.variation_jour >= 0 ? 'up' : 'down');
    $('#ixVar').textContent = `${t.variation_jour >= 0 ? '+' : ''}${pct(t.variation_jour, 2)}`;
    $('#ixAn').className = 'num ' + (t.variation_an >= 0 ? 'up' : 'down');
    $('#ixAn').textContent = `${t.variation_an >= 0 ? '+' : ''}${pct(t.variation_an)}`;
    $('#ixBas').textContent = fr(t.bas_an, 0); $('#ixHaut').textContent = fr(t.haut_an, 0);
    $('#ixPos').style.left = `${Math.max(0, Math.min(100, (t.dernier - t.bas_an) / (t.haut_an - t.bas_an) * 100))}%`;
    rangees();
    if (anim.actif) G.from('#mkRows button', {x: -14, autoAlpha: 0, duration: .45, stagger: .015, ease: 'power3.out', clearProps: 'transform,opacity,visibility'});
    const demande = new URLSearchParams(location.search).get('action');
    ouvrir(demande && S.liste.some(a => a.mnemo === demande) ? demande : null);
  }).catch(e => { $('#mkRows').innerHTML = `<p class="note warn" style="padding:14px">${esc(e.message || 'Serveur injoignable')}</p>`; });
})();
