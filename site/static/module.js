/* InvestIQ — page d'un module (modèle commun aux modules en développement) */
(() => {
  const {$, esc, MODULES, lienModule, panier, anim, G} = IQ;
  const n = Math.min(9, Math.max(1, +(location.pathname.match(/\/module\/(\d+)/) || [])[1] || 1));
  const m = MODULES[n - 1], prev = MODULES[n - 2], next = MODULES[n];
  document.title = `${m.titre} — InvestIQ`;
  const avance = {ok: 100, part: 45, dev: 12}[m.etat];
  const etat = m.etat === 'ok' ? 'En ligne' : m.etat === 'part' ? 'En partie en ligne' : 'En développement';

  /* Aperçus propres à certains modules */
  const apercu = {
    2: `<div class="panel liq-module" id="liqApp" data-reveal aria-label="Analyse du risque de liquidité"></div>`,
    8: `<div class="panel" style="padding:24px" data-reveal><span class="eyebrow">Aperçu de la méthode · filtre charia</span>
         <ul class="why" style="margin-top:16px">
           <li><span><b style="font-weight:500;color:#fff">Activité</b> : banques et assurances classiques, alcool, tabac, jeux exclus.</span></li>
           <li><span><b style="font-weight:500;color:#fff">Dette</b> / capitalisation boursière &lt; 30 % (norme AAOIFI), à partir des bilans lus par TATR.</span></li>
           <li><span><b style="font-weight:500;color:#fff">Liquidités</b> / capitalisation boursière &lt; 30 %.</span></li>
           <li><span><b style="font-weight:500;color:#fff">Purification</b> : part du dividende prévu issue de revenus non conformes, à donner.</span></li>
         </ul>
         <p class="note" style="margin-top:14px">En attendant, la page Portefeuille vous laisse retirer vous-même les actions que vous refusez, puis recalculer.</p></div>`,
  };

  $('#mod').innerHTML = `
    <div class="page-head">
      <div class="glow"></div>
      <div class="wrap mod-hero">
        <div>
          <div class="crumbs" data-in><a href="/">Accueil</a><span>/</span><a href="/#plateforme">Modules</a><span>/</span><span>${esc(m.pilier)}</span></div>
          <div style="margin-top:22px" data-in><span class="mod-tag ${m.etat === 'dev' ? 'dev' : ''}">${etat}</span></div>
          <h1 data-in>${esc(m.titre)}</h1>
          <p class="lede" data-in>${esc(m.objectif)}</p>
          ${m.lien ? `<div data-in style="margin-top:26px"><a class="btn btn-solid btn-lg" href="${m.lien}">Ouvrir la partie en ligne</a></div>` : ''}
        </div>
        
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
            ${m.nourrit.length ? `<div class="chips" style="margin-top:4px">${m.nourrit.map(k => `<a class="chip" href="${lienModule(MODULES[k - 1])}">nourrit : ${esc(MODULES[k - 1].court)}</a>`).join('')}</div>` : ''}</div>
        </div>
        ${apercu[n] ? `<div style="margin-top:14px">${apercu[n]}</div>` : ''}
        <div class="mod-nav">
          ${prev ? `<a href="${lienModule(prev)}"><small>← Précédent</small><b style="font-weight:500">${esc(prev.titre)}</b></a>` : '<span></span>'}
          ${next ? `<a class="next" href="${lienModule(next)}"><small>Suivant →</small><b style="font-weight:500">${esc(next.titre)}</b></a>` : ''}
        </div>
        <div style="margin-top:60px"><span class="eyebrow">Les neuf modules</span>
          <div class="allmods">${MODULES.map(x => `<a href="${lienModule(x)}" class="${x.n === n ? 'cur' : ''}"><span class="status ${x.etat === 'ok' ? 'ok' : x.etat === 'part' ? 'part' : ''}"><i></i>${esc(x.etat_txt)}</span><b>${esc(x.titre)}</b></a>`).join('')}</div></div>
      </div>
    </section>`;

  if (n === 2) initLiquidite();

  anim.page(); anim.reveals();
  if (anim.actif) {
        G.from('#prog', {width: 0, duration: 1.4, ease: 'power3.out', delay: .5});
  }

  function initLiquidite() {
    const root = $('#liqApp');
    root.innerHTML = `
      <div class="liq-heading">
        <div><span class="eyebrow">Risque de négociation · BVMT</span>
          <h2 class="liq-title">Votre portefeuille peut-il sortir ?</h2>
          <p class="liq-intro">Estimez le temps nécessaire pour vendre vos actions sans peser trop fortement sur les échanges.</p>
        </div>
        <div class="liq-model"><small>Modèle au</small><b id="liqDate">Chargement…</b><span id="liqCoverage"></span></div>
      </div>
      <div class="liq-controls">
        <label class="liq-field">Choisir une action BVMT
          <select id="liqTicker" disabled><option>Chargement des actions…</option></select>
        </label>
        <button class="btn btn-ghost" id="liqAdd" type="button" disabled>Ajouter une action</button>
        <label class="liq-field">Part maximale du volume quotidien
          <select id="liqCap">
            <option value="0.05">5 % · prudent</option>
            <option value="0.1">10 % · modéré</option>
            <option value="0.15" selected>15 % · standard</option>
          </select>
          <span class="liq-field-help">Part du volume échangé que la simulation autorise à vendre chaque jour.</span>
        </label>
      </div>
      <div class="liq-selection">
        <div class="liq-section-heading"><div><span class="eyebrow">Positions analysées</span><p class="liq-hint">Les actions ajoutées sont aussi synchronisées avec votre sélection InvestIQ.</p></div>
          <span class="liq-count" id="liqCount">0 action</span></div>
        <div id="liqPositions" class="liq-positions"><p class="liq-empty">Chargement de votre sélection…</p></div>
      </div>
      <div class="liq-run-row">
        <button class="btn btn-accent" id="liqRun" type="button" disabled>Analyser le portefeuille</button>
        <span id="liqStatus" role="status" aria-live="polite"></span>
      </div>
      <div id="liqResults" class="liq-results" hidden></div>`;

    const tickerSelect = $('#liqTicker', root);
    const addButton = $('#liqAdd', root);
    const positionsEl = $('#liqPositions', root);
    const resultsEl = $('#liqResults', root);
    const runButton = $('#liqRun', root);
    const statusEl = $('#liqStatus', root);
    let actions = [];
    const amounts = new Map();
    const getAction = isin => actions.find(action => action.isin === isin);
    const fmt = (value, digits = 1) => value == null || !Number.isFinite(Number(value))
      ? '—' : Number(value).toLocaleString((window.IQ_LOC||'fr-FR'), {minimumFractionDigits: digits, maximumFractionDigits: digits});
    const fmtPct = value => `${fmt(value)} %`;
    const fmtTnd = (value, digits = 2) => value == null ? '—' : `${fmt(value, digits)} DT`;
    const regimeName = value => ({
      high: 'élevée', low: 'faible', fragmented: 'fragmentée',
      concentrated: 'concentrée', uptrend: 'haussière',
      range_bound: 'sans tendance marquée', unknown: 'indéterminée'
    }[String(value).toLowerCase()] || value);
    const capValue = () => Number($('#liqCap', root).value);

    function invalidateResults(message = '') {
      resultsEl.hidden = true;
      resultsEl.innerHTML = '';
      statusEl.textContent = message;
      statusEl.className = '';
    }

    function renderPositions() {
      const selected = panier.liste().map(String);
      const selectedActions = selected.map(getAction).filter(Boolean);
      const unsupported = selected.filter(isin => !getAction(isin) || !getAction(isin).scored);
      $('#liqCount', root).textContent = `${selectedActions.filter(action => action.scored).length} action${selectedActions.filter(action => action.scored).length > 1 ? 's' : ''}`;
      const supported = selectedActions.filter(action => action.scored);
      positionsEl.innerHTML = supported.length ? supported.map(action => `
        <div class="liq-position" data-isin="${esc(action.isin)}">
          <div class="liq-position-name"><b>${esc(action.name)}</b><span>${esc(action.ticker)} · ${esc(action.sector)}</span></div>
          <label class="liq-amount">Montant à sortir
            <span class="liq-money"><input type="number" min="0.01" max="1000000000" step="0.01" inputmode="decimal" data-amount="${esc(action.isin)}" value="${esc(amounts.get(action.isin) || '')}" placeholder="Ex. 10 000"><i>DT</i></span>
          </label>
          <button class="liq-remove" type="button" data-remove="${esc(action.isin)}" aria-label="Retirer ${esc(action.name)} de l’analyse">Retirer</button>
        </div>`).join('') : '<p class="liq-empty">Ajoutez une action depuis la liste ci-dessus ou la page Marché.</p>';
      if (unsupported.length) {
        positionsEl.insertAdjacentHTML('beforeend', `<p class="liq-warning">Prévision indisponible pour la sélection : ${unsupported.map(isin => esc(getAction(isin)?.ticker || isin)).join(', ')}. Retirez ces actions ou choisissez une action couverte.</p>`);
      }
      positionsEl.querySelectorAll('[data-amount]').forEach(input => input.addEventListener('input', () => {
        amounts.set(input.dataset.amount, input.value);
        invalidateResults('Montant modifié : relancez l’analyse pour actualiser les résultats.');
      }));
      positionsEl.querySelectorAll('[data-remove]').forEach(button => button.addEventListener('click', () => {
        const action = getAction(button.dataset.remove);
        panier.basculer(button.dataset.remove, action?.name);
      }));
      runButton.disabled = !supported.length;
      addButton.disabled = tickerSelect.disabled || !tickerSelect.value || panier.contient(tickerSelect.value);
    }

    async function chargerUnivers() {
      try {
        const response = await fetch('/api/liquidite/univers');
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Impossible de charger les actions.');
        actions = data.actions;
        const modelDate = new Date(`${data.as_of_date}T00:00:00`).toLocaleDateString((window.IQ_LOC||'fr-FR'));
        $('#liqDate', root).textContent = modelDate;
        const footerDate = $('#dateCours');
        if (footerDate) footerDate.textContent = modelDate;
        $('#liqCoverage', root).textContent = `${data.scored_count} actions couvertes`;
        tickerSelect.innerHTML = `<option value="" selected disabled>Choisissez une action…</option>` +
          actions.filter(action => action.scored).map(action =>
            `<option value="${esc(action.isin)}">${esc(action.name)} · ${esc(action.ticker)}</option>`).join('');
        tickerSelect.disabled = !actions.some(action => action.scored);
        addButton.disabled = tickerSelect.disabled || !tickerSelect.value;
        renderPositions();
        statusEl.textContent = 'Sélectionnez une ou plusieurs actions, puis renseignez les montants.';
      } catch (error) {
        positionsEl.innerHTML = `<p class="liq-error">${esc(error.message || 'Erreur de chargement du module.')}</p>`;
        statusEl.textContent = 'Le module de liquidité n’est pas disponible.';
        statusEl.className = 'liq-error';
      }
    }

    function renderResults(data) {
      const ladder = data.ladder_pct;
      const bottleneck = data.bottleneck;
      const kpis = [
        ['Part vendable sous 1 séance', ladder['1']],
        ['Part vendable sous 5 séances', ladder['5']],
        ['Part vendable sous 10 séances', ladder['10']],
        ['Pas encore vendable après 10', data.trapped_beyond_10_pct],
      ];
      const bars = kpis.map(([label, value], index) => `
        <div class="liq-kpi"><small>${label}</small><b>${fmtPct(value)}</b>
          ${index < 3 ? `<span class="liq-meter"><i style="width:${Math.max(0, Math.min(100, Number(value)))}%"></i></span>` : ''}
          <em>${index < 3 ? 'Probabilité estimée' : 'Estimation du modèle'}</em></div>`).join('');
      const positions = data.positions.map(position => {
        const horizon = value => {
          if (value == null) return 'Au-delà de l’horizon estimé';
          const sessions = Number(value);
          return `${fmt(sessions, 0)} séance${sessions === 1 ? '' : 's'}`;
        };
        return `<article class="liq-result-position">
          <div class="liq-result-heading"><div><b>${esc(position.name)}</b><span>${esc(position.ticker)} · ${esc(position.sector)}</span></div></div>
          <div class="liq-metrics">
            <div><small>Montant</small><b>${fmtTnd(position.order_tnd)}</b></div>
            <div><small>Délai habituel estimé</small><b>${horizon(position.sessions_p50)}</b><em>${position.sessions_p50 == null ? 'La simulation ne trouve pas de délai typique.' : 'La moitié des scénarios est plus rapide.'}</em></div>
            <div><small>Délai prudent estimé</small><b>${horizon(position.sessions_p90)}</b><em>${position.sessions_p90 == null ? 'La simulation ne trouve pas de délai prudent fiable.' : 'Environ 9 scénarios sur 10 finissent avant.'}</em></div>
            <div><small>Chance de vendre sous 1 / 5 / 10 séances</small><b>${fmtPct(position.p_exit['1'])} / ${fmtPct(position.p_exit['5'])} / ${fmtPct(position.p_exit['10'])}</b></div>
            <div><small>Risque de volume insuffisant</small><b>${fmtPct(position.p_trapped_pct)}</b><em>Scénarios où la vente complète n'est pas estimée.</em></div>
            <div><small>Impact estimé sur le prix</small><b>${fmtTnd(position.impact_tnd, 4)}</b></div>
            <div><small>Variation estimée pendant la vente</small><b>${fmtTnd(position.horizon_risk_tnd)}</b></div>
            <div><small>Valeur récemment échangée</small><b>${fmtTnd(position.recent_5obs_median_value_tnd)}</b><em>Repère calculé sur les 5 dernières séances.</em></div>
          </div>
          <p class="liq-frequency">Action négociée lors de ${fmt(position.freq * 100, 1)} % des séances de référence · valeur quotidienne prévue ${fmtTnd(position.forecast_daily_value_tnd)}.</p>
        </article>`;
      }).join('');
      const context = data.market_context;
      const contextText = context ? [
        context.liquidity_regime ? `Liquidité du marché : ${regimeName(context.liquidity_regime)}` : '',
        context.zero_trade_share_pct == null ? '' : `${fmtPct(context.zero_trade_share_pct)} des actions sans échange`,
        context.top5_turnover_share_pct == null ? '' : `5 actions les plus échangées : ${fmtPct(context.top5_turnover_share_pct)} des capitaux`
      ].filter(Boolean).join(' · ') : '';
      resultsEl.innerHTML = `
        <div class="liq-result-top"><div><span class="eyebrow">Résultat du modèle</span><p>${fmtTnd(data.total_tnd)} analysés · plafond quotidien ${fmtPct(data.participation_cap * 100)}</p></div>
          <span class="liq-model-tag">Estimation BVMT</span></div>
        <div class="liq-kpis">${bars}</div>
        <div class="liq-bottleneck"><small>Position la plus lente</small><b>${bottleneck ? `${esc(bottleneck.name)} (${esc(bottleneck.ticker)})` : '—'}</b><span>Délai prudent estimé : ${bottleneck ? (bottleneck.sessions_p90 == null ? 'au-delà de l’horizon estimé' : `${fmt(bottleneck.sessions_p90, 0)} séances`) : '—'}</span></div>
        <div class="liq-result-list">${positions}</div>
        <p class="liq-context">${contextText ? `${esc(contextText)} · ` : ''}Contexte de marché au ${new Date(`${data.as_of_date}T00:00:00`).toLocaleDateString((window.IQ_LOC||'fr-FR'))}.</p>
        <p class="liq-disclaimer">Les estimations dépendent du montant et du plafond choisis; elles ne constituent ni une promesse d’exécution ni un conseil en investissement.</p>
        <section class="liq-ai" aria-labelledby="liqAiTitle">
          <div class="liq-ai-heading"><div><span class="eyebrow">Interprétation assistée</span><h3 id="liqAiTitle">Analyse IA du portefeuille</h3></div>
            <button class="btn btn-ghost" id="liqAiRun" type="button">Générer l'analyse IA</button></div>
          <p class="liq-ai-help">Les chiffres sont calculés par le modèle; l'IA les met en perspective avec la situation du marché.</p>
          <p class="liq-ai-status" id="liqAiStatus" role="status" aria-live="polite"></p>
          <div class="liq-ai-report" id="liqAiReport" hidden></div>
        </section>`;
      resultsEl.hidden = false;
      $('#liqAiRun', resultsEl).addEventListener('click', runAiAnalysis);
    }

    function renderAiReport(report, model) {
      const reportEl = $('#liqAiReport', resultsEl);
      const horizon = value => value == null
        ? 'Au-delà de l’horizon estimé'
        : `${fmt(value, 0)} séance${Number(value) === 1 ? '' : 's'} de Bourse`;
      const leader = (position, label, value, digits = 2) => `
        <article class="liq-ai-insight">
          <small>${label}</small><b>${esc(position.name)} <span>(${esc(position.ticker)})</span></b>
          <em>${fmtTnd(value, digits)}</em>
        </article>`;
      const positions = report.positions.map(position => `
        <article class="liq-ai-position">
          <div class="liq-ai-position-head">
            <div><h5>${esc(position.name)}</h5><span>${esc(position.ticker)} · ${esc(position.sector)}</span></div>
            <b>${fmtTnd(position.amount_tnd)}</b>
          </div>
          <div class="liq-ai-position-time">
            <div><small>Délai habituel</small><b>${horizon(position.usual_delay_sessions)}</b><em>${position.usual_delay_sessions == null ? 'La simulation ne trouve pas de délai typique.' : 'La moitié des scénarios est plus rapide.'}</em></div>
            <div><small>Délai prudent</small><b>${horizon(position.cautious_delay_sessions)}</b><em>${position.cautious_delay_sessions == null ? 'La simulation ne trouve pas de délai prudent fiable.' : 'Environ 9 scénarios sur 10 finissent avant.'}</em></div>
          </div>
          <div class="liq-ai-position-chances">
            <small>Chance de vendre</small>
            <span>Sous 1 séance <b>${fmtPct(position.exit_probability_pct['1'])}</b></span>
            <span>Sous 5 séances <b>${fmtPct(position.exit_probability_pct['5'])}</b></span>
            <span>Sous 10 séances <b>${fmtPct(position.exit_probability_pct['10'])}</b></span>
          </div>
          <div class="liq-ai-position-details">
            <div><small>Volume insuffisant pour vendre</small><b>${fmtPct(position.volume_shortage_probability_pct)}</b></div>
            <div><small>Impact estimé sur le prix</small><b>${fmtTnd(position.estimated_price_impact_tnd, 4)}</b></div>
            <div><small>Variation possible pendant la vente</small><b>${fmtTnd(position.holding_period_risk_tnd)}</b></div>
            <div><small>Fréquence de négociation</small><b>${fmtPct(position.trading_frequency_pct)}</b></div>
            <div><small>Valeur quotidienne prévue</small><b>${fmtTnd(position.daily_value_forecast_tnd)}</b></div>
            <div><small>Valeur récemment échangée</small><b>${fmtTnd(position.recent_median_value_tnd)}</b></div>
          </div>
        </article>`).join('');
      const context = report.market_context;
      const contextItems = [
        context.liquidity_regime ? `Liquidité du marché : ${regimeName(context.liquidity_regime)}` : '',
        context.zero_trade_share_pct == null ? '' : `${fmtPct(context.zero_trade_share_pct)} des actions sans échange`,
        context.top5_turnover_share_pct == null ? '' : `${fmtPct(context.top5_turnover_share_pct)} des échanges sur les 5 actions les plus actives`
      ].filter(Boolean);
      const modelName = String(model).split('/').pop();

      reportEl.innerHTML = `
        <div class="liq-ai-report-head"><span class="liq-ai-model">Rapport généré avec ${esc(modelName)}</span>
          <small>Données du ${new Date(`${report.as_of_date}T00:00:00`).toLocaleDateString((window.IQ_LOC||'fr-FR'))}</small></div>
        <div class="liq-ai-overview">
          <div><small>Montant analysé</small><b>${fmtTnd(report.portfolio_total_tnd)}</b></div>
          <div><small>Part maximale du volume quotidien</small><b>${fmtPct(report.participation_cap_pct)}</b></div>
          <div><small>Part vendable sous 10 séances</small><b>${fmtPct(report.exit_probability_pct['10'])}</b></div>
          <div><small>Part non vendable sous 10 séances</small><b>${fmtPct(report.not_sold_after_10_pct)}</b></div>
        </div>
        <section class="liq-ai-reading"><span class="eyebrow">En bref</span><p>${esc(report.interpretation)}</p></section>
        <div class="liq-ai-insights">
          <article class="liq-ai-insight"><small>Position la plus lente</small><b>${esc(report.slowest_position.name)} <span>(${esc(report.slowest_position.ticker)})</span></b>
            <em>Délai prudent : ${horizon(report.slowest_position.cautious_delay_sessions)}</em></article>
          ${leader(report.highest_holding_period_risk, 'Variation estimée la plus élevée', report.highest_holding_period_risk.value_tnd)}
          ${leader(report.highest_estimated_price_impact, 'Impact estimé sur le prix le plus élevé', report.highest_estimated_price_impact.value_tnd, 4)}
        </div>
        <section class="liq-ai-positions"><h4>Détail par action</h4>
          <p class="liq-ai-help">Le délai habituel correspond au milieu des scénarios. Le délai prudent est un repère plus conservateur : environ 9 scénarios sur 10 se terminent avant.</p>
          ${positions}</section>
        <section class="liq-ai-context"><h4>Contexte du marché</h4>
          <p>${contextItems.length ? contextItems.map(esc).join(' · ') : 'Indicateurs de contexte non disponibles.'}</p>
        </section>`;
      reportEl.hidden = false;
    }

    function currentPortfolio() {
      const selected = panier.liste().map(String);
      const unsupported = selected.filter(isin => !getAction(isin) || !getAction(isin).scored);
      if (!selected.length || unsupported.length) {
        statusEl.textContent = 'Sélectionnez des actions avec une prévision disponible.';
        statusEl.className = 'liq-error';
        return null;
      }
      const positions = selected.map(isin => ({
        isin,
        amount_tnd: Number(positionsEl.querySelector(`[data-amount="${CSS.escape(isin)}"]`)?.value)
      }));
      if (positions.some(position => !Number.isFinite(position.amount_tnd) || position.amount_tnd <= 0)) {
        statusEl.textContent = 'Renseignez un montant positif pour chaque action.';
        statusEl.className = 'liq-error';
        return null;
      }
      return {positions, participation_cap: capValue()};
    }

    async function runAiAnalysis(event) {
      const payload = currentPortfolio();
      if (!payload) return;
      const button = event.currentTarget;
      const aiStatus = $('#liqAiStatus', resultsEl);
      const reportEl = $('#liqAiReport', resultsEl);
      button.disabled = true;
      aiStatus.textContent = 'Génération de l’analyse en cours…';
      aiStatus.className = 'liq-ai-status';
      reportEl.hidden = true;
      try {
        const response = await fetch('/api/liquidite/analyser/ia', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'L’analyse IA a échoué.');
        renderAiReport(data.report, data.model);
        aiStatus.textContent = 'Rapport prêt : mesures calculées et commentaire IA généré.';
      } catch (error) {
        aiStatus.textContent = error.message || 'Impossible de générer l’analyse IA.';
        aiStatus.className = 'liq-ai-status liq-error';
      } finally {
        button.disabled = false;
      }
    }

    addButton.addEventListener('click', () => {
      const action = getAction(tickerSelect.value);
      if (action && !panier.contient(action.isin)) panier.basculer(action.isin, action.name);
    });
    tickerSelect.addEventListener('change', () => {
      addButton.disabled = !tickerSelect.value || panier.contient(tickerSelect.value);
    });
    $('#liqCap', root).addEventListener('change', () => invalidateResults('Plafond modifié : relancez l’analyse.'));
    runButton.addEventListener('click', async () => {
      const payload = currentPortfolio();
      if (!payload) return;
      runButton.disabled = true;
      statusEl.textContent = 'Calcul des scénarios…';
      statusEl.className = '';
      try {
        const response = await fetch('/api/liquidite/analyser', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Le calcul a échoué.');
        renderResults(data);
        statusEl.textContent = 'Analyse terminée.';
      } catch (error) {
        statusEl.textContent = error.message || 'Impossible de calculer la liquidité.';
        statusEl.className = 'liq-error';
      } finally {
        runButton.disabled = !panier.liste().some(isin => getAction(isin)?.scored);
      }
    });
    document.addEventListener('iq:panier', () => {
      renderPositions();
      invalidateResults('Sélection modifiée : relancez l’analyse.');
    });
    chargerUnivers();
  }
})();
