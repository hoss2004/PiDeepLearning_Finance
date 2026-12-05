(() => {
  const tickerEl = document.getElementById('riskTicker');
  const dateEl = document.getElementById('riskDate');
  const runBtn = document.getElementById('riskRunBtn');
  const pdfBtn = document.getElementById('riskPdfBtn');
  const statusEl = document.getElementById('riskStatus');
  const resultsEl = document.getElementById('riskResults');

  let tickerMeta = {};

  function syncDateBounds() {
    const meta = tickerMeta[tickerEl.value];
    if (!meta) return;
    dateEl.min = meta.min_date;
    dateEl.max = meta.max_date;
    dateEl.value = meta.max_date;
  }

  async function loadTickers() {
    try {
      const resp = await fetch('/api/risk/tickers');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const list = data.tickers || [];
      tickerMeta = {};
      tickerEl.innerHTML = list.map(t => {
        tickerMeta[t.ticker] = t;
        return `<option value="${t.ticker}">${t.ticker}</option>`;
      }).join('');
      if (tickerMeta['BIAT']) tickerEl.value = 'BIAT';
      syncDateBounds();
    } catch (e) {
      statusEl.textContent = `Could not load tickers: ${e.message}`;
    }
  }

  tickerEl.addEventListener('change', syncDateBounds);

  async function runAnalysis() {
    const tkr = tickerEl.value;
    const dt = dateEl.value;
    const qs = dt ? `?date=${encodeURIComponent(dt)}` : '';
    runBtn.disabled = true;
    statusEl.textContent = `Running Anchored Cross-Attention + YOLO + Graph-RAG + Gemini for ${tkr} (${dt || 'latest'})...`;
    pdfBtn.style.display = 'none';

    try {
      const resp = await fetch(`/api/risk/${encodeURIComponent(tkr)}${qs}`);
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const r = data.risk_data || {};

      const annVol = Number(r.annualized_vol_pct || 0);
      const swing20d = annVol / 3.55;
      document.getElementById('kpiVol').textContent = `${annVol.toFixed(2)}%`;
      document.getElementById('kpiVolSub').textContent = `Est. 20d swing: ±${swing20d.toFixed(1)}%`;

      const vp = data.vol_percentile_data || {};
      const pctVal = Number(vp.percentile ?? 50);
      document.getElementById('kpiVolMarker').style.left = `${Math.max(0, Math.min(100, pctVal))}%`;
      document.getElementById('kpiVolPct').textContent =
        `${pctVal}th pct of history up to ${vp.as_of_date || data.as_of_date} (${vp.label || 'Normal'})`;

      const ddPct = (Number(r.calibrated_drawdown_prob || 0) * 100).toFixed(1);
      document.getElementById('kpiDd').textContent = `${ddPct}%`;
      document.getElementById('kpiTier').textContent = `${r.risk_tier || '—'} · ${r.market_regime || '—'}`;

      const deltaVal = Number(r.anchor_vs_residual_delta || 0);
      document.getElementById('kpiDelta').textContent = deltaVal.toFixed(2);
      document.getElementById('kpiDeltaSub').textContent =
        deltaVal < -0.01 ? 'Chart lowered risk vs. stats' : (deltaVal > 0.01 ? 'Chart raised risk vs. stats' : 'Neutral');

      const ro = data.realized_outcome || {};
      const strip = document.getElementById('outcomeStrip');
      strip.style.display = 'block';
      if (ro.available) {
        const actVol = Number(ro.realized_annualized_vol_pct || 0).toFixed(2);
        const actDd = ro.realized_dd_gt_5pct ? 'Yes (>5% drop)' : 'No (≤5%)';
        strip.innerHTML =
          `<b>20-Day Historical Outcome Verification:</b> Volatility: Predicted <b>${annVol.toFixed(2)}%</b> &rarr; Actual <b>${actVol}%</b> | Drop (&gt;5%): Predicted <b>${ddPct}%</b> &rarr; Actual: <b>${actDd}</b>`;
      } else {
        strip.innerHTML =
          `<span style="color:#cbd5e1;"><b>20-Day Outcome Verification:</b> Pending (selected date is within the last 20 trading days).</span>`;
      }

      const dets = data.yolo_detections || [];
      document.getElementById('yoloBadge').textContent = dets.length
        ? dets.map(d => `${d.pattern_name} (${Math.round(d.confidence * 100)}%)`).join(', ')
        : 'No verified pattern';

      const sep = data.annotated_chart_url.includes('?') ? '&' : '?';
      document.getElementById('riskChartImg').src = `${data.annotated_chart_url}${sep}t=${Date.now()}`;
      document.getElementById('vlmBadge').textContent = `${data.synthesis_model || 'fallback'} (${data.synthesis_source || ''})`;
      const rawNarr = (data.vlm_narrative || '')
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
        .replace(/\n/g, '<br>');
      document.getElementById('riskNarrative').innerHTML = rawNarr;

      const emp = (data.analog_data && data.analog_data.empirical_summary) || {};
      const poolRate = emp.drawdown_rate !== undefined ? (Number(emp.drawdown_rate) * 100).toFixed(1) : '—';
      const poolVol = emp.median_realized_vol !== undefined && emp.median_realized_vol !== null
        ? Number(emp.median_realized_vol).toFixed(4) : '—';
      document.getElementById('analogPoolSummary').textContent =
        `20-Analog Pool Drawdown Rate (>5%): ${poolRate}% | Median Log-Vol: ${poolVol}`;

      const analogs = (data.analog_data && data.analog_data.analogs) || [];
      document.getElementById('analogsBody').innerHTML = analogs.map(a => `
        <tr>
          <td><b>${a.ticker}</b></td>
          <td>${a.date}</td>
          <td>${Number(a.similarity).toFixed(4)}</td>
          <td>${Number(a.y_vol).toFixed(4)}</td>
          <td>${Number(a.y_dd) > 0.05 ? 'Yes (>5%)' : 'No (<=5%)'}</td>
        </tr>
      `).join('');

      const actions = (data.graph_data && data.graph_data.direct_corporate_actions) || [];
      document.getElementById('actionsBody').innerHTML = actions.slice(0, 6).map(ca => `
        <tr>
          <td>${ca.ex_date || '—'}</td>
          <td><b>${String(ca.type || '').toUpperCase()}</b></td>
          <td>${ca.value && String(ca.value) !== 'nan' ? ca.value : '—'}</td>
          <td>${String(ca.nature || 'Verified BVMT action').slice(0, 55)}</td>
        </tr>
      `).join('');

      pdfBtn.href = data.pdf_url;
      pdfBtn.style.display = 'inline-flex';
      resultsEl.style.display = 'block';
      statusEl.textContent = `Completed for ${tkr} (As of ${data.as_of_date})`;
    } catch (e) {
      statusEl.textContent = `Error: ${e.message}`;
    } finally {
      runBtn.disabled = false;
    }
  }

  runBtn.addEventListener('click', runAnalysis);
  loadTickers();
})();
