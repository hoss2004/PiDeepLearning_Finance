/* InvestIQ — page Assistant (module 9) : RAG sur les bulletins du CMF + Qwen local */
(() => {
  const {$, $$, esc, post, lireFlux, marche, anim} = IQ;
  anim.page(); anim.reveals();

  async function etat() {
    try {
      const e = await (await fetch('/api/assistant/etat')).json();
      const st = $('#aStatus');
      if (e.pret && e.llm) { st.className = 'astatus ok'; st.innerHTML = `<i></i>Prêt · ${esc(e.llm)} en local`; return; }
      st.className = 'astatus'; st.innerHTML = `<i></i>${e.erreur ? esc(e.erreur) : !e.llm ? 'Lancez Ollama pour activer l\'assistant' : 'Chargement de l\'index des bulletins…'}`;
    } catch (_) { $('#aStatus').innerHTML = '<i></i>Serveur injoignable'; }
    setTimeout(etat, 4000);
  }
  etat();

  marche().then(M => {
    const qs = [`Quel dividende la SFBT a-t-elle versé au titre de l'exercice ${M.dernier_exercice} ?`,
                `Quand le dividende de la BIAT a-t-il été mis en paiement ?`,
                `Poulina a-t-elle annoncé une augmentation de capital ?`];
    $('#aChips').innerHTML = qs.map(q => `<button class="chip" type="button">${esc(q)}</button>`).join('');
    $$('#aChips .chip').forEach(b => b.addEventListener('click', () => { $('#askInput').value = b.textContent; demander(); }));
  }).catch(() => {});

  $('#askForm').addEventListener('submit', e => { e.preventDefault(); demander(); });
  const q0 = new URLSearchParams(location.search).get('q');
  if (q0) { $('#askInput').value = q0; setTimeout(() => $('#askInput').focus(), 600); }

  async function demander() {
    const q = $('#askInput').value.trim(); if (!q) return;
    $('#askInput').value = '';
    const msgs = $('#msgs');
    msgs.insertAdjacentHTML('beforeend', `<div class="msg q">${esc(q)}</div>`);
    anim.entree([msgs.lastElementChild], {y: 10, d: .4});
    const a = document.createElement('div'); a.className = 'msg a'; a.innerHTML = '<span class="cursor"></span>'; msgs.appendChild(a); msgs.scrollTop = msgs.scrollHeight;
    const t0 = performance.now(); let txt = '', llm = '';
    try {
      const r = await post('/api/assistant', {question: q});
      if (!r.ok) { a.textContent = (await r.json()).detail; return; }
      await lireFlux(r, ev => {
        if (ev.type === 'sources') { llm = ev.llm; sources(ev.sources); }
        else { txt += ev.t; a.innerHTML = esc(txt).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>') + '<span class="cursor"></span>'; msgs.scrollTop = msgs.scrollHeight; }
      });
      a.innerHTML = esc(txt).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>') + `<span class="meta">${esc(llm)} · ${((performance.now() - t0) / 1000).toFixed(1)} s · à partir des extraits ci-contre</span>`;
    } catch (err) { a.textContent = 'Erreur : ' + err.message; }
  }
  function sources(src) {
    $('#chatSrc').innerHTML = `<span class="eyebrow">Extraits utilisés</span>` + (src.length ? src.map(s => `<div class="src"><div class="y"><span>[${s.n}] ${esc(s.societe)}</span><span class="note num">${s.score}</span></div><div class="ref" style="margin-top:2px">Bulletin du ${s.date} · page ${s.page}</div><q>${esc(s.texte)}</q></div>`).join('') : '<p class="note">Aucun extrait.</p>');
    anim.entree($$('#chatSrc .src'), {y: 14, stagger: .06});
  }
})();
