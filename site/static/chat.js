/* InvestIQ — l'assistant unique, présent sur toutes les pages.
   Il comprend la question, choisit le module (dividendes, liquidité, risque IA, actionnariat, contagion, macro BCT,
   portefeuille, bulletins), affiche la carte de données du module puis la réponse rédigée par le LLM. */
(() => {
  const {$, $$, fr, pct, esc, icon, lireFlux, post, G, reduit, toast} = IQ;
  const anime = !!G && !reduit;
  const ss = {get: (k, d) => { try { return JSON.parse(sessionStorage.getItem(k)) ?? d; } catch (_) { return d; } },
              set: (k, v) => { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch (_) {} }};
  const ROUTE_ICO = {dividende: '◆', liquidite: '≋', risque: '▲', actionnariat: '◎', contagion: '⇄', chocs: '⚡', cours: '▮',
                     macro: '◈', portefeuille: '◔', synthese: '✦', bulletins: '❑'};

  /* ---------- Gabarit ---------- */
  const racine = document.createElement('div');
  racine.className = 'ia';
  racine.innerHTML = `
    <button class="ia-launch" id="iaLaunch" type="button" aria-label="Ouvrir l'assistant InvestIQ" aria-expanded="false" aria-controls="iaPanel">
      <span class="ia-orb" aria-hidden="true"></span><span class="ia-launch-t">Demander à InvestIQ</span><kbd>Ctrl K</kbd>
    </button>
    <aside class="ia-panel" id="iaPanel" role="dialog" aria-label="Assistant InvestIQ" aria-modal="false" hidden>
      <header class="ia-head">
        <span class="ia-orb sm" aria-hidden="true"></span>
        <div><b>Assistant InvestIQ</b><small>Un seul assistant · FR · EN · عربي · Derja</small></div>
        <span class="ia-focus" id="iaFocus" hidden></span>
        <button class="ia-x" id="iaClear" type="button" title="Nouvelle conversation" aria-label="Nouvelle conversation"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/></svg></button>
        <button class="ia-x" id="iaClose" type="button" aria-label="Fermer l'assistant">${icon.x}</button>
      </header>
      <div class="ia-msgs" id="iaMsgs" aria-live="polite"></div>
      <form class="ia-ask" id="iaForm">
        <textarea id="iaQ" rows="1" placeholder="Posez n'importe quelle question : une action, un risque, l'économie, un portefeuille…" aria-label="Votre question"></textarea>
        <button class="ia-mic" id="iaMic" type="button" title="Dicter votre question" aria-label="Dicter votre question" hidden><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/></svg></button>
        <button class="ia-send" id="iaGo" type="submit" aria-label="Envoyer">${icon.arrow}</button>
      </form>
      <p class="ia-legal">InvestIQ informe, il ne conseille pas. Chaque réponse vient des modules et cite ses sources.</p>
    </aside>`;
  document.body.appendChild(racine);
  const panel = $('#iaPanel'), msgs = $('#iaMsgs'), q = $('#iaQ');
  let focus = ss.get('ia-focus', null), occupe = false;

  /* ---------- Ouverture / fermeture ---------- */
  function ouvrir() {
    if (!panel.hidden) { q.focus(); return; }
    panel.hidden = false; $('#iaLaunch').setAttribute('aria-expanded', 'true'); document.body.classList.add('ia-open');
    if (!msgs.children.length) accueil();
    if (anime) G.fromTo(panel, {x: 40, autoAlpha: 0}, {x: 0, autoAlpha: 1, duration: .45, ease: 'power3.out'});
    setTimeout(() => q.focus(), 60);
  }
  function fermer() {
    const fin = () => { panel.hidden = true; document.body.classList.remove('ia-open'); };
    $('#iaLaunch').setAttribute('aria-expanded', 'false');
    if (anime) G.to(panel, {x: 40, autoAlpha: 0, duration: .3, ease: 'power2.in', onComplete: fin}); else fin();
  }
  $('#iaLaunch').addEventListener('click', ouvrir);
  /* En descendant dans la page, le bouton se réduit à l'orbe pour ne pas cacher le contenu. */
  let yAvant = scrollY, tic = false;
  addEventListener('scroll', () => {
    if (tic) return; tic = true;
    requestAnimationFrame(() => {
      const y = scrollY;
      if (y < 300 || y < yAvant - 4) document.body.classList.remove('ia-mini');
      else if (y > yAvant + 4) document.body.classList.add('ia-mini');
      yAvant = y; tic = false;
    });
  }, {passive: true});
  $('#iaClose').addEventListener('click', fermer);
  $('#iaClear').addEventListener('click', () => { msgs.innerHTML = ''; ss.set('ia-hist', []); majFocus(null); accueil(); });
  addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); panel.hidden ? ouvrir() : fermer(); }
    if (e.key === 'Escape' && !panel.hidden) fermer();
  });

  function majFocus(f) {
    focus = f; ss.set('ia-focus', f);
    const el = $('#iaFocus');
    el.hidden = !f;
    if (f) el.innerHTML = `<span>Sujet :</span> ${esc(f.nom)} <button type="button" aria-label="Oublier ${esc(f.nom)}">${icon.x}</button>`;
    if (f) $('button', el).addEventListener('click', () => majFocus(null));
  }
  majFocus(focus);

  /* ---------- Accueil ---------- */
  function accueil() {
    const sug = ['Parle-moi de la SFBT', 'Si BIAT chute de 10 %, qui est touché ?', 'Combien de temps pour revendre 100 000 DT de Poulina ?',
                 'Quel est le risque de Attijari Bank ?', 'Qui sont les actionnaires de Délice Holding ?',
                 'J\'ai 50 000 dinars : un portefeuille de dividendes sans banques', 'Quel était le taux d\'inflation en 2025 ?',
                 'Quel dividende la SFBT a-t-elle voté au titre de 2024 ?'];
    const ctx = focus ? [`Parle-moi de ${focus.nom}`, `Qui détient ${focus.nom} ?`, `Quel est le risque de ${focus.nom} ?`] : [];
    const d = document.createElement('div');
    d.className = 'ia-hello';
    d.innerHTML = `<h3>Une question, <em>tous les modules</em>.</h3>
      <p>Je choisis le bon module, j'affiche ses chiffres et je vous explique la réponse avec ses sources.</p>
      <div class="ia-langs"><span>Écrivez en français, en anglais, en arabe ou en derja (arabizi) : je réponds dans votre langue.</span></div>
      <div class="ia-mods">${[['◆', 'Dividendes'], ['≋', 'Liquidité'], ['▲', 'Risque IA'], ['◎', 'Actionnariat'], ['⇄', 'Contagion'], ['◈', 'Macro BCT'], ['◔', 'Portefeuille'], ['❑', 'Bulletins CMF']]
        .map(([i, t]) => `<span><i>${i}</i>${t}</span>`).join('')}</div>
      <div class="ia-sugg">${ctx.concat(sug).slice(0, 5).map(s => `<button type="button" class="chip">${esc(s)}</button>`).join('')}
        ${[['tn', 'Derja', '9adech el dividende mte3 SFBT el 3am ejjey ?', 'ltr'], ['tn', 'Derja', 'Ken ta7et BIAT b 10 %, chkoun yetda5al ?', 'ltr'], ['ar', 'عربي', 'ما هي مخاطر سهم Attijari Bank؟', 'rtl']]
          .map(([l, n, s, d]) => `<button type="button" class="chip ia-chip-l" data-noi18n dir="${d}"><em>${n}</em>${esc(s)}</button>`).join('')}</div>`;
    msgs.appendChild(d);
    $$('.ia-sugg .chip', d).forEach(b => b.addEventListener('click', () => demander(b.lastChild.textContent || b.textContent)));
    if (anime) G.from($$('.ia-hello > *', d), {y: 14, autoAlpha: 0, duration: .5, stagger: .06, ease: 'power3.out', clearProps: 'all'});
  }

  /* ---------- Cartes de données (une par module) ---------- */
  const ton = t => ({pos: 'up', neg: 'down', neu: 'warn'}[t] || 'warn');
  const signe = v => v == null ? '—' : (v > 0 ? '+' : '') + fr(v, 1) + ' %';
  const niveau = n => ({LOW: 'faible', MODERATE: 'modéré', ELEVATED: 'élevé', MEDIUM: 'moyen', HIGH: 'élevé'}[n] || n || '—');
  function carteFiche(f, mod) {
    const d = f.dividende, l = f.liquidite, o = f.actionnariat, r = f.risque, mk = f.marche;
    const kp = [];
    if (mk && mk.dernier != null) kp.push(['Cours', `${fr(mk.dernier, 2)} DT`, mk.variation_an != null ? `<em class="${mk.variation_an >= 0 ? 'up' : 'down'}">${signe(mk.variation_an * 100)} 1 an</em>` : '']);
    if (d) kp.push(['Dividende prévu', `${fr(d.dividende_prevu)} DT`, `<em>${pct(d.rendement)} · ${esc(d.tendance)}</em>`]);
    if (l && l.scenarios.length) { const s = l.scenarios.find(x => x.montant === 50000) || l.scenarios[0]; kp.push([`Revendre ${Math.round(s.montant / 1000)} k DT`, `${s.seances_median} séance${s.seances_median > 1 ? 's' : ''}`, `<em>${fr(s.vendu_10, 0)} % en 10 séances</em>`]); }
    if (r) kp.push(['Risque IA', niveau(r.niveau), `<em>vol. ${fr(r.volatilite, 1)} %/an</em>`]);
    let corps = '';
    if (o && ['actionnariat', 'synthese'].includes(mod) && o.proprietaires.length)
      corps += `<div class="ia-sub">Qui la détient</div><div class="ia-bars">${o.proprietaires.slice(0, 5).map(p => `<div><span>${esc(p.nom)}</span><i style="--w:${Math.min(100, p.pct || 0)}%"></i><b>${p.pct != null ? fr(p.pct, 1) + ' %' : '—'}</b></div>`).join('')}</div>`;
    if (o && ['contagion', 'actionnariat'].includes(mod)) {
      const pc = Number(o.choc_pct ?? -10);
      corps += `<div class="ia-sub">Si ${esc(f.nom)} ${pc < 0 ? 'chute' : 'monte'} de ${String(Math.abs(pc)).replace('.', ',')} %</div>` + (o.contagion.length
        ? `<div class="ia-list">${o.contagion.map(c => `<a href="/action/${c.id}"><span>${esc(c.nom)}</span><small>${esc(c.lien)}</small><b class="down">${signe(c.effet)}</b></a>`).join('')}</div>`
        : `<p class="note">${o.nb_liees} société(s) cotée(s) liée(s), sans effet mesurable sur les chocs passés.</p>`) +
        (o.liees.length ? `<div class="ia-tags">${o.liees.map(x => `<a class="tag" href="/action/${x.id}">${esc(x.nom)}</a>`).join('')}</div>` : '');
    }
    if (o && mod === 'chocs' && o.chocs.length)
      corps += `<div class="ia-sub">Derniers chocs de cours</div><div class="ia-list">${o.chocs.map(c => `<div><span>${esc(c.date)} · ${esc(c.cause || '')}</span><b class="${c.sens === 'up' ? 'up' : 'down'}">${signe(c.ecart)}</b></div>`).join('')}</div>`;
    if (l && mod === 'liquidite')
      corps += `<div class="ia-sub">Temps pour revendre (plafond 15 % du volume)</div><div class="ia-list">${l.scenarios.map(s => `<div><span>${Math.round(s.montant).toLocaleString((window.IQ_LOC||'fr-FR'))} DT</span><small>${fr(s.vendu_1, 0)} % dès la 1re séance</small><b>${s.seances_median} séances</b></div>`).join('')}</div>`;
    if (d && mod === 'dividende' && d.previsions)
      corps += `<div class="ia-sub">Prévision du dividende</div><div class="ia-list">${d.previsions.map(p => `<div><span>Exercice ${p.exercice}</span><small>${fr(p.bas)} – ${fr(p.haut)}</small><b>${fr(p.central)} DT</b></div>`).join('')}</div>`;
    if (r && mod === 'risque')
      corps += `<div class="ia-sub">Risque IA sur ${r.horizon || 20} séances</div><div class="ia-list"><div><span>Probabilité de forte baisse</span><b>${pct(r.proba_baisse, 1)}</b></div><div><span>Régime de marché</span><b>${esc(r.regime)}</b></div><div><span>Liquidité</span><b>${esc(r.liquidite)}</b></div></div>`;
    if (mod === 'synthese' && f.verdict.length)
      corps += `<div class="ia-sub">Ce que disent les modules</div><ul class="ia-verdict">${f.verdict.map(v => `<li class="${ton(v.ton)}"><b>${esc(v.module)}</b>${esc(v.texte)}</li>`).join('')}</ul>`;
    return `<div class="ia-card"><div class="ia-card-h"><a href="/action/${f.isin}">${esc(f.nom)}</a><small>${esc(f.mnemo || '')} · ${f.modules.length + (f.risque ? 0 : 0)} modules</small></div>
      ${kp.length ? `<div class="ia-kpis">${kp.map(([a, b, c]) => `<div><small>${a}</small><b>${b}</b>${c}</div>`).join('')}</div>` : ''}${corps}</div>`;
  }
  function cartePortefeuille(D) {
    const P = D.pf, C = D.controle;
    return `<div class="ia-card"><div class="ia-card-h"><span>Portefeuille de ${Math.round(P.montant).toLocaleString((window.IQ_LOC||'fr-FR'))} DT</span><small>${esc(P.profil)} · ${esc(P.objectif)}</small></div>
      <div class="ia-kpis"><div><small>Rendement attendu</small><b>${pct(P.rendement_attendu)}</b></div><div><small>dont dividendes</small><b>${pct(P.dont_dividendes)}</b></div><div><small>Risque</small><b>${pct(P.risque)}</b></div></div>
      <div class="ia-bars">${P.lignes.slice(0, 8).map(l => `<a href="/action/${l.isin}"><span>${esc(l.nom)}</span><i style="--w:${Math.min(100, l.poids * 250)}%"></i><b>${pct(l.poids)}</b></a>`).join('')}</div>
      <div class="ia-sub">Contrôle croisé des modules</div><ul class="ia-verdict">${C.alertes.map(v => `<li class="${ton(v.ton)}"><b>${esc(v.module)}</b>${esc(v.texte)}</li>`).join('')}</ul></div>`;
  }

  function carteControle(D) {
    const C = D.controle, L = C.liquidite;
    return `<div class="ia-card"><div class="ia-card-h"><span>${Object.keys(D.noms).length} actions, ensemble</span><small>10 000 DT chacune</small></div>
      ${L ? `<div class="ia-kpis"><div><small>Revendu en 1 séance</small><b>${fr(L.vendu_1, 0)} %</b></div><div><small>en 10 séances</small><b>${fr(L.vendu_10, 0)} %</b></div><div><small>Plus lente</small><b style="font-size:13px">${esc(L.goulot || '—')}</b></div></div>` : ''}
      <div class="ia-list" style="margin-top:8px">${Object.entries(C.lignes).map(([i, x]) => `<a href="/action/${i}"><span>${esc(x.nom)}</span><small>${x.groupe ? 'groupe ' + esc(x.groupe) : ''}</small><b>${x.seances != null ? x.seances + ' séances' : '—'}${x.risque ? ' · ' + niveau(x.risque) : ''}</b></a>`).join('')}</div>
      <div class="ia-sub">Contrôle croisé des modules</div><ul class="ia-verdict">${C.alertes.map(v => `<li class="${ton(v.ton)}"><b>${esc(v.module)}</b>${esc(v.texte)}</li>`).join('')}</ul></div>`;
  }

  /* ---------- Conversation ---------- */
  function bulle(qui, html) {
    const d = document.createElement('div'); d.className = `ia-msg ${qui}`; d.innerHTML = html; msgs.appendChild(d);
    msgs.scrollTop = msgs.scrollHeight; return d;
  }
  function md(t) {           // gras et listes simples
    return esc(t).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/^\s*[*-]\s+/gm, '• ').replace(/\[(\d)\]/g, '<sup>$1</sup>');
  }
  async function demander(texte) {
    texte = (texte || '').trim(); if (!texte || occupe) return;
    ouvrir(); occupe = true; $('#iaGo').disabled = true;
    $('.ia-hello', msgs)?.remove();
    bulle('moi', esc(texte)).dir = 'auto'; q.value = ''; q.style.height = '';
    const b = bulle('ia', `<div class="ia-route"><span class="ia-dots"><i></i><i></i><i></i></span> Je cherche le bon module…</div><div class="ia-zone"></div><div class="ia-txt" dir="auto"></div><div class="ia-foot"></div>`);
    const zone = $('.ia-zone', b), txt = $('.ia-txt', b), foot = $('.ia-foot', b), route = $('.ia-route', b);
    let brut = '', repLang = IQ.langue || 'fr';
    try {
      const r = await post('/api/chat', {question: texte, focus: focus && focus.isin, langue: IQ.langue || 'fr'});
      if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || 'Le serveur ne répond pas.'); }
      await lireFlux(r, e => {
        if (e.type === 'route') {
          if (e.langue) repLang = e.langue;
          route.innerHTML = `<span class="ia-badge"><i>${ROUTE_ICO[e.module] || '•'}</i>${esc(e.module_nom)}</span>${e.nom ? `<span class="ia-badge ghost">${esc(e.nom)}</span>` : ''}${e.langue && e.langue !== (IQ.langue || 'fr') ? `<span class="ia-badge lang" data-noi18n>${{fr: 'FR', en: 'EN', ar: 'عربي', tn: 'Derja'}[e.langue] || e.langue}</span>` : ''}<span class="ia-step"><span class="ia-dots"><i></i><i></i><i></i></span></span>`;
          if (e.isin) majFocus({isin: e.isin, nom: e.nom});
          if (anime) G.from($$('.ia-badge', route), {scale: .8, autoAlpha: 0, duration: .35, stagger: .08, ease: 'back.out(2)'});
        } else if (e.type === 'etape') {
          const s = $('.ia-step', route); if (s) s.innerHTML = `<span class="ia-dots"><i></i><i></i><i></i></span> ${esc(e.t)}`;
        } else if (e.type === 'carte') {
          zone.insertAdjacentHTML('beforeend', e.carte === 'portefeuille' ? cartePortefeuille(e.data) : e.carte === 'controle' ? carteControle(e.data) : carteFiche(e.data, e.carte));
          if (anime) { const c = zone.lastElementChild; G.from(c, {y: 16, autoAlpha: 0, duration: .5, ease: 'power3.out', clearProps: 'all'});
            G.from($$('.ia-bars i', c), {scaleX: 0, transformOrigin: 'left', duration: .8, stagger: .05, ease: 'power3.out', clearProps: 'transform'}); }
        } else if (e.type === 'sources') {
          if (e.sources.length) foot.insertAdjacentHTML('beforeend', `<details class="ia-src"><summary>${icon.doc} ${e.sources.length} source${e.sources.length > 1 ? 's' : ''}</summary>${e.sources.map((s, i) => `<div><b>[${i + 1}] ${esc(s.titre)}${s.page ? ` · p. ${s.page}` : ''}</b><p>${esc(s.texte)}</p></div>`).join('')}</details>`);
        } else if (e.type === 'texte') {
          const s = $('.ia-step', route); if (s) s.remove();
          brut += e.t; txt.innerHTML = md(brut) + '<span class="ia-caret"></span>';
        } else if (e.type === 'lien') {
          foot.insertAdjacentHTML('beforeend', `<a class="ia-link" href="${esc(e.href)}">${esc(e.texte)} ${icon.arrow}</a>`);
        } else if (e.type === 'note') {
          zone.insertAdjacentHTML('beforeend', `<p class="ia-note">${esc(e.t)}</p>`);
        } else if (e.type === 'moteur') {
          if (e.nom === 'Gemini') route.insertAdjacentHTML('beforeend', `<span class="ia-badge ghost" data-noi18n title="Gemini">✦ Gemini</span>`);
        } else if (e.type === 'erreur') {
          txt.insertAdjacentHTML('beforeend', `<p class="ia-err">${esc(e.t)}</p>`);
        } else if (e.type === 'fin') {
          route.insertAdjacentHTML('beforeend', `<span class="ia-time">${fr(e.duree, 1)} s</span>`);
        }
        msgs.scrollTop = msgs.scrollHeight;
      });
    } catch (err) {
      txt.innerHTML = `<p class="ia-err">${esc(err.message || 'Le serveur ne répond pas.')}</p>`;
    } finally {
      $('.ia-caret', txt)?.remove(); $('.ia-step', route)?.remove();
      if ('speechSynthesis' in window && brut.trim()) {
        const cleanSpeech = brut.replace(/\*\*/g, '').replace(/\[(\d+)\]/g, '').replace(/\s+/g, ' ').trim();
        foot.insertAdjacentHTML('afterbegin', `<button type="button" class="ia-speak" data-lang="${esc(repLang)}" data-speech="${esc(cleanSpeech)}" title="Écouter la réponse"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.5 5.5a9 9 0 0 1 0 13"/></svg><span>Écouter</span></button>`);
      }
      occupe = false; $('#iaGo').disabled = false;
      const H = ss.get('ia-hist', []); H.push({q: texte, html: b.innerHTML}); ss.set('ia-hist', H.slice(-12));
    }
  }

  /* ---------- Voix : dictée (STT) & lecture audio (TTS) ---------- */
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const micBtn = $('#iaMic');
  let rec = null, listening = false;
  const VOICE_LOC = {fr: 'fr-FR', en: 'en-US', ar: 'ar-TN', tn: 'fr-FR'};
  if (SR && micBtn) {
    micBtn.hidden = false;
    micBtn.addEventListener('click', () => {
      if (listening && rec) { rec.stop(); return; }
      if (occupe) return;
      rec = new SR();
      rec.lang = VOICE_LOC[IQ.langue] || 'fr-FR';
      rec.interimResults = true;
      rec.maxAlternatives = 1;
      let finalTxt = '';
      rec.onstart = () => { listening = true; micBtn.classList.add('on'); q.placeholder = 'Parlez maintenant…'; };
      rec.onresult = ev => {
        let interim = '';
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const t = ev.results[i][0].transcript;
          if (ev.results[i].isFinal) finalTxt += t; else interim += t;
        }
        q.value = (finalTxt + interim).trim();
        q.style.height = ''; q.style.height = Math.min(q.scrollHeight, 140) + 'px';
      };
      rec.onerror = ev => {
        if (ev.error !== 'aborted') toast?.('Micro indisponible (' + ev.error + ').');
      };
      rec.onend = () => {
        listening = false; micBtn.classList.remove('on');
        q.placeholder = "Posez n'importe quelle question : une action, un risque, l'économie, un portefeuille…";
        if (finalTxt.trim()) demander(finalTxt.trim());
      };
      try { rec.start(); } catch (_) { listening = false; micBtn.classList.remove('on'); }
    });
  }

  let activeSpeakBtn = null;
  function stopSpeech() {
    if ('speechSynthesis' in window) speechSynthesis.cancel();
    if (activeSpeakBtn) {
      activeSpeakBtn.classList.remove('on');
      const sp = $('span', activeSpeakBtn); if (sp) sp.textContent = 'Écouter';
      activeSpeakBtn = null;
    }
  }
  msgs.addEventListener('click', e => {
    const btn = e.target.closest('.ia-speak');
    if (!btn || !('speechSynthesis' in window)) return;
    if (btn === activeSpeakBtn) { stopSpeech(); return; }
    stopSpeech();
    const u = new SpeechSynthesisUtterance(btn.dataset.speech || '');
    u.lang = VOICE_LOC[btn.dataset.lang] || 'fr-FR';
    activeSpeakBtn = btn;
    btn.classList.add('on');
    const sp = $('span', btn); if (sp) sp.textContent = 'Arrêter';
    u.onend = u.onerror = () => { if (activeSpeakBtn === btn) stopSpeech(); };
    speechSynthesis.speak(u);
  });
  $('#iaClose').addEventListener('click', stopSpeech);
  $('#iaClear').addEventListener('click', stopSpeech);
  $('#iaForm').addEventListener('submit', e => { e.preventDefault(); demander(q.value); });
  q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); demander(q.value); } });
  q.addEventListener('input', () => { q.style.height = ''; q.style.height = Math.min(q.scrollHeight, 140) + 'px'; });

  /* La conversation suit l'utilisateur d'une page à l'autre */
  const H = ss.get('ia-hist', []);
  H.forEach(h => { bulle('moi', esc(h.q)); bulle('ia', h.html); });
  const u = new URLSearchParams(location.search);
  if (u.get('q')) demander(u.get('q')); else if (ss.get('ia-ouvert', false) || u.has('chat')) ouvrir();
  addEventListener('pagehide', () => ss.set('ia-ouvert', !panel.hidden));

  /* Les pages peuvent poser une question ou fixer le sujet : IQ.chat.demander('…'), IQ.chat.sujet(isin, nom) */
  document.addEventListener('click', e => {
    const a = e.target.closest('[data-ask]'); if (!a) return;
    e.preventDefault(); demander(a.dataset.ask);
  });
  IQ.chat = {ouvrir, fermer, demander, sujet: (isin, nom) => majFocus({isin, nom})};
})();
