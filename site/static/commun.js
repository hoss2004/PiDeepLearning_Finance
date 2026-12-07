/* InvestIQ — code partagé : en-tête, pied de page, recherche, sélection, animations GSAP */
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const fr = (v, d = 3) => v == null ? '—' : v.toLocaleString((window.IQ_LOC||'fr-FR'), {minimumFractionDigits: d, maximumFractionDigits: d});
  const pct = (v, d = 1) => v == null ? '—' : (v * 100).toLocaleString((window.IQ_LOC||'fr-FR'), {minimumFractionDigits: d, maximumFractionDigits: d}) + ' %';
  const dt = v => v == null ? '—' : Math.round(v).toLocaleString((window.IQ_LOC||'fr-FR')) + ' DT';
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const norm = s => String(s).normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
  const reduit = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const G = window.gsap || null;
  const I18N = window.IQ_I18N || {langue: 'fr', LANGS: {}, t: x => x, changer() {}};
  const t = I18N.t;
  if (G && window.ScrollTrigger) G.registerPlugin(ScrollTrigger);

  const icon = {
    up: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 17l6-6 4 4 6-7"/><path d="M14 8h6v6"/></svg>',
    warn: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 8v5M12 17h.01"/><circle cx="12" cy="12" r="9"/></svg>',
    down: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7l6 6 4-4 6 7"/><path d="M14 16h6v-6"/></svg>',
    flat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 12h14"/></svg>',
    plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
    chat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M4 5h16v11H9l-5 4z"/></svg>',
    x: '<svg viewBox="0 0 24 24" width="10" height="10" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>',
    arrow: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
    search: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
    doc: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/></svg>',
    pie: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M12 3v9h9a9 9 0 1 1-9-9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7"/></svg>',
  };
  const logo = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="12" width="4" height="9" rx="2" fill="#8b6cff"/><rect x="10" y="7" width="4" height="14" rx="2" fill="#b9a6ff"/><rect x="17" y="3" width="4" height="18" rx="2" fill="currentColor"/></svg>';

  /* Les 9 modules de la présentation « Investigate Phase » (arbre des objectifs). */
  const MODULES = [
    {n: 1, pilier: 'Documents', titre: 'Extraire et valider les données financières', court: 'Lire un rapport',
     etat: 'ok', etat_txt: 'Disponible', lien: '/documents',
     objectif: 'Lire les indicateurs trimestriels publiés par les sociétés cotées, vérifier chaque chiffre et l\'expliquer en langage simple.',
     modeles: ['LayoutLMv3 (image + texte + position) pour lire les tableaux des indicateurs trimestriels', 'Règles comptables (sommes des lignes = totaux) pour vérifier les chiffres et créer les données d\'entraînement', 'LLM ancré sur les chiffres lus, chaque nombre de son texte vérifié', 'PaddleOCR et Table Transformer (TATR) pour les rapports scannés et les états financiers'],
     apporte: ['Les chiffres clés de chaque rapport trimestriel (2 009 PDF, 87 sociétés, 2019–2026)', 'Une explication en langage simple, sans chiffre inventé', 'Les dividendes votés, lus dans 33 637 extraits de bulletins'],
     nourrit: [2, 6, 8], deja: 'Déposez le PDF d\'indicateurs trimestriels d\'une société : InvestIQ en tire les chiffres clés, vérifiés, et une explication simple.'},
    {n: 2, pilier: 'Marché', titre: 'Liquidité et risques de négociation', court: 'Mesurer la liquidité',
     etat: 'ok', etat_txt: 'Disponible',
     objectif: 'Estimer le temps nécessaire pour vendre des actions et la part qui pourrait être vendue selon le volume des échanges.',
     modeles: ['Prévision des volumes échangés', 'Analyse de la fréquence des échanges et de la volatilité', 'Simulations de différents délais de vente'],
     apporte: ['Comparer les chances de vente sur 1, 5 et 10 séances', 'Repérer les positions les plus lentes et leur impact potentiel'],
     nourrit: [7], deja: 'Analyse disponible pour 71 actions, à partir des données BVMT du 27 octobre 2026.'},
    {n: 3, pilier: 'Marché', titre: 'Contagion par l\'actionnariat', court: 'Liens d\'actionnariat',
     etat: 'ok', etat_txt: 'Disponible', lien: '/actionnariat',
     objectif: 'Détecter les risques de contagion financière qui passent par les liens d\'actionnariat entre sociétés cotées.',
     modeles: ['Graphe de 13 567 entités et 53 073 liens datés (BVMT, CMF, JORT, rapports annuels lus par LLM)', 'Étude d\'événements sur les chocs 2004–2026 : part transmise selon le type de lien', 'Cause de chaque choc lue par un LLM dans les documents du jour, citation vérifiée', 'Assistant RAG à outils (Ollama ou Groq) qui cite ses sources'],
     apporte: ['Voir qui détient qui, avec le document qui le prouve', 'Prévoir l\'effet d\'une chute sur les sociétés cotées liées', 'Comprendre pourquoi un cours a bougé'],
     nourrit: [7], deja: 'Fiche de chaque société, chemins entre deux sociétés, prévision de contagion, chocs de cours et leur cause.'},
    {n: 4, pilier: 'Marché', titre: 'Macroéconomie et signaux de la BCT', court: 'Indicateurs BCT',
     etat: 'ok', etat_txt: 'Disponible', lien: '/macro',
     objectif: 'Suivre les changements macroéconomiques et les signaux de la Banque centrale de Tunisie.',
     modeles: ['PaddleOCR-VL pour structurer le Rapport Annuel BCT 2025 (texte, tableaux, graphiques)', 'BAAI/bge-m3 avec routage en 2 étapes (textes/tableaux puis graphiques)', 'Qwen2.5 avec audit numérique et ancrage des preuves', 'Synthèse PDF exécutive automatisée (ReportLab + Matplotlib)'],
     apporte: ['Des réponses vérifiées issues du Rapport Annuel BCT 2025 avec citation de page', 'Un lexique macroéconomique clair et accessible', 'Le rapport exécutif PDF 2025 téléchargeable en un clic'],
     nourrit: [6, 7], deja: 'Questions sur l\'économie tunisienne, vérifiées dans le Rapport Annuel 2025 de la BCT, et synthèse PDF.'},
    {n: 5, pilier: 'Marché', titre: 'Sentiment des médias financiers', court: 'Sentiment des médias',
     etat: 'dev', etat_txt: 'Bientôt',
     objectif: 'Analyser le sentiment des médias financiers et repérer les signaux de marché, en derja, en français et en arabe.',
     modeles: ['Whisper pour la transcription (derja, français, arabe)', 'wav2vec 2.0 ou TuniSpeech pour le ton et la prosodie', 'CamemBERT et AraBERT pour le sentiment des transcriptions', 'ViT pour les expressions du visage'],
     apporte: ['Mesurer le ton des émissions et articles sur une société', 'Repérer tôt les signaux qui précèdent un mouvement'],
     nourrit: [7, 9]},
    {n: 6, pilier: 'Rendement', titre: 'Prévoir les dividendes et les rendements', court: 'Prévoir le dividende',
     etat: 'ok', etat_txt: 'Disponible', lien: '/dividendes',
     objectif: 'Prévoir le dividende par action de chaque société cotée, de 1 à 5 ans, avec une fourchette et les documents qui le justifient.',
     modeles: ['LightGBM ou XGBoost pour la classe du dividende', 'TATR pour les tableaux des états financiers', 'RAG (e5 + FAISS) et Qwen2.5-3B pour lire le dividende voté'],
     apporte: ['Le dividende prévu de chaque action, de 1 à 5 ans', 'Une fourchette et un niveau de confiance', 'Les sources : le bulletin et la phrase qui prouvent chaque dividende'],
     nourrit: [7, 9]},
    {n: 7, pilier: 'Rendement', titre: 'Diversifier le portefeuille', court: 'Construire un portefeuille',
     etat: 'ok', etat_txt: 'Disponible', lien: '/portefeuille',
     objectif: 'Répartir un montant entre plusieurs actions en tenant compte du risque et des dividendes prévus.',
     modeles: ['Optimisation moyenne-variance (Markowitz)', 'Black-Litterman, avec les dividendes prévus comme opinions', 'LSTM pour la prévision des rendements', 'PaddleOCR pour lire un relevé de courtier', 'LLM + RAG pour comprendre la demande et expliquer'],
     apporte: ['Un portefeuille pour votre montant et votre profil', 'Les dividendes attendus année par année', 'Une explication vérifiée et une veille des risques'],
     nourrit: [9]},
    {n: 8, pilier: 'Conseiller', titre: 'Conformité charia et durabilité', court: 'Filtre charia et ESG',
     etat: 'dev', etat_txt: 'Bientôt',
     objectif: 'Évaluer la conformité à la charia (activité, endettement) et les critères de durabilité de chaque société.',
     modeles: ['Filtre charia par règles sur les ratios de dette et l\'activité', 'CamemBERT et AraBERT pour la grille ESG', 'TATR pour les tableaux de ratios'],
     apporte: ['Savoir si une action est conforme, avec la raison', 'Le montant de dividende à purifier', 'Exclure ces actions du portefeuille en un clic'],
     nourrit: [7]},
    {n: 9, pilier: 'Conseiller', titre: 'Assistant conversationnel multilingue', court: 'Assistant multilingue',
     etat: 'ok', etat_txt: 'Disponible', lien: '/?chat=1',
     objectif: 'Répondre à vos questions en derja, en arabe, en français ou en anglais, en s\'appuyant sur les autres outils et en citant ses sources.',
     modeles: ['Gemini pour la derja et la rédaction des réponses', 'Qwen2.5 en local (Ollama) quand Gemini n\'est pas joignable', 'Routage de chaque question vers le bon outil : dividendes, marché, actionnariat, économie, portefeuille', 'RAG sur 33 637 extraits du CMF, sources citées'],
     apporte: ['Poser une question avec vos mots, dans votre langue', 'Une réponse qui cite le bulletin officiel'],
     nourrit: []},
  ];
  const lienModule = m => m.lien || `/module/${m.n}`;

  /* ---------------- Sélection (panier) partagée entre les pages ---------------- */
  const memo = {get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (_) { return d; } },
                set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) {} }};
  const panier = {
    liste: () => memo.get('iq-panier', []),
    contient: isin => panier.liste().includes(isin),
    basculer(isin, nom) {
      const L = panier.liste(), i = L.indexOf(isin);
      if (i >= 0) { L.splice(i, 1); toast(`${nom || isin} retirée de votre sélection`); }
      else { L.push(isin); toast(`${nom || isin} ajoutée à votre sélection`); }
      memo.set('iq-panier', L); majPanier(); document.dispatchEvent(new CustomEvent('iq:panier'));
    },
    fixer(L) { memo.set('iq-panier', L); majPanier(); document.dispatchEvent(new CustomEvent('iq:panier')); },
  };
  function majPanier() {
    const n = panier.liste().length, el = $('#panierN');
    if (!el) return;
    el.textContent = n; el.parentElement.style.display = n ? '' : 'none';
  }

  /* ---------------- Toast ---------------- */
  function toast(t) {
    let el = $('#toast');
    if (!el) { el = document.createElement('div'); el.id = 'toast'; el.className = 'toast'; el.setAttribute('role', 'status'); document.body.appendChild(el); }
    el.textContent = t; el.classList.add('on'); clearTimeout(toast.t); toast.t = setTimeout(() => el.classList.remove('on'), 2400);
  }

  /* ---------------- En-tête et pied de page ---------------- */
  const PAGES = [['/', 'Accueil'], ['/marche', 'Marché'], ['/dividendes', 'Dividendes'], ['/portefeuille', 'Portefeuille'],
                 ['/risk', 'Risque IA'], ['/documents', 'Rapports'], ['/actionnariat', 'Actionnariat'], ['/macro', 'Économie'], ['/#plateforme', 'Plateforme']];
  function entete() {
    const h = $('#header'); if (!h) return;
    const ici = location.pathname.replace(/\/$/, '') || '/';
    h.className = 'header' + (document.body.dataset.page === 'accueil' ? '' : ' solid');
    h.innerHTML = `
      <a href="/" class="logo" aria-label="InvestIQ, accueil">${logo} InvestIQ</a>
      <nav class="nav" id="nav" aria-label="Navigation principale">
        ${PAGES.map(([u, t, m]) => `<a href="${u}" class="${u === ici || (u.startsWith('/#') && ici.startsWith('/module')) || (u === '/marche' && ici.startsWith('/action/')) ? 'on' : ''}">${t}${m ? `<span class="m">${m}</span>` : ''}</a>`).join('')}
      </nav>
      <div class="cta">
        <a href="/portefeuille" class="btn btn-ghost btn-sm panier-btn" style="display:none" aria-label="Ma sélection">Sélection <span class="n" id="panierN">0</span></a>
        <button type="button" class="theme-sw" id="themeSw" aria-label="Changer de thème" title="Changer de thème">
          <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
          <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M20.5 14.5A8.5 8.5 0 1 1 9.5 3.5a7 7 0 0 0 11 11z"/></svg>
        </button>
        <div class="lang-sw" role="group" aria-label="Langue">${Object.entries(I18N.LANGS).map(([k, v]) => `<button type="button" data-lang="${k}" lang="${k}" class="${k === I18N.langue ? 'on' : ''}" title="${v.nom}" data-noi18n>${v.c}</button>`).join('')}</div>
        <button type="button" class="btn btn-solid btn-sm" id="hdrAsk">${icon.chat} Demander</button>
        <button class="burger" id="burger" aria-label="Ouvrir le menu" aria-expanded="false" aria-controls="nav">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 7h16M4 12h16M4 17h16"/></svg>
        </button>
      </div>`;
    majPanier();
    $('#hdrAsk').addEventListener('click', () => IQ.chat && IQ.chat.ouvrir());
    $$('.lang-sw button', h).forEach(b => b.addEventListener('click', () => I18N.changer(b.dataset.lang)));
    $('#themeSw').addEventListener('click', () => {
      const r = document.documentElement, clair = r.getAttribute('data-theme') !== 'light';
      r.classList.add('theme-anim');
      if (clair) r.setAttribute('data-theme', 'light'); else r.removeAttribute('data-theme');
      try { localStorage.setItem('iq-theme', clair ? 'light' : 'dark'); } catch (_) {}
      document.dispatchEvent(new CustomEvent('iq:theme', {detail: clair ? 'light' : 'dark'}));
      setTimeout(() => r.classList.remove('theme-anim'), 450);
    });
    $('#burger').addEventListener('click', () => { const o = document.body.classList.toggle('menu'); $('#burger').setAttribute('aria-expanded', o); });
    addEventListener('keydown', e => { if (e.key === 'Escape') document.body.classList.remove('menu'); });
    if (document.body.dataset.page === 'accueil') {
      const f = () => h.classList.toggle('scrolled', scrollY > 40); f(); addEventListener('scroll', f, {passive: true});
    }
    /* Barre de lecture : montre où l'on en est dans la page */
    const barre = document.createElement('div'); barre.className = 'read-bar'; barre.setAttribute('aria-hidden', 'true');
    document.body.appendChild(barre);
    const lu = () => { const max = document.documentElement.scrollHeight - innerHeight;
      barre.style.setProperty('--lu', max > 0 ? Math.min(1, scrollY / max).toFixed(4) : 0); };
    lu(); addEventListener('scroll', lu, {passive: true}); addEventListener('resize', lu);
  }
  function pied() {
    const f = $('#footer'); if (!f) return;
    f.innerHTML = `<div class="wrap"><div class="cols">
      <div><a href="/" class="logo">${logo} InvestIQ</a><p style="margin-top:14px;max-width:30ch;color:var(--muted)">Comprendre la Bourse de Tunis avant d'investir. Projet Smart Investment.</p></div>
      <div><h5>En ligne</h5><ul><li><a href="/dividendes">Prévoir un dividende</a></li><li><a href="/portefeuille">Construire un portefeuille</a></li><li><a href="/marche">Suivre le marché</a></li><li><a href="/marche">Fiches 360° des actions</a></li><li><a href="/macro">Analyser la macro (BCT)</a></li><li><a href="/actionnariat">Explorer l'actionnariat</a></li><li><a href="/documents">Comprendre un rapport</a></li></ul></div>
      <div><h5>Modules</h5><ul>${MODULES.slice(0, 5).map(m => `<li><a href="${lienModule(m)}">${esc(m.court)}</a></li>`).join('')}</ul></div>
      <div><h5>&nbsp;</h5><ul>${MODULES.slice(5).map(m => `<li><a href="${lienModule(m)}">${esc(m.court)}</a></li>`).join('')}</ul></div>
    </div><div class="base"><span>InvestIQ informe, il ne conseille pas. La décision d'investir vous appartient.</span><span>Sources : BVMT · CMF · BCT · cours au <span id="dateCours">31/12/2025</span></span></div></div>`;
  }

  /* ---------------- Données du marché (une seule requête par page) ---------------- */
  let _marche;
  const marche = () => _marche ||= fetch('/api/marche').then(r => { if (!r.ok) throw new Error('serveur'); return r.json(); })
    .then(M => { const d = $('#dateCours'); if (d) d.textContent = M.date_cours; return M; });

  /* ---------------- Recherche d'une action (réutilisable) ---------------- */
  function recherche(root, surChoix) {
    const input = $('input', root), box = $('.suggest', root), go = $('.go-btn', root);
    let sel = -1, res = [], M = null;
    marche().then(m => { M = m; }).catch(() => {});
    const chercher = t => {
      if (!M) return [];
      const n = norm(t.trim()), prev = new Map(M.actions.map(a => [a.isin, a]));
      const tous = M.toutes_cotees.map(x => prev.get(x.isin) || {isin: x.isin, nom: x.nom, sans: true});
      const L = n ? tous.filter(a => norm(a.nom).includes(n) || norm(a.isin).includes(n)) : M.actions.slice(0, 8);
      return L.sort((a, b) => (!!a.sans - !!b.sans) || (norm(a.nom).indexOf(n) - norm(b.nom).indexOf(n))).slice(0, 9);
    };
    const rendre = () => {
      res = chercher(input.value);
      box.innerHTML = !M ? '<div class="note" style="padding:12px 14px">Chargement des actions…</div>' : !res.length ? '<div class="note" style="padding:12px 14px">Aucune action trouvée.</div>'
        : res.map((a, i) => `<button type="button" role="option" class="${i === sel ? 'sel' : ''} ${a.sans ? 'off' : ''}" data-i="${i}">
          <span>${esc(a.nom)}</span><span class="meta">${a.sans ? 'pas de dividende récent' : `prévu ${fr(a.dividende_prevu)} DT · ${pct(a.rendement)}`}</span></button>`).join('');
      box.classList.add('open'); root.setAttribute('aria-expanded', 'true');
      $$('button', box).forEach(b => b.addEventListener('mousedown', e => { e.preventDefault(); choisir(+b.dataset.i); }));
    };
    const fermer = () => { box.classList.remove('open'); root.setAttribute('aria-expanded', 'false'); sel = -1; };
    const choisir = i => {
      const a = res[i]; if (!a) return;
      if (a.sans) { toast(`${a.nom} : aucun dividende récent, pas de prévision possible.`); return; }
      input.value = a.nom; fermer(); input.blur(); surChoix(a.isin, a.nom);
    };
    input.addEventListener('input', () => { sel = -1; rendre(); });
    input.addEventListener('focus', rendre);
    input.addEventListener('blur', () => setTimeout(fermer, 120));
    input.addEventListener('keydown', e => {
      if (e.key === 'ArrowDown') { sel = Math.min(sel + 1, res.length - 1); rendre(); e.preventDefault(); }
      if (e.key === 'ArrowUp') { sel = Math.max(sel - 1, 0); rendre(); e.preventDefault(); }
      if (e.key === 'Enter') { res = chercher(input.value); choisir(sel >= 0 ? sel : 0); e.preventDefault(); }
      if (e.key === 'Escape') fermer();
    });
    if (go) go.addEventListener('click', () => { res = chercher(input.value); choisir(0); });
  }
  const htmlRecherche = (ph = 'Cherchez une action : BNA, SFBT, Amen Bank…') => `
    <div class="search" role="combobox" aria-expanded="false" aria-haspopup="listbox">
      <div class="search-box">${icon.search}
        <input type="search" autocomplete="off" placeholder="${ph}" aria-label="Chercher une action">
        <button class="btn btn-accent go-btn" type="button">Prévoir ${icon.arrow}</button>
      </div>
      <div class="suggest" role="listbox"></div>
    </div>`;

  /* ---------------- Flux NDJSON (réponses du LLM) ---------------- */
  async function lireFlux(r, surEvt) {
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    while (true) {
      const {value, done} = await rd.read(); if (done) break;
      buf += dec.decode(value, {stream: true});
      let k; while ((k = buf.indexOf('\n')) >= 0) { const ln = buf.slice(0, k); buf = buf.slice(k + 1); if (ln.trim()) surEvt(JSON.parse(ln)); }
    }
  }
  const post = (u, body) => fetch(u, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});

  /* ---------------- Animations GSAP ---------------- */
  const anim = {
    actif: !!G && !reduit,
    /* Apparition au défilement : éléments [data-reveal], par lots. */
    reveals(scope = document) {
      if (!anim.actif || !window.ScrollTrigger) return;
      const els = $$('[data-reveal]:not(.rv)', scope); if (!els.length) return;
      els.forEach(e => e.classList.add('rv'));
      G.set(els, {autoAlpha: 0, y: 34});
      ScrollTrigger.batch(els, {start: 'top 90%', once: true,
        onEnter: b => G.to(b, {autoAlpha: 1, y: 0, duration: .9, ease: 'power3.out', stagger: .08, overwrite: true})});
    },
    /* Compteurs : data-to="1727" data-dec="1" */
    compteurs(scope = document) {
      $$('[data-to]', scope).forEach(el => {
        const fin = +el.dataset.to, dec = +(el.dataset.dec || 0), fmt = v => v.toLocaleString((window.IQ_LOC||'fr-FR'), {minimumFractionDigits: dec, maximumFractionDigits: dec});
        if (!anim.actif || !window.ScrollTrigger) { el.textContent = fmt(fin); return; }
        const o = {v: 0}; el.textContent = fmt(0);
        G.to(o, {v: fin, duration: 1.8, ease: 'power2.out', onUpdate: () => { el.textContent = fmt(o.v); },
          scrollTrigger: {trigger: el, start: 'top 92%', once: true}});
      });
    },
    /* Entrée d'un bloc rendu dynamiquement */
    entree(cible, opts = {}) {
      if (!anim.actif) return;
      const enfants = typeof cible === 'string' ? $$(cible) : cible;
      if (!enfants || !enfants.length) return;
      G.from(enfants, {autoAlpha: 0, y: opts.y ?? 18, duration: opts.d ?? .6, ease: 'power3.out', stagger: opts.stagger ?? .05, clearProps: 'transform,opacity,visibility'});
    },
    /* Entrée de la page (contenu au-dessus de la ligne de flottaison) */
    page() {
      if (!anim.actif) return;
      const tl = G.timeline({defaults: {ease: 'power3.out'}});
      tl.from('#header', {y: -30, autoAlpha: 0, duration: .7})
        .from('.page-head [data-in]', {y: 30, autoAlpha: 0, duration: .9, stagger: .09, clearProps: 'transform,opacity,visibility'}, '-=.4');
      return tl;
    },
    /* Transition entre pages : un voile qui couvre puis découvre */
    transitions() {
      if (!anim.actif) return;
      const v = document.createElement('div'); v.className = 'curtain'; document.body.appendChild(v);
      document.addEventListener('click', e => {
        const a = e.target.closest('a[href]');
        // Clic déjà pris en charge (ex. lien « Demander à l'assistant » qui pose la question sur place) : pas de navigation.
        if (!a || e.defaultPrevented || a.hasAttribute('data-ask') || e.metaKey || e.ctrlKey || e.shiftKey || a.target === '_blank') return;
        const u = new URL(a.href, location.href);
        if (u.origin !== location.origin || u.pathname.startsWith('/api') || (u.pathname === location.pathname && u.hash)) return;
        e.preventDefault();
        G.to(v, {opacity: 1, duration: .28, ease: 'power2.in', onComplete: () => { location.href = u.href; }});
      });
      addEventListener('pageshow', ev => { if (ev.persisted) G.set(v, {opacity: 0}); });
    },
  };

  function init() {
    document.documentElement.classList.add('js');
    entete(); pied(); anim.transitions();
    if (document.body.dataset.page !== 'module') marche().catch(() => {});
    const sc = document.createElement('script'); sc.src = '/static/chat.js?v=8'; sc.defer = true; document.body.appendChild(sc);
    document.addEventListener('DOMContentLoaded', () => {});
  }

  window.IQ = {$, $$, fr, pct, dt, esc, norm, icon, MODULES, lienModule, panier, toast, marche, recherche, htmlRecherche,
               lireFlux, post, anim, reduit, G, t, langue: I18N.langue, i18n: I18N};
  init();
})();
