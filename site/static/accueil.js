/* InvestIQ — page d'accueil */
(() => {
  const {$, $$, fr, pct, esc, MODULES, lienModule, marche, recherche, htmlRecherche, anim, G} = IQ;

  /* ---------- Recherche du hero : ouvre la page Dividendes sur l'action ---------- */
  $('#heroSearch').innerHTML = htmlRecherche(innerWidth < 900 ? 'BNA, SFBT, Amen Bank…' : undefined);
  recherche($('#heroSearch .search'), isin => { location.href = `/dividendes?isin=${encodeURIComponent(isin)}`; });
  const hv = $('#heroVideo'); hv.addEventListener('loadeddata', () => hv.classList.add('ok'));
  if (hv.readyState >= 2) hv.classList.add('ok');

  /* ---------- Les 4 piliers et leurs modules (diapositive « Proposed solution ») ---------- */
  const PILIERS = [
    {k: 'Documents', t: 'Lire les publications', d: 'Rapports, états financiers et bulletins du CMF lus par OCR et Table Transformer, puis vérifiés.', mods: [1]},
    {k: 'Marché', t: 'Voir les risques cachés', d: 'Liquidité, liens d\'actionnariat, macroéconomie et ton des médias : ce qui ne se lit pas dans le cours.', mods: [2, 3, 4, 5]},
    {k: 'Rendement', t: 'Prévoir et répartir', d: 'Le dividende de chaque action jusqu\'à cinq ans, puis un portefeuille calculé pour votre montant.', mods: [6, 7], live: true},
    {k: 'Conseiller', t: 'Parler à InvestIQ', d: 'Une réponse en derja, en arabe ou en français, qui cite ses sources, et un filtre charia.', mods: [8, 9]},
  ];
  const st = m => `<span class="status ${m.etat === 'ok' ? 'ok' : m.etat === 'part' ? 'part' : ''}"><i></i>${esc(m.etat_txt)}</span>`;
  $('#track').innerHTML = PILIERS.map((p, i) => `
    <article class="pillar ${p.live ? 'live' : ''}">
      <span class="big-n" aria-hidden="true">0${i + 1}</span>
      <span class="k">${esc(p.k)} · module${p.mods.length > 1 ? 's' : ''} ${p.mods.join(' · ')}</span>
      <h3>${esc(p.t)}</h3><p>${esc(p.d)}</p>
      <ul>${p.mods.map(n => MODULES[n - 1]).map(m => `<li><a href="${lienModule(m)}"><span>M${m.n}</span><span>${esc(m.court)}</span>${st(m)}</a></li>`).join('')}</ul>
    </article>`).join('') + `
    <article class="pillar end">
      <span class="k">Tout est relié</span>
      <h3>Les modules 6 et 7 sont en ligne.</h3>
      <p>Commencez par une action, finissez par un portefeuille.</p>
      <a class="btn btn-solid" href="/dividendes" style="margin-top:8px">Essayer maintenant</a>
    </article>`;

  /* ---------- Données réelles ---------- */
  marche().then(M => {
    $('#sActions').textContent = M.nb_actions_cotees; $('#sPrev').textContent = M.nb_previsions;
    $('#nbPrev').textContent = M.nb_previsions; $('#exPrevu').textContent = `l'exercice ${M.exercice_prevu}`;
    const pop = ['BNA', 'SFBT', 'AMEN BANK', 'BIAT', 'CIL', 'POULINA GP HOLDING'];
    $('#heroChips').innerHTML = M.actions.filter(a => pop.includes(a.nom)).map(a => `<a class="chip" href="/dividendes?isin=${a.isin}">${esc(a.nom)}</a>`).join('');
    const top = M.actions.filter(a => a.rendement != null && a.dividende_prevu > 0).slice(0, 14);
    const carte = a => `<a class="tick" href="/dividendes?isin=${a.isin}"><span class="t1"><span>${esc(a.nom)}</span><span class="pill ${a.tendance}">${a.tendance}</span></span>
      <span class="t2 num">${pct(a.rendement)}</span><span class="t3 num">${fr(a.dernier_dividende)} → ${fr(a.dividende_prevu)} DT · confiance ${Math.round((a.confiance || 0) * 100)} %</span></a>`;
    $('#marquee').innerHTML = top.map(carte).join('') + top.map(carte).join('');   // deux fois : boucle sans couture
    if (anim.actif) {
      const largeur = $('#marquee').scrollWidth / 2;
      const boucle = G.to('#marquee', {x: -largeur, duration: top.length * 3.2, ease: 'none', repeat: -1});
      $('#marquee').addEventListener('mouseenter', () => G.to(boucle, {timeScale: 0, duration: .5}));
      $('#marquee').addEventListener('mouseleave', () => G.to(boucle, {timeScale: 1, duration: .5}));
    }
    const C = M.controle;
    $('#trust').innerHTML = `
      <div class="fact" data-reveal><b class="num"><span data-to="${Math.round(C.tendance_juste * 100)}">${Math.round(C.tendance_juste * 100)}</span><small>%</small></b><p>des tendances (hausse, stable, baisse, aucun) bien prévues sur ${C.nb} prévisions faites sans connaître l'année.</p><cite>Contrôle année par année, notebook 06d</cite></div>
      <div class="fact" data-reveal><b class="num"><span data-to="${C.erreur_modele}" data-dec="2">${fr(C.erreur_modele, 2)}</span><small>DT</small></b><p>d'erreur moyenne sur le dividende, contre ${fr(C.erreur_naive, 2)} DT pour la règle « comme l'an dernier ». C'est notre prochain chantier.</p><cite>Objectif du module 6 : moins de 15 %</cite></div>
      <div class="fact" data-reveal><b class="num" style="font-size:clamp(28px,2.6vw,38px);letter-spacing:-.03em;font-weight:400">${esc(M.modele)}</b><p>Appris sur ${M.nb_exemples} exemples (2016–${M.dernier_exercice}) et choisi parmi six modèles. La fourchette vient de 400 trajectoires simulées.</p><cite>Modèle retenu, enregistré au 06d</cite></div>`;
    anim.reveals($('#trust')); anim.compteurs($('#trust'));
  }).catch(() => { $('#marquee').innerHTML = '<div class="tick"><span class="t1">Serveur injoignable</span><span class="t3">Lancez le serveur InvestIQ puis rechargez.</span></div>'; });

  /* ---------- Animations ---------- */
  const fermerIntro = () => {
    $('#intro')?.remove(); document.documentElement.classList.replace('avec-intro', 'sans-intro');
    if (window.ScrollTrigger) ScrollTrigger.refresh();
  };
  if (!anim.actif) { fermerIntro(); anim.compteurs(); return; }

  // Hero : le titre monte derrière un masque, puis le reste arrive en cascade (lancé après l'ouverture).
  const heroTl = G.timeline({paused: true, defaults: {ease: 'power4.out'}})
    .from('#header', {y: -30, autoAlpha: 0, duration: .8})
    .from('.hero h1 .l>span', {yPercent: 110, duration: 1.2, stagger: .12}, '-=.5')
    .from('.hero [data-h]', {y: 24, autoAlpha: 0, duration: .9, stagger: .08, clearProps: 'transform,opacity,visibility'}, '-=.8')
    .from('.scroll-cue', {scaleY: 0, transformOrigin: 'top', duration: .8}, '-=.4');
  G.to('.scroll-cue', {yPercent: 30, autoAlpha: .3, duration: 1.4, repeat: -1, yoyo: true, ease: 'sine.inOut', delay: 2});

  /* ---------- Ouverture : un graphique boursier se construit, puis le rideau s'ouvre ---------- */
  document.addEventListener('iq:sans-intro', () => heroTl.play());
  if (!document.documentElement.classList.contains('avec-intro') || !$('#intro')) { $('#intro')?.remove(); heroTl.play(); }
  else ouverture().catch(() => { fermerIntro(); heroTl.play(); });   // une erreur ne doit jamais bloquer l'accueil

  async function ouverture() {
    const video = $('#heroVideo'); video.autoplay = false; video.pause();
    const COUL = ['#3ad1ff', '#8b6cff', '#ff5fa2', '#ffb547', '#3ecf8e'];
    // Les fonds colorés dérivent doucement pendant toute l'ouverture.
    const derive = $$('.io-blobs i').map(b => G.to(b, {x: () => G.utils.random(-140, 140), y: () => G.utils.random(-110, 110), scale: () => G.utils.random(.85, 1.2),
      duration: G.utils.random(2.6, 3.6), ease: 'sine.inOut', repeat: -1, yoyo: true, repeatRefresh: true}));
    G.from('.io-blobs i', {autoAlpha: 0, scale: .4, duration: 1.4, stagger: .12, ease: 'power3.out'});
    G.set('.io-card, .io-chip, .io-logo .lb, .io-word span, .io-tag span', {autoAlpha: 0});

    // Les cartes montrent de vraies données du site (si elles arrivent vite), sinon restent génériques.
    const M = await Promise.race([marche().catch(() => null), new Promise(r => setTimeout(() => r(null), 1400))]);
    const top = M ? M.actions.filter(a => a.rendement != null && a.dividende_prevu > 0).slice(0, 5) : [];
    const vedette = M ? (M.actions.find(a => a.nom === 'SFBT') || top[0]) : null;
    const cible = vedette ? vedette.dividende_prevu : 0;
    if (vedette) {
      $('#ioNom').textContent = vedette.nom; $('#ioEx').textContent = M.exercice_prevu;
      $('#ioTend').textContent = vedette.tendance;
      $('#ioTend').className = 'io-pill ' + (vedette.tendance === 'baisse' ? 'down' : vedette.tendance === 'hausse' ? 'up' : 'stable');
      $('#ioConf').textContent = `confiance ${Math.round((vedette.confiance || 0) * 100)} %`;
    }
    const parts = top.length ? top.map(a => a.rendement) : [5, 4, 3, 2, 1];
    const somme = parts.reduce((s, v) => s + v, 0), C = 2 * Math.PI * 44;
    let off = 0;
    $('#ioArcs').innerHTML = parts.map((v, i) => {
      const l = v / somme * C;
      const a = `<circle cx="60" cy="60" r="44" fill="none" stroke="${COUL[i]}" stroke-width="16" stroke-linecap="round" stroke-dasharray="0 ${C}" data-l="${Math.max(0, l - 6)}" stroke-dashoffset="${-off}" transform="rotate(-90 60 60)"/>`;
      off += l; return a;
    }).join('');
    $('#ioLeg').innerHTML = top.slice(0, 4).map((a, i) => `<span><i style="background:${COUL[i]}"></i>${esc(a.nom.split(' ')[0])}</span>`).join('');
    const maxR = Math.max(...parts);
    $('#ioBars').innerHTML = parts.map((v, i) => `<div><span style="height:${Math.round(v / maxR * 82)}%;background:linear-gradient(180deg,${COUL[i]},${COUL[(i + 1) % 5]})"></span>${top[i] ? pct(top[i].rendement, 0) : ''}</div>`).join('');
    top.slice(0, 3).forEach((a, i) => { $('#ioC' + (i + 1)).innerHTML = `${esc(a.nom)}<b>${pct(a.rendement)}</b>`; });

    const spark = $('#ioSpark'), SL = spark.getTotalLength(), val = {v: 0}, flotte = [];
    const tl = G.timeline({defaults: {ease: 'power3.out'}, onComplete: () => { derive.forEach(d => d.kill()); flotte.forEach(f => f.kill()); fermerIntro(); }});
    tl.to('#ioProg', {scaleX: 1, duration: 3.6, ease: 'power1.inOut'}, 0)
      // 1. Les cartes d'application arrivent en volant.
      .fromTo('.io-card', {autoAlpha: 0, y: 140, scale: .7, rotation: i => [-18, 16, -12][i]},
        {autoAlpha: 1, y: 0, scale: 1, rotation: i => [-6, 5, -3][i], duration: 1, stagger: .14, ease: 'back.out(1.5)',
         onComplete: () => $$('.io-card').forEach((c, i) => flotte.push(G.to(c, {y: i % 2 ? 10 : -10, duration: 1.6, repeat: -1, yoyo: true, ease: 'sine.inOut'})))}, .15)
      // 2. Elles se remplissent : dividende qui compte, courbe, anneau, barres.
      .to(val, {v: cible, duration: 1.4, ease: 'power2.out',
        onUpdate: () => { $('#ioVal').textContent = val.v.toLocaleString('fr-FR', {minimumFractionDigits: 3, maximumFractionDigits: 3}); }}, .6)
      .fromTo(spark, {strokeDasharray: SL, strokeDashoffset: SL}, {strokeDashoffset: 0, duration: 1.3, ease: 'power2.inOut'}, .7)
      .to('#ioArcs circle', {attr: {'stroke-dasharray': (i, el) => `${el.dataset.l} ${C}`}, duration: 1.1, stagger: .1, ease: 'power2.out'}, .8)
      .from('#ioBars span', {scaleY: 0, duration: .8, stagger: .08, ease: 'back.out(2)'}, .9)
      .fromTo('.io-chip', {autoAlpha: 0, scale: 0}, {autoAlpha: 1, scale: 1, duration: .55, stagger: .15, ease: 'back.out(3)'}, 1.2)
      // 3. Tout converge au centre et devient le logo.
      .to('.io-card, .io-chip', {
        x: (i, el) => { const r = el.getBoundingClientRect(); return innerWidth / 2 - (r.left + r.width / 2); },
        y: (i, el) => { const r = el.getBoundingClientRect(); return innerHeight / 2 - (r.top + r.height / 2); },
        scale: .15, rotation: 0, autoAlpha: 0, duration: .75, stagger: .04, ease: 'power3.in',
        onStart: () => flotte.forEach(f => f.kill())}, 3)
      .fromTo('.io-logo .lb', {autoAlpha: 0, scaleY: 0, transformOrigin: '50% 100%'}, {autoAlpha: 1, scaleY: 1, duration: .7, stagger: .1, ease: 'back.out(2.4)'}, '-=.15')
      .fromTo('.io-word span', {autoAlpha: 1, yPercent: 110}, {yPercent: 0, duration: .9, ease: 'power4.out'}, '-=.5')
      .fromTo('.io-tag span', {autoAlpha: 1, yPercent: 130}, {yPercent: 0, duration: .7, ease: 'power4.out'}, '-=.6')
      .to('.io-blobs', {scale: 1.25, duration: 1.2, ease: 'power2.inOut'}, '<')
      .to({}, {duration: .35})
      // 4. Ouverture en cercle sur l'accueil.
      .add(() => { video.play().catch(() => {}); })
      .fromTo('#intro', {clipPath: 'circle(150% at 50% 50%)'}, {clipPath: 'circle(0% at 50% 50%)', duration: 1.1, ease: 'power3.inOut'})
      .from('#heroVideo', {scale: 1.3, duration: 1.6, ease: 'power3.out'}, '<.15')
      .add(() => { video.play().catch(() => {}); heroTl.play(); }, '<.35');
    const passer = () => { tl.progress(1); };
    $('#inSkip').addEventListener('click', passer);
    addEventListener('keydown', e => { if (e.key === 'Escape' && $('#intro')) passer(); });
  }
  // Parallaxe douce de la vidéo
  G.to('#heroVideo', {yPercent: 18, scale: 1.08, ease: 'none', scrollTrigger: {trigger: '.hero', start: 'top top', end: 'bottom top', scrub: true}});

  anim.reveals(); anim.compteurs();

  const mm = G.matchMedia();
  mm.add('(min-width: 901px)', () => {
    // Plateforme : les piliers défilent à l'horizontale pendant que la section reste épinglée.
    const track = $('#track');
    const dist = () => Math.max(0, track.scrollWidth - innerWidth + 48);
    G.to(track, {x: () => -dist(), ease: 'none',
      scrollTrigger: {trigger: '#pin', start: 'top 12%', end: () => '+=' + dist(), pin: true, scrub: .8, invalidateOnRefresh: true, anticipatePin: 1}});
    G.from('.pillar', {y: 60, autoAlpha: 0, stagger: .1, duration: 1, ease: 'power3.out', scrollTrigger: {trigger: '#pin', start: 'top 80%'}});

    // Chemin : une ligne se dessine d'une étape à l'autre au fil du défilement.
    const svg = $('#flowLine'), flow = $('#flow'), dots = $$('.fstep .dot');
    svg.innerHTML = '<path id="flowBg" fill="none" stroke="#8b6cff" stroke-width="1.5" stroke-dasharray="4 6" opacity=".35"/><path id="flowP" fill="none" stroke="#b9a6ff" stroke-width="2"/>';
    const p = $('#flowP');
    let L = 0;
    const tracer = () => {
      const b = flow.getBoundingClientRect();
      const pts = dots.map(d => { const r = d.getBoundingClientRect(); return [r.left - b.left + r.width / 2, r.top - b.top + r.height / 2]; });
      const d = 'M' + pts.map(q => q.join(',')).join(' L');
      svg.setAttribute('viewBox', `0 0 ${b.width} ${b.height}`);
      $('#flowBg').setAttribute('d', d); p.setAttribute('d', d);
      L = p.getTotalLength(); p.style.strokeDasharray = L;
    };
    tracer();
    ScrollTrigger.addEventListener('refreshInit', tracer);
    G.fromTo(p, {strokeDashoffset: () => L}, {strokeDashoffset: 0, ease: 'none',
      scrollTrigger: {trigger: '#flow', start: 'top 70%', end: 'bottom 60%', scrub: true, invalidateOnRefresh: true}});
  });
  // Après le chargement des polices et images, recalculer les positions.
  addEventListener('load', () => ScrollTrigger.refresh());
})();
