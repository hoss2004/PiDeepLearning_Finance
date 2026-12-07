/* Contagion par l'actionnariat : fiche société, chemins entre deux sociétés, contagion, chocs, assistant.
   Lit /api/actionnariat/* (ownership_router.py). */
(() => {
  const {$, $$, esc} = window.IQ;
  const API = '/api/actionnariat';
  const STATUT = {now: 'en cours', current: 'en cours', unknown: 'inconnu', ended: 'terminé'};
  const TYPE = {listed: 'Société cotée', company: 'Société', person: 'Personne', fund: "Fonds d'investissement",
                issuer: 'Émetteur (non coté)', delisted: 'Société radiée', state: "L'État"};
  const nb = (v, d = 2) => v == null || v === '' || isNaN(+v) ? '—' : (+v).toLocaleString((window.IQ_LOC||'fr-FR'), {maximumFractionDigits: d});
  const sgn = (v, d = 2) => v == null || isNaN(+v) ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(+v).toLocaleString((window.IQ_LOC||'fr-FR'), {minimumFractionDigits: d, maximumFractionDigits: d}) + ' %';
  const dtf = s => s ? String(s).slice(0, 10).split('-').reverse().join('/') : '';
  let etat = {};

  async function get(url) {
    const r = await fetch(API + url);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || `Erreur ${r.status}`);
    return j;
  }
  async function send(url, body) {
    const r = await fetch(API + url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || `Erreur ${r.status}`);
    return j;
  }
  const attente = t => `<div class="panel empty"><div class="ac-wait" style="justify-content:center"><i></i>${esc(t)}</div></div>`;
  const erreur = e => `<div class="ac-alert">${esc(e.message || e)}</div>`;
  const lienEnt = (id, nom) => id ? `<a class="ac-link" data-ent="${esc(id)}">${esc(nom || id)}</a>` : esc(nom || '');

  function preuves(ev) {
    if (!ev || !ev.length) return '';
    return `<div class="ac-ev">${ev.slice(0, 2).map(e => {
      const doc = esc(e.doc || e.source || 'document');
      const lien = (e.link || '').startsWith('http') ? `<a href="${esc(e.link)}" target="_blank" rel="noopener">${doc}</a>` : doc;
      return `Source : ${lien}${e.date ? ' · ' + dtf(e.date) : ''}${e.quote ? ` · « ${esc(String(e.quote).slice(0, 160))} »` : ''}`;
    }).join('<br>')}${ev.length > 2 ? ` <span>(+${ev.length - 2})</span>` : ''}</div>`;
  }

  /* ---------- champ de recherche avec suggestions ---------- */
  function suggest(box, onPick, kind = '') {
    const input = $('input', box), list = document.createElement('div');
    list.className = 'ac-list'; box.appendChild(list);
    let t, items = [], sel = -1;
    box.valeur = null;
    const fermer = () => { list.classList.remove('on'); sel = -1; };
    const montrer = () => {
      list.innerHTML = items.map((r, i) => `<button type="button" data-i="${i}" class="${i === sel ? 'sel' : ''}"><span>${esc(r.name)}${r.ticker && r.ticker !== r.name ? ` <small>${esc(r.ticker)}</small>` : ''}</span><small>${esc(TYPE[r.kind] || r.kind)} · ${r.n_records} liens</small></button>`).join('')
        || '<div class="note" style="padding:12px">Aucun résultat</div>';
      list.classList.add('on');
    };
    const choisir = r => { box.valeur = r; input.value = r.name; fermer(); onPick && onPick(r); };
    input.addEventListener('input', () => {
      box.valeur = null; clearTimeout(t);
      const q = input.value.trim();
      if (q.length < 2) return fermer();
      t = setTimeout(async () => {
        try { items = (await get(`/recherche?q=${encodeURIComponent(q)}&limit=10${kind ? '&kind=' + kind : ''}`)).results; sel = -1; montrer(); } catch (_) {}
      }, 180);
    });
    input.addEventListener('keydown', e => {
      if (!list.classList.contains('on')) { if (e.key === 'Enter' && items[0]) { e.preventDefault(); choisir(items[0]); } return; }
      if (e.key === 'ArrowDown') { sel = Math.min(items.length - 1, sel + 1); montrer(); e.preventDefault(); }
      else if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); montrer(); e.preventDefault(); }
      else if (e.key === 'Enter') { e.preventDefault(); if (items[Math.max(0, sel)]) choisir(items[Math.max(0, sel)]); }
      else if (e.key === 'Escape') fermer();
    });
    list.addEventListener('mousedown', e => { const b = e.target.closest('button[data-i]'); if (b) { e.preventDefault(); choisir(items[+b.dataset.i]); } });
    input.addEventListener('blur', () => setTimeout(fermer, 120));
    box.texte = () => box.valeur ? box.valeur.id : input.value.trim();
    box.fixer = r => { box.valeur = r; input.value = r.name; };
    return box;
  }

  /* ---------- onglets ---------- */
  function onglet(t, push = true) {
    $$('.ac-tabs button[data-t]').forEach(b => b.classList.toggle('on', b.dataset.t === t));
    $$('.ac-pane').forEach(p => p.classList.toggle('on', p.id === 'p-' + t));
    if (push) history.replaceState(null, '', location.pathname + location.search + '#' + t);
    if (t === 'chocs' && !chocs.charge) chocs.charger();
    if (t === 'assistant' && !chat.charge) chat.init();
  }
  $$('.ac-tabs button[data-t]').forEach(b => b.addEventListener('click', () => onglet(b.dataset.t)));

  /* ---------- fiche ---------- */
  const ficheBox = suggest($('#ficheSugg'), r => fiche(r.id));
  $('#ficheEnded').addEventListener('change', () => ficheBox.valeur && fiche(ficheBox.valeur.id));

  function rubrique(r) {
    const rows = r.rows.map(x => `<li><div class="who">${lienEnt(x.other_id, x.other)}<span class="ac-st ${x.status === 'now' ? 'now' : x.status === 'ended' ? 'ended' : ''}">${esc(STATUT[x.status] || x.status)}</span>
        ${x.role ? `<span class="note"> · ${esc(x.role)}</span>` : ''}</div>
        <div class="val">${x.value != null && x.value !== '' ? esc(nb(x.value, 3)) + ' ' + esc((x.unit || '').replace('capital', 'du capital')) : ''}</div>
        <div class="meta">${esc(x.relation || '')}${x.since ? ' · depuis ' + dtf(x.since) : ''}${x.until ? ' · jusqu’au ' + dtf(x.until) : ''} · ${x.n_documents} doc.${preuves(x.evidence)}</div></li>`).join('');
    return `<div class="panel ac-card"><h3>${esc(r.label)} <span class="n">${r.n}</span></h3>
      <ul class="ac-rows">${rows}</ul>${r.more ? `<button class="ac-more" data-sec="${esc(r.key)}">Voir les ${r.n} liens</button>` : ''}</div>`;
  }

  async function fiche(id, pousser = true) {
    const zone = $('#ficheRes');
    zone.innerHTML = attente('Lecture du graphe…');
    if (pousser) history.replaceState(null, '', `?id=${encodeURIComponent(id)}#fiche`);
    try {
      const e = await get(`/entite?id=${encodeURIComponent(id)}${$('#ficheEnded').checked ? '&ended=true' : ''}`);
      const o = e.overview, g = e.groupe;
      if (!ficheBox.valeur || ficheBox.valeur.id !== id) ficheBox.fixer({id, name: o.name});
      const kpis = [
        o.last_close != null && ['Dernier cours', `${nb(o.last_close, 3)} DT`, dtf(o.last_price_date)],
        g && g.top && ['Groupe', esc(g.top), `${g.n_members} membres, ${g.listed_members || 0} cotés`],
        o.next_official_publication && ['Prochaine publication', esc(o.next_official_publication.replace('(expected)', '(prévue)')), ''],
        ['Liens en cours', Object.values(o.ties_now_by_section || {}).reduce((a, b) => a + b, 0), `${e.rubriques.length} rubriques`],
      ].filter(Boolean);
      const cot = (e.cotees_liees && e.cotees_liees.listed_companies) || [];
      const cote = [];
      if (cot.length) cote.push(`<div class="panel ac-card"><h3>Sociétés cotées liées <span class="n">${cot.length}</span></h3><ul class="ac-rows">${cot.slice(0, 12).map(c =>
        `<li><div class="who">${lienEnt(c.id, c.company)}${c.tied_now ? '<span class="ac-st now">lien en cours</span>' : '<span class="ac-st ended">ancien lien</span>'}</div><div></div>
         <div class="meta">${[...new Set(c.reasons.map(r => r.link_txt || r.link))].slice(0, 4).map(esc).join(' · ')}</div></li>`).join('')}</ul></div>`);
      if (e.chocs && e.chocs.length) cote.push(`<div class="panel ac-card"><h3>Chocs de cours récents</h3><ul class="ac-rows">${e.chocs.slice(0, 6).map(s =>
        `<li><div class="who">${dtf(s.date)} · <span class="${s.direction === 'up' ? 'up' : 'down'}">${s.direction === 'up' ? 'hausse' : 'baisse'} ${sgn(s.move_3_days_pct)}</span> sur 3 jours</div><div></div>
         <div class="meta">${esc(s.cause_txt || s.cause || '')}${s.summary ? ' — ' + esc(s.summary) : ''}${preuves(s.evidence)}</div></li>`).join('')}</ul></div>`);
      if (e.dividendes && e.dividendes.length) cote.push(`<div class="panel ac-card"><h3>Dividendes</h3><table class="ac-tbl"><tr><th>Détachement</th><th style="text-align:right">DT / action</th></tr>${e.dividendes.map(d =>
        `<tr><td>${dtf(d.ex_date)}</td><td class="num">${nb(d.amount_tnd_per_share, 3)}</td></tr>`).join('')}</table>
        <a class="note" href="/dividendes?isin=${encodeURIComponent(id)}" style="display:inline-block;margin:10px 0;color:var(--accent2)">Prévoir le prochain dividende →</a></div>`);
      if (e.publications && e.publications.recent) cote.push(`<div class="panel ac-card"><h3>Publications officielles</h3><ul class="ac-rows">${e.publications.recent.slice(0, 5).map(p =>
        `<li><div class="who" style="font-size:13.5px">${esc(p.title || p.what)}</div><div class="val" style="font-size:12px">${dtf(p.published)}</div></li>`).join('')}</ul></div>`);
      if (g && g.members && g.members.length > 1) cote.push(`<div class="panel ac-card"><h3>Groupe ${esc(g.top)} <span class="n">${g.n_members}</span></h3><ul class="ac-rows">${g.members.slice(0, 14).map(m =>
        `<li><div class="who" style="padding-left:${Math.min(m.level, 4) * 14}px">${lienEnt(m.id, m.name)}${m.listed ? '<span class="ac-st now">cotée</span>' : ''}</div><div class="val">${m.pct != null ? nb(m.pct, 2) + ' %' : ''}</div></li>`).join('')}</ul></div>`);
      if (e.evenements && e.evenements.length) cote.push(`<div class="panel ac-card"><h3>Journal officiel (JORT)</h3><ul class="ac-rows">${e.evenements.slice(0, 8).map(v =>
        `<li><div class="who" style="font-size:13.5px">${esc(v.event_txt || v.event)}</div><div class="val" style="font-size:12px">${dtf(v.date)}</div></li>`).join('')}</ul></div>`);
      zone.innerHTML = `
        <div class="panel ac-head"><div><span class="tag"><i></i>${esc(TYPE[o.kind] || o.kind)}${o.sector ? ' · ' + esc(o.sector) : ''}</span>
          <h2>${esc(o.name)}</h2><div class="sub">${[o.ticker && 'Mnémonique ' + esc(o.ticker), o.registry_name && esc(o.registry_name), o.registry_id && 'RNE ' + esc(o.registry_id), o.created && 'créée en ' + esc(o.created)].filter(Boolean).join(' · ')}</div></div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">${o.kind === 'listed' ? `<button class="btn btn-ghost btn-sm" data-go="contagion">Si elle chute, qui suit ?</button><a class="btn btn-solid btn-sm" href="/action/${encodeURIComponent(id)}">Fiche 360°</a><button class="btn btn-ghost btn-sm" data-ask="Qui contrôle ${esc(o.name)} et qui est exposé si elle chute ?">Demander à l'assistant</button>` : ''}<button class="btn btn-ghost btn-sm" data-go="liens">Lien avec…</button></div></div>
        <div class="ac-kpis">${kpis.map(([a, b, c]) => `<div class="ac-kpi"><small>${a}</small><strong>${b}</strong>${c ? `<small style="margin:4px 0 0">${c}</small>` : ''}</div>`).join('')}</div>
        <div class="ac-grid"><div>${e.rubriques.map(rubrique).join('') || '<div class="panel empty"><b>Aucun lien connu</b></div>'}</div><div>${cote.join('')}</div></div>`;
      zone.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => {
        if (b.dataset.go === 'contagion') { contBox.fixer({id, name: o.name}); onglet('contagion'); prevoir(); }
        else { liensA.fixer({id, name: o.name}); onglet('liens'); $('#liensB input').focus(); }
      }));
      zone.querySelectorAll('[data-sec]').forEach(b => b.addEventListener('click', async () => {
        b.textContent = 'Chargement…';
        try {
          const r = await get(`/entite/liens?id=${encodeURIComponent(id)}&section=${b.dataset.sec}&limit=1000${$('#ficheEnded').checked ? '&ended=true' : ''}`);
          const card = b.closest('.ac-card');
          card.outerHTML = rubrique({...r, key: b.dataset.sec, label: $('h3', card).firstChild.textContent.trim(), more: false});
        } catch (err) { b.textContent = err.message; }
      }));
      window.IQ.anim && window.IQ.anim.entree && window.IQ.anim.entree(zone.children);
    } catch (err) { zone.innerHTML = erreur(err); }
  }
  // un nom cliquable n'importe où dans la page ouvre sa fiche
  document.addEventListener('click', e => {
    const a = e.target.closest('[data-ent]');
    if (!a) return;
    e.preventDefault(); onglet('fiche'); fiche(a.dataset.ent); window.scrollTo({top: 0, behavior: 'smooth'});
  });

  /* ---------- liens entre deux ---------- */
  const liensA = suggest($('#liensA')), liensB = suggest($('#liensB'));
  $('#liensGo').addEventListener('click', async () => {
    const a = liensA.texte(), b = liensB.texte(), zone = $('#liensRes');
    if (!a || !b) { zone.innerHTML = erreur('Choisissez deux entités.'); return; }
    zone.innerHTML = attente('Recherche des chemins…');
    try {
      const r = await get(`/connexions?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}&people=${$('#liensPeople').checked}&funds=${$('#liensFunds').checked}`);
      if (r.error || !r.chains || !r.chains.length) {
        const cand = r.candidates || r.did_you_mean;
        zone.innerHTML = `<div class="panel empty"><b>Aucun chemin trouvé</b>${esc(r.error || r.note || 'Pas de chaîne de liens connue entre ces deux entités (essayez avec les fonds, ou plus de détours).')}${cand ? '<br>' + esc(JSON.stringify(cand).slice(0, 300)) : ''}</div>`;
        return;
      }
      zone.innerHTML = `<p class="note" style="margin-bottom:12px">${r.n_chains_found} chaîne(s) en ${r.steps} étape(s) au plus court entre <b>${esc(r.from)}</b> et <b>${esc(r.to)}</b>.</p>` +
        r.chains.map((c, i) => `<div class="panel ac-chain"><div class="note">Chemin ${i + 1} · force du maillon le plus faible : ${nb(c.strength_of_weakest_step, 2)}</div>
          <div class="ac-steps">${c.path.map((p, j) => `<span class="ac-node">${esc(p)}</span>${j < c.steps.length ? `<span class="ac-arrow">→</span>` : ''}`).join('')}</div>
          <ul class="ac-rows">${c.steps.map(s => `<li><div class="who" style="font-size:14px">${esc(s.says)}<span class="ac-st ${s.status === 'current' ? 'now' : s.status === 'ended' ? 'ended' : ''}">${esc(STATUT[s.status] || s.status || '')}</span></div><div></div><div class="meta">${preuves(s.evidence)}</div></li>`).join('')}</ul></div>`).join('');
    } catch (err) { zone.innerHTML = erreur(err); }
  });

  /* ---------- contagion ---------- */
  const contBox = suggest($('#contSugg'), null, 'listed');
  const shock = $('#contShock');
  const majShock = () => { $('#contShockV').textContent = sgn(+shock.value, 0); };
  shock.addEventListener('input', majShock); majShock();
  $('#contGo').addEventListener('click', () => prevoir());

  async function prevoir() {
    const c = contBox.texte(), zone = $('#contRes');
    if (!c) { zone.innerHTML = erreur('Choisissez une société cotée.'); return; }
    zone.innerHTML = attente('Calcul des effets attendus et recherche en profondeur…');
    const dir = +shock.value < 0 ? 'down' : 'up';
    const [f, x] = await Promise.allSettled([get(`/prevision?company=${encodeURIComponent(c)}&shock=${shock.value}`),
                                            get(`/exposition?company=${encodeURIComponent(c)}&direction=${dir}`)]);
    let h = '';
    if (f.status === 'fulfilled') {
      const r = f.value, max = Math.max(1, ...r.forecasts.map(p => Math.abs(p.range_95_pct ? Math.max(...p.range_95_pct.map(Math.abs)) : Math.abs(p.expected_move_pct_6_days))));
      h += `<div class="panel ac-card"><h3>Si ${esc(r.company)} ${+shock.value < 0 ? 'baisse' : 'monte'} de ${Math.abs(+shock.value)} % de plus que le marché</h3>
        <p class="note">Mouvement attendu sur 6 séances des sociétés cotées liées (moyenne des événements passés et intervalle à 95 %).</p>
        ${r.forecasts.length ? r.forecasts.map(p => {
          const v = p.expected_move_pct_6_days, w = Math.abs(v) / max * 50;
          return `<div class="ac-fc"><div><div class="who">${lienEnt(p.id, p.company)}</div><div class="note">${esc(p.tie_used_txt || p.tie_used)}${p.next_official_publication ? ' · prochaine publication ' + esc(p.next_official_publication.replace('(expected)', '(prévue)')) : ''}</div></div>
            <div class="ac-barline"><i style="left:${v < 0 ? 50 - w : 50}%;width:${w}%;background:${v < 0 ? 'var(--down)' : 'var(--up)'}"></i></div>
            <div><b class="${v < 0 ? 'down' : 'up'}">${sgn(v)}</b><div class="ac-range">${p.range_95_pct ? `de ${sgn(p.range_95_pct[0])} à ${sgn(p.range_95_pct[1])}` : ''}</div></div></div>`;
        }).join('') : '<p>Aucune société cotée liée avec un effet mesurable.</p>'}
        ${r.tied_but_no_measurable_effect && r.tied_but_no_measurable_effect.length ? `<p class="note" style="margin:10px 0">Liées mais sans effet mesurable : ${r.tied_but_no_measurable_effect.map(esc).join(', ')}.</p>` : ''}
        <p class="note" style="margin:10px 0 12px">Effets moyens mesurés sur les chocs de 2004 à 2026 : justes en moyenne, bruités pour une société donnée.</p></div>`;
      if (r.transmission && r.transmission.length) h += `<div class="panel ac-card"><h3>Part d'un choc transmise, selon le lien</h3><table class="ac-tbl"><tr><th>Lien</th><th style="text-align:right">Sur 6 séances</th><th style="text-align:right">Le jour même</th><th style="text-align:right">Cas</th></tr>${r.transmission.map(t =>
        `<tr><td>${esc(t.tie_txt || t.tie)}</td><td class="num">${nb(t.passed_on * 100, 1)} %</td><td class="num">${nb(t.first_day * 100, 1)} %</td><td class="num">${nb(t.cases, 0)}</td></tr>`).join('')}</table><div style="height:10px"></div></div>`;
    } else h += erreur(f.reason);
    if (x.status === 'fulfilled') {
      const r = x.value;
      h += `<div class="panel ac-card"><h3>Recherche en profondeur : qui peut atteindre ${esc(r.company)} ?</h3>
        <p class="note">Sociétés dont les ${r.direction === 'down' ? 'difficultés' : 'hausses'} peuvent remonter jusqu'à elle par les liens (jusqu'à 4 étapes), avec leur mouvement des 6 dernières séances au ${dtf(r.date)}.
        ${r.n_unlisted ? ` ${r.n_unlisted} sociétés non cotées liées, dont ${r.n_unlisted_in_force} avec un lien en cours.` : ''}</p>
        <div class="ac-tbl-wrap"><table class="ac-tbl"><tr><th>Source</th><th>Chemin</th><th style="text-align:right">Poids</th><th style="text-align:right">6 séances</th><th>Statut</th></tr>
        ${r.sources.slice(0, 25).map(s => `<tr><td>${lienEnt(s.source, s.source_name)}</td><td class="note">${s.steps_list.map(p => esc(p.name)).join(' → ')}</td>
          <td class="num">${nb(s.weight * 100, 1)} %</td><td class="num ${s.move_6d < 0 ? 'down' : 'up'}">${sgn(s.move_6d * 100)}</td>
          <td>${s.in_trouble ? '<span class="ac-st ended">en difficulté</span>' : '<span class="note">calme</span>'}</td></tr>`).join('') || '<tr><td colspan="5">Aucune source liée.</td></tr>'}</table></div><div style="height:10px"></div></div>`;
    } else h += erreur(x.reason);
    zone.innerHTML = h;
  }

  /* ---------- chocs ---------- */
  const chocs = {charge: false, off: 0, lim: 40, dir: '',
    async charger() {
      chocs.charge = true;
      const p = new URLSearchParams({offset: chocs.off, limit: chocs.lim, direction: chocs.dir, cause: $('#chocCause').value, year: $('#chocYear').value, q: $('#chocQ').value.trim()});
      const tbl = $('#chocTbl');
      tbl.innerHTML = '<tr><td class="note">Chargement…</td></tr>';
      try {
        const r = await get('/chocs?' + p);
        if ($('#chocCause').options.length === 1) {
          $('#chocCause').insertAdjacentHTML('beforeend', r.causes.map(c => `<option value="${esc(c.code)}">${esc(c.txt)}</option>`).join(''));
          const an = new Date().getFullYear();
          $('#chocYear').insertAdjacentHTML('beforeend', Array.from({length: 23}, (_, i) => `<option>${an - i}</option>`).join(''));
        }
        tbl.innerHTML = `<tr><th>Date</th><th>Société</th><th style="text-align:right">Écart au marché</th><th>Cause</th><th>Explication et preuve</th></tr>` +
          (r.rows.map(s => `<tr><td style="white-space:nowrap">${dtf(s.date)}</td><td>${lienEnt(s.security_id, s.name)}</td>
            <td class="num ${s.direction === 'up' ? 'up' : 'down'}">${sgn(+s.move * 100)}</td><td>${esc(s.cause_txt || s.cause || '—')}</td>
            <td style="max-width:520px">${esc(s.summary || '')}${s.quote ? `<div class="ac-ev">« ${esc(s.quote.slice(0, 200))} »${s.doc_date ? ' · ' + dtf(s.doc_date) : ''}${s.verified === '1' ? ' · citation vérifiée' : ''}</div>` : ''}</td></tr>`).join('')
            || '<tr><td colspan="5">Aucun choc pour ces filtres.</td></tr>');
        $('#chocN').textContent = `${r.total.toLocaleString((window.IQ_LOC||'fr-FR'))} chocs · ${r.total ? chocs.off + 1 : 0}–${Math.min(r.total, chocs.off + chocs.lim)}`;
        $('#chocPrev').disabled = chocs.off === 0; $('#chocNext').disabled = chocs.off + chocs.lim >= r.total;
      } catch (err) { tbl.innerHTML = `<tr><td>${esc(err.message)}</td></tr>`; }
    }};
  let tq;
  $('#chocQ').addEventListener('input', () => { clearTimeout(tq); tq = setTimeout(() => { chocs.off = 0; chocs.charger(); }, 250); });
  ['#chocCause', '#chocYear'].forEach(s => $(s).addEventListener('change', () => { chocs.off = 0; chocs.charger(); }));
  $$('#chocDir button').forEach(b => b.addEventListener('click', () => { $$('#chocDir button').forEach(x => x.classList.toggle('on', x === b)); chocs.dir = b.dataset.d; chocs.off = 0; chocs.charger(); }));
  $('#chocPrev').addEventListener('click', () => { chocs.off = Math.max(0, chocs.off - chocs.lim); chocs.charger(); });
  $('#chocNext').addEventListener('click', () => { chocs.off += chocs.lim; chocs.charger(); });

  /* ---------- assistant ---------- */
  const chat = {charge: false, cid: null,
    async init() {
      chat.charge = true;
      try {
        const r = await get('/conversations');
        $('#chatProfile').innerHTML = Object.entries(r.profils).map(([k, v]) => `<option value="${k}" ${k === r.profil_defaut ? 'selected' : ''}>${esc(v)}</option>`).join('');
        chat.liste(r.conversations);
      } catch (err) { $('#chatList').innerHTML = erreur(err); }
    },
    liste(cs) {
      $('#chatList').innerHTML = cs.length ? '<div class="note" style="margin:4px 0 6px">Conversations</div>' + cs.map(c =>
        `<button data-c="${esc(c.id)}" class="${c.id === chat.cid ? 'on' : ''}">${esc(c.title || 'Sans titre')}<br><span class="note">${c.n} question(s) · ${esc(c.profile)}</span></button>`).join('') : '';
      $$('#chatList [data-c]').forEach(b => b.addEventListener('click', () => chat.ouvrir(b.dataset.c)));
    },
    bulle(t) {
      const src = (t.sources || []).slice(0, 8);
      const html = t.answer_html || esc(t.answer);
      const brut = !/<(p|li|ul|ol|table|h\d|br)\b/i.test(html);          // profil « sans IA » : texte avec retours à la ligne
      return `<div class="ac-q">${esc(t.question)}</div><div class="ac-a"><div style="${brut ? 'white-space:pre-line' : ''}">${html}</div>
        ${src.length ? `<div class="ac-src">${src.map(s => `[${esc(s.ref)}] ${(s.link || '').startsWith('http') ? `<a href="${esc(s.link)}" target="_blank" rel="noopener">${esc(s.doc || s.source)}</a>` : esc(s.doc || s.source || '')}${s.date ? ' · ' + dtf(s.date) : ''}`).join('<br>')}</div>` : ''}
        <div class="note" style="margin-top:6px">${t.seconds != null ? nb(t.seconds, 1) + ' s' : ''}${t.tools && t.tools.length ? ' · outils : ' + t.tools.map(esc).join(', ') : ''}</div></div>`;
    },
    suggestions(t) {
      $('#chatSugg').innerHTML = (t && t.suggestions || []).slice(0, 4).map(s => `<button class="chip" type="button">${esc(s)}</button>`).join('');
      $$('#chatSugg .chip').forEach(b => b.addEventListener('click', () => { $('#chatQ').value = b.textContent; $('#chatForm').requestSubmit(); }));
    },
    async ouvrir(cid) {
      chat.cid = cid;
      const c = await get(`/conversations/${cid}`);
      $('#chatMsgs').innerHTML = c.turns.map(chat.bulle).join('') || '';
      chat.suggestions(c.turns[c.turns.length - 1]);
      $('#chatPdf').style.display = c.turns.length ? '' : 'none'; $('#chatPdf').href = `${API}/conversations/${cid}/pdf`;
      $$('#chatList [data-c]').forEach(b => b.classList.toggle('on', b.dataset.c === cid));
      $('#chatMsgs').scrollTop = 1e9;
    }};
  $('#chatNew').addEventListener('click', () => { chat.cid = null; $('#chatMsgs').innerHTML = '<div class="empty" style="margin:auto"><b>Nouvelle conversation</b>Posez votre question ci-dessous.</div>'; $('#chatSugg').innerHTML = ''; $('#chatPdf').style.display = 'none'; $$('#chatList [data-c]').forEach(b => b.classList.remove('on')); });
  $('#chatForm').addEventListener('submit', async e => {
    e.preventDefault();
    const q = $('#chatQ').value.trim();
    if (!q) return;
    const msgs = $('#chatMsgs');
    if (!chat.cid) msgs.innerHTML = '';
    msgs.insertAdjacentHTML('beforeend', `<div class="ac-q">${esc(q)}</div><div class="ac-wait" id="chatWait"><i></i>Recherche dans le graphe et les documents…</div>`);
    msgs.scrollTop = 1e9; $('#chatQ').value = ''; $('#chatGo').disabled = true;
    try {
      let t;
      if (!chat.cid) { const r = await send('/conversations', {profile: $('#chatProfile').value, question: q}); chat.cid = r.conversation.id; t = r.turn; }
      else t = await send(`/conversations/${chat.cid}`, {question: q});
      $('#chatWait').remove(); msgs.lastElementChild.remove();
      msgs.insertAdjacentHTML('beforeend', chat.bulle(t)); msgs.scrollTop = 1e9;
      chat.suggestions(t);
      $('#chatPdf').style.display = ''; $('#chatPdf').href = `${API}/conversations/${chat.cid}/pdf`;
      chat.liste((await get('/conversations')).conversations);
    } catch (err) { $('#chatWait') && $('#chatWait').remove(); msgs.insertAdjacentHTML('beforeend', erreur(err)); }
    finally { $('#chatGo').disabled = false; }
  });

  /* ---------- démarrage ---------- */
  (async () => {
    try {
      etat = await get('/etat');
      const d = etat.donnees || {};
      $('#acData').textContent = etat.pret ? `Graphe du ${dtf(d.graph_version)} · ${nb(d.nodes, 0)} entités · ${nb(d.edges, 0)} liens · cours jusqu'au ${dtf(d.last_price_day)}` : '';
      if (!etat.pret) $('#acAlert').innerHTML = erreur('Les données du module ne sont pas installées (dossier data/ownership).');
      else if (!etat.documents) $('#acAlert').innerHTML = `<div class="ac-alert">L'index plein texte des documents n'est pas installé : l'assistant répond à partir du graphe, sans chercher dans le texte des bulletins.</div>`;
    } catch (err) { $('#acAlert').innerHTML = erreur(err); }
    $('#ficheEx').innerHTML = ['SFBT', 'Poulina', 'BIAT', 'Délice', 'Castel'].map(n => `<button class="chip" type="button">${n}</button>`).join('');
    $$('#ficheEx .chip').forEach(b => b.addEventListener('click', async () => {
      const r = (await get(`/recherche?q=${encodeURIComponent(b.textContent)}&limit=1`)).results[0];
      if (r) { ficheBox.fixer(r); fiche(r.id); }
    }));
    const p = new URLSearchParams(location.search), h = location.hash.slice(1);
    if (h && $('#p-' + h)) onglet(h, false);
    if (p.get('id')) fiche(p.get('id'), false);
  })();
})();
