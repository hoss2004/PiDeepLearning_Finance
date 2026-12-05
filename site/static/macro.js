/* InvestIQ — page Macro BCT : Q&A ancré sur le Rapport Annuel BCT 2025 + Lexique + PDF */
(() => {
  const {$, $$, esc, post, anim} = IQ;
  anim.page();
  anim.reveals();

  const FALLBACK_SUGGESTIONS = [
    {label: 'Performance TUNINDEX 2025', question: "De combien l'indice boursier TUNINDEX s'est-il renforcé en 2025 ?"},
    {label: "Ressources de l'État 2025", question: "Quel était le total des ressources budgétaires de l'État en 2025 ?"},
    {label: 'Chômage des jeunes 2025', question: 'Quel était le taux de chômage des jeunes en 2025 ?'},
    {label: 'Transport aérien (Graphique 3-7)', question: 'Quelle est la part du transport aérien dans les exportations de transport en 2025 ?'},
    {label: 'Cours du Bitcoin 2025', question: 'Quel a été le cours du Bitcoin en 2025 ?'},
    {label: 'Placer dinars ou dollars ?', question: 'Dois-je placer mon épargne en dinars ou en dollars ?'},
  ];

  const LEXICON = [
    {
      key: 'taux_directeur',
      label: 'Taux directeur',
      simple: "Le taux directeur est le taux d'intérêt principal fixé par la Banque centrale de Tunisie (BCT). C'est le prix de référence auquel les banques commerciales se financent.",
      impact: "Quand il reste supérieur à l'inflation, le pouvoir d'achat du dinar est mieux défendu et l'épargne est mieux rémunérée ; quand il baisse, le coût des crédits devient plus abordable."
    },
    {
      key: 'taux_reel',
      label: 'Taux réel (Taux − Inflation)',
      simple: "Le taux réel correspond à la différence entre le taux directeur (ou le rendement d'un placement) et le taux d'inflation annuel mesuré sur les prix.",
      impact: "Si le taux réel est positif, votre épargne placée en dinars gagne réellement du pouvoir d'achat au lieu d'être grignotée par la hausse des prix."
    },
    {
      key: 'tunindex',
      label: 'TUNINDEX',
      simple: "Le TUNINDEX est l'indice officiel de référence de la Bourse de Tunis (BVMT). Il mesure l'évolution globale des actions cotées sur le marché tunisien.",
      impact: "Il reflète la santé perçue des grandes entreprises cotées (banques, industrie, distribution) et l'attrait des actions par rapport aux placements bancaires."
    },
    {
      key: 'reserves',
      label: "Réserves en jours d'importation",
      simple: "Cet indicateur mesure combien de jours de factures d'importation du pays la Tunisie peut payer grâce aux réserves en devises détenues par la BCT.",
      impact: "Plus ce coussin de sécurité est élevé (par exemple au-dessus du seuil symbolique de 90 jours), plus le dinar est protégé contre les chocs extérieurs."
    },
    {
      key: 'balance',
      label: 'Balance commerciale',
      simple: "La balance commerciale compare la valeur totale des biens et services que la Tunisie vend à l'étranger (exportations) à celle de ce qu'elle achète (importations).",
      impact: "Un déficit commercial creusé crée un besoin en devises, souvent compensé en Tunisie par les recettes du tourisme et les transferts des Tunisiens résidant à l'étranger."
    },
    {
      key: 'tmm',
      label: 'TMM (Taux du marché)',
      simple: "Le Taux du Marché Monétaire (TMM) est le taux moyen auquel les banques se prêtent de l'argent au jour le jour. Il suit très fidèlement les décisions de la BCT.",
      impact: "Beaucoup de crédits bancaires à taux variable (immobiliers ou aux entreprises) sont directement indexés sur le TMM."
    },
  ];

  function renderLexicon(activeKey = LEXICON[0].key) {
    $('#mLexPills').innerHTML = LEXICON.map(item =>
      `<button type="button" role="tab" aria-selected="${item.key === activeKey}" data-lex="${esc(item.key)}" class="${item.key === activeKey ? 'on' : ''}">${esc(item.label)}</button>`
    ).join('');

    const cur = LEXICON.find(x => x.key === activeKey) || LEXICON[0];
    $('#mLexBody').innerHTML = `
      <div class="macro-lex-col">
        <h4 style="color:var(--accent2)">C'est quoi simplement ?</h4>
        <p>${esc(cur.simple)}</p>
      </div>
      <div class="macro-lex-col">
        <h4 style="color:var(--up)">Pourquoi ça compte pour vous ?</h4>
        <p>${esc(cur.impact)}</p>
      </div>`;

    $$('#mLexPills button').forEach(btn =>
      btn.addEventListener('click', () => renderLexicon(btn.dataset.lex))
    );
  }
  renderLexicon();

  function renderChips(list) {
    const qs = (list && list.length) ? list : FALLBACK_SUGGESTIONS;
    $('#mChips').innerHTML = qs.map(s =>
      `<button class="chip" type="button" data-q="${esc(s.question)}">${esc(s.label)}</button>`
    ).join('');
    $$('#mChips .chip').forEach(btn =>
      btn.addEventListener('click', () => {
        $('#mAskInput').value = btn.dataset.q;
        askQuestion();
      })
    );
  }
  renderChips(FALLBACK_SUGGESTIONS);

  async function refreshStatus() {
    try {
      const stData = await (await fetch('/api/macro/etat')).json();
      const st = $('#mStatus');
      if (stData.pret) {
        st.className = 'astatus ok';
        st.innerHTML = stData.llm
          ? `<i></i>Prêt · ${esc(stData.llm)} &amp; BCT 2025`
          : `<i></i>Prêt · Assistant BCT actif`;
        if (stData.suggestions) renderChips(stData.suggestions);
        return;
      }
      st.className = 'astatus';
      st.innerHTML = `<i></i>${esc(stData.erreur || 'Chargement du rapport BCT…')}`;
    } catch (_) {
      $('#mStatus').innerHTML = '<i></i>Serveur injoignable';
    }
    setTimeout(refreshStatus, 4000);
  }
  refreshStatus();

  $('#mAskForm').addEventListener('submit', e => {
    e.preventDefault();
    askQuestion();
  });

  function badgeClass(status) {
    if (status === 'refus') return 'refus';
    if (status === 'absent') return 'absent';
    return 'ok';
  }

  function badgeIcon(status) {
    if (status === 'refus') return '⚠';
    if (status === 'absent') return '•';
    return '✓';
  }

  function renderRightSource(data) {
    const pageTxt = data.primary_page ? `Page ${data.primary_page}` : (data.status === 'refus' ? 'Règle de neutralité' : 'Rapport BCT 2025');
    const cleanPreuve = String(data.preuve || '').replace(/^«\s*/, '').replace(/\s*»$/, '');
    const snippetBlock = data.snippet
      ? `<div class="macro-src-note"><b>Extrait du passage BCT</b>« ${esc(data.snippet)} »</div>`
      : '';
    const pagesFoot = (data.pages && data.pages.length)
      ? `<div class="ref" style="margin-top:4px">Pages consultées : ${data.pages.map(p => `p. ${p}`).join(', ')}</div>`
      : '';

    $('#mSrc').innerHTML = `
      <span class="eyebrow">Preuve &amp; source officielle</span>
      <div class="src">
        <div class="y"><span>${esc(data.source_title || 'Rapport Annuel BCT 2025')}</span><span class="num" style="color:var(--accent2)">${esc(pageTxt)}</span></div>
        <q>${esc(cleanPreuve || 'Aucune citation correspondante.')}</q>
      </div>
      ${snippetBlock}
      ${pagesFoot}`;
    anim.entree($$('#mSrc .src, #mSrc .macro-src-note'), {y: 12, stagger: .06});
  }

  let busy = false;
  async function askQuestion() {
    if (busy) return;
    const input = $('#mAskInput');
    const q = input.value.trim();
    if (!q) return;

    busy = true;
    $('#mSendBtn').disabled = true;
    input.value = '';

    const msgs = $('#mMsgs');
    msgs.insertAdjacentHTML('beforeend', `<div class="msg q">${esc(q)}</div>`);
    anim.entree([msgs.lastElementChild], {y: 10, d: .35});

    const a = document.createElement('div');
    a.className = 'msg a';
    a.innerHTML = '<span class="cursor"></span>';
    msgs.appendChild(a);
    msgs.scrollTop = msgs.scrollHeight;

    try {
      const r = await post('/api/macro/ask', {question: q});
      const data = await r.json();
      if (!r.ok) {
        a.textContent = data.detail || 'Erreur lors de la requête.';
        return;
      }
      const cls = badgeClass(data.status);
      const ico = badgeIcon(data.status);
      const rightHint = data.primary_page ? `Page ${data.primary_page} · preuve affichée à droite →` : 'Détail affiché à droite →';
      a.innerHTML = `${esc(data.reponse)}<div><span class="macro-badge ${cls}">${ico} ${esc(data.status_label || 'Vérifié')}</span><span class="macro-meta">${esc(rightHint)}</span></div>`;
      msgs.scrollTop = msgs.scrollHeight;
      renderRightSource(data);
    } catch (err) {
      a.textContent = 'Erreur de connexion : ' + err.message;
    } finally {
      busy = false;
      $('#mSendBtn').disabled = false;
    }
  }
})();
