/* InvestIQ — langues : français (source), anglais, arabe (RTL).
   Le français est la langue source du code : chaque texte affiché est traduit à la volée
   (dictionnaire exact + motifs pour les textes qui contiennent des nombres). Le contenu des
   données (noms de sociétés, extraits de bulletins) reste tel quel. */
(() => {
  const LANGS = {
    fr: {dir: 'ltr', loc: 'fr-FR', nom: 'Français', c: 'FR'},
    en: {dir: 'ltr', loc: 'en-GB', nom: 'English', c: 'EN'},
    ar: {dir: 'rtl', loc: 'fr-FR', nom: 'العربية', c: 'ع'},
  };
  const u = new URLSearchParams(location.search);
  let L = u.get('lang') || localStorage.getItem('iq-lang') || 'fr';
  if (!LANGS[L]) L = 'fr';
  try { localStorage.setItem('iq-lang', L); } catch (_) {}
  const H = document.documentElement;
  H.lang = L; H.dir = LANGS[L].dir; H.dataset.lang = L;
  window.IQ_LOC = LANGS[L].loc;
  if (L === 'ar') {
    const f = document.createElement('link'); f.rel = 'stylesheet';
    f.href = 'https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@300;400;500;600;700&display=swap';
    document.head.appendChild(f);
  }

  const D = window.IQ_DICT || {en: {}, ar: {}};
  const P = window.IQ_MOTIFS || [];         // [RegExp, {en: '…$1…', ar: '…$1…'}]
  const manque = new Set(), deja = new Set();   // deja : textes déjà traduits (on ne les retraduit pas)
  const sp = s => s.replace(/[  ]/g, ' ').replace(/\s+/g, ' ').trim();

  function t(s) {
    if (L === 'fr' || s == null) return s;
    const k = sp(String(s));
    if (!k || !/[A-Za-zÀ-ÿ]/.test(k) || deja.has(k)) return s;
    const pose = out => { deja.add(sp(out)); return String(s).replace(/^(\s*)[\s\S]*?(\s*)$/, `$1${out.replace(/\$/g, '$$$$')}$2`); };
    const hit = D[L][k];
    if (hit != null) return pose(hit);
    for (const [re, tr] of P) {
      const m = k.match(re);
      if (m && tr[L] != null) return pose(typeof tr[L] === 'function' ? tr[L](...m) : k.replace(re, tr[L]));
    }
    if (k.includes(' · ')) {                       // « BNA · 18 séances · risque élevé » : partie par partie
      const parts = k.split(' · '), out = parts.map(p => t(p));
      if (out.some((p, i) => p !== parts[i])) return pose(out.join(' · '));
    }
    manque.add(k);
    return s;
  }

  const SAUTE = new Set(['SCRIPT', 'STYLE', 'TEXTAREA', 'CODE', 'PRE', 'NOSCRIPT', 'svg', 'SVG']);
  const ATTRS = ['placeholder', 'aria-label', 'title', 'data-ask', 'alt', 'data-tip'];
  function traduireNoeud(n) {
    if (L === 'fr') return;
    if (n.nodeType === 3) {
      const p = n.parentElement;
      if (!p || SAUTE.has(p.tagName) || p.closest('[data-noi18n],.ia-txt,.ia-msg.moi,.ia-src')) return;
      const v = n.nodeValue, nv = t(v);
      if (nv !== v) n.nodeValue = nv;
      return;
    }
    if (n.nodeType !== 1 || SAUTE.has(n.tagName) || n.closest('[data-noi18n]')) return;
    for (const a of ATTRS) if (n.hasAttribute(a)) { const v = n.getAttribute(a), nv = t(v); if (nv !== v) n.setAttribute(a, nv); }
    if (n.tagName === 'INPUT' && (n.type === 'button' || n.type === 'submit') && n.value) n.value = t(n.value);
    if (n.closest('.ia-txt,.ia-msg.moi,.ia-src')) return;
    const w = document.createTreeWalker(n, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    let c = w.nextNode();
    while (c) { if (c.nodeType === 3) traduireNoeud(c); else for (const a of ATTRS) if (c.hasAttribute(a)) { const v = c.getAttribute(a), nv = t(v); if (nv !== v) c.setAttribute(a, nv); } c = w.nextNode(); }
  }

  function demarrer() {
    if (L === 'fr') return;
    document.title = t(document.title);
    const ti = document.querySelector('title');
    if (ti) new MutationObserver(() => { const n = t(document.title); if (n !== document.title) document.title = n; })
      .observe(ti, {childList: true, characterData: true, subtree: true});
    traduireNoeud(document.body);
    new MutationObserver(ms => {
      for (const m of ms) {
        if (m.type === 'characterData') traduireNoeud(m.target);
        else if (m.type === 'attributes') traduireNoeud(m.target);
        else m.addedNodes.forEach(traduireNoeud);
      }
    }).observe(document.body, {childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRS});
  }
  if (document.body) demarrer(); else document.addEventListener('DOMContentLoaded', demarrer);

  function changer(l) {
    if (!LANGS[l] || l === L) return;
    try { localStorage.setItem('iq-lang', l); } catch (_) {}
    const url = new URL(location.href); url.searchParams.delete('lang'); location.href = url.href;
  }
  window.IQ_I18N = {langue: L, LANGS, t, changer, manquants: () => [...manque], loc: LANGS[L].loc};
})();
