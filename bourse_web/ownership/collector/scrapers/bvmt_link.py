"""Link company names found in the parsed documents to securities (ISIN, or NAME:<key> for shares delisted
before 2021 that only appear in old bulletins), no LLM.

    python -m ownership.collector.scrapers.bvmt_link --out raw          (run after prices, bulletin notices, thresholds, insiders)

Aliases per security: issuer list (ticker, short name, legal name, referentiel name), security master (mnemonic,
label, issuer) and every name printed in the bulletins (prices_history: old names -> ISIN through
legacy_names, delisted names -> NAME:<key>). Matching, in order: exact ticker / mnemonic; a ticker written in
the name ("SFBT - Société ...", "... - BT -"); name similarity (token Jaccard, or all alias tokens contained
in the name) >= MIN_SCORE and ahead of the next security by MARGIN.
Reused tickers: an exact ticker loses to a clear name (`name_over_ticker`, score >= 0.85) when none of the name's words
(the ticker itself and words used by 3+ securities excluded) belongs to the ticker's security: "TL - Tunisie Leasing"
in old block-trade notices = Tunisie Leasing, while "TL" alone in old bulletins = Tunisie Lait (delisted, NAME:TL).

Adds columns in place (re-runs replace them):
  block_trades.csv            isin, security_id, link_method, link_score
  threshold_declarations.csv  target_isin, target_security_id, target_link_method, target_link_score
  insider_declarations.csv / insider_operations.csv   issuer_isin, issuer_security_id, issuer_link_method, ...
  foreign_holdings_snapshots.csv  isin, security_id, link_method, link_score
  issuer_snapshots/<latest>/shareholders.csv  holder_isin, holder_security_id, ... (strict: group entities rejected)
  issuer_snapshots/<latest>/board.csv  member_* and behalf_* (company board members / represented shareholders)
  bulletin_notices.csv        linked_isins, linked_security_ids (ISINs printed + mnemonics + «names»)
Report: <out>/checks/link_report.txt (match rates, most frequent unmatched names).
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ownership.collector.scrapers.bvmt_pricehist import key

MIN_SCORE = 0.75
MARGIN = 0.08
# only articles and legal forms: words such as TUNISIENNE / COMPAGNIE / GROUPE tell companies apart (STAR vs
# ASTREE); frequent words get a low weight instead (see Resolver.w)
STOP = {"SOCIETE", "STE", "DE", "DES", "DU", "D", "LA", "LE", "LES", "L", "ET", "SA", "S", "A", "EN", "AU", "AUX",
        "CIE", "SPA", "SARL", "STE.", "THE", "OF"}
EXTRA_STOP: set = set()
# renames seen in the notices, not in the price files' names (add here when found)
RENAMES = {"GENERAL LEASING": "TN0006610018",           # "ATTIJARI LEASING EX GENERAL LEASING" (2008)
           # full legal name never printed by the exchange ("SPDIT - Sté de Place. et de Dévelop. Indus. et Touris.")
           "SOCIETE DE PLACEMENT ET DE DEVELOPPEMENT INDUSTRIEL ET TOURISTIQUE": "TN0001400704",
           "SNMVT": "TN0001000108",               # Monoprix's legal name in initials (its own statements, 2026-11-14)
           "STB BANK": "TN0002600955",            # STB's name since its rebranding ("STB BANK (société Mère)", scope tables)
           }


def tokens(s) -> set:
    return {t for t in key(s).split() if t not in STOP and len(t) > 1}


class Resolver:
    def __init__(self, out: Path):
        b = out / "bvmt"
        hd = b / "histdata" / "derived"
        self.alias: dict[str, set] = defaultdict(set)        # security_id -> alias strings
        self.ticker: dict[str, str] = {}                      # TICKER -> security_id
        self.isin: dict[str, str] = {}                        # security_id -> isin ('' for NAME: ids)
        self.canon: dict[str, str] = {}                       # any ISIN of an issuer -> its main share ISIN
        if (hd / "securities_latest.csv").exists():
            s = pd.read_csv(hd / "securities_latest.csv", dtype=str).fillna("")
            for code, g in s.groupby("codeEmetteur"):
                main = g[(g.nature == "AA") & (g.grp_description == "Ligne Mère")]
                main = main.isincode.iloc[0] if len(main) else (code if code in set(g.isincode) else "")
                if main:
                    for i in g.isincode:
                        self.canon[i] = main
            s = s[s.nature.isin(["AA", "ADP", "AAR"]) | s.isincode.isin(s.codeEmetteur)]
            for r in s.itertuples():
                self._add(r.isincode, r.isincode, r.lib_valeur, r.emetteur)
                if r.mnemo.strip():
                    self.ticker.setdefault(r.mnemo.strip().upper(), self.canon.get(r.isincode, r.isincode))
        if (hd / "issuers.csv").exists():
            for r in pd.read_csv(hd / "issuers.csv", dtype=str).fillna("").itertuples():
                sid = r.issuer_code
                self._add(sid, sid, r.name_fr, r.legal_name, r.referentiel_name)
                for t in (r.ticker, r.name_fr):
                    if t.strip() and len(t.strip()) <= 12:
                        self.ticker.setdefault(key(t), self.canon.get(sid, sid))
        ph = b / "prices_history.csv"
        if ph.exists():
            h = pd.read_csv(ph, usecols=["security_id", "isin", "ticker", "name"], dtype=str).fillna("")
            h = h.drop_duplicates(["security_id", "name", "ticker"])
            for r in h.itertuples():
                self._add(r.security_id, r.isin, r.name)
                sid = self.canon.get(r.security_id, r.security_id)
                if r.ticker.strip():
                    self.ticker.setdefault(r.ticker.strip().upper(), sid)
                # old names start with a short name before " - " ("ADWYA - Société Adwya")
                head = re.split(r"\s+[-–]\s+", r.name)[0]
                if 2 <= len(head) <= 12 and head.upper() == head:
                    self.ticker.setdefault(key(head), sid)
        for old, isin in RENAMES.items():                     # former names not printed with an ISIN
            if isin in self.isin:
                self.alias[isin].add(old)
        self.tok = {sid: [self._tokens(a) for a in al] for sid, al in self.alias.items()}
        self.tok = {sid: [t for t in ts if t] for sid, ts in self.tok.items()}
        df = Counter(t for ts in self.tok.values() for t in set().union(*ts) if ts)     # securities per word
        self.w = {t: 1.0 / c for t, c in df.items()}          # rare words weigh more ("ASTREE" vs "ASSURANCE")
        self.generic = {t for t, c in df.items() if c > 2}
        self.concat: dict[str, set] = defaultdict(set)       # "EUROCYCLES" = "EURO CYCLES"
        for sid, al in self.alias.items():
            for a in al:
                c = self._concat(a)
                if len(c) >= 5:
                    self.concat[c].add(sid)
        self.cache: dict = {}

    def _add(self, sid, isin, *names):
        if not sid:
            return
        sid = self.canon.get(sid, sid)
        isin = self.canon.get(isin, isin)
        self.isin.setdefault(sid, isin or "")
        for n in names:
            if n and str(n).strip():
                self.alias[sid].add(str(n).strip())

    @staticmethod
    def _tokens(s) -> frozenset:
        # singular form ("ASSURANCES" = "ASSURANCE"); STOP words already removed by tokens()
        def stem(t):                                          # ASSURANCES = ASSURANCE, NATIONALE = NATIONAL
            t = t[:-1] if len(t) > 4 and t.endswith("S") else t
            return t[:-1] if len(t) > 5 and t.endswith("E") else t
        return frozenset(stem(t) for t in tokens(s) if t not in EXTRA_STOP and not t.isdigit())   # no prices

    @staticmethod
    def _concat(s) -> str:
        return "".join(t for t in key(s).split() if t not in STOP and t not in EXTRA_STOP)

    def resolve(self, name: str, ticker: str = "") -> tuple[str, str, str, float]:
        """-> (isin, security_id, method, score); empty strings when not found"""
        k = (name or "", ticker or "")
        if k in self.cache:
            return self.cache[k]
        res = self._resolve(*k)
        self.cache[k] = res
        return res

    # words that make a DIFFERENT entity of the same group: "AIR LIQUIDE INTERNATIONAL" (parent of the listed
    # Air Liquide Tunisie), "LAND'OR HOLDING", "AB-Corporation", "SICAR INVEST"
    STRUCT = {"INTERNATIONAL", "HOLDING", "CORPORATION", "INVEST", "INVESTMENT", "CAPITAL", "PARTICIPATION",
              "FINANCE", "FINANCIERE", "GROUP", "GROUPE", "SICAR", "SICAF", "FUND", "FONDS", "IMMOBILIERE",
              "LEASING", "ASSURANCE", "VIE", "BANK", "BANQUE", "TRADING", "INDUSTRIE", "DISTRIBUTION",
              "EQUITY", "SICAV", "ASSET", "MANAGEMENT", "GESTION", "PROJECT", "VENTURE",
              "SERVICE", "SERVICES", "NEGOCE", "TRANSPORT", "PROMOTION", "EXPORT"}   # "AIR LIQUIDE TUNISIE SERVICES"

    def resolve_strict(self, name: str) -> tuple[str, str, str, float]:
        """For shareholder / board names: like resolve(), but rejected when the name carries a structure word
        (holding, international, invest...) that none of the security's own names has."""
        g = self.resolve(name)
        if not g[1]:
            return g
        own = frozenset().union(*self.tok.get(g[1], [frozenset()]))
        extra = {t for t in self._tokens(name) - own}
        stem = lambda t: t[:-1] if len(t) > 4 and t.endswith("S") else t
        is_struct = lambda t: stem(t) in self.STRUCT or (len(t) > 5 and t.endswith("E") and t[:-1] in self.STRUCT)
        if any(is_struct(t) for t in extra):
            return ("", "", "rejected_strict", g[3])
        shared = self._tokens(name) & own
        if g[2] == "name" and shared and all(is_struct(t) for t in shared):   # "SICAR INVEST" ~ TUNINVEST SICAR
            return ("", "", "rejected_strict", g[3])
        return g

    def _resolve(self, name: str, ticker: str):
        hit = lambda sid, m, sc: (self.isin.get(sid, ""), sid, m, sc)
        t = key(ticker)
        if t and t in self.ticker:
            sid = self.ticker[t]
            # old tickers were reused ("TL" = Tunisie Lait, also printed for Tunisie Leasing): a clear name that shares
            # no distinctive word with the ticker's security wins
            nt = self._tokens(name) - {t} if name else frozenset()          # the ticker word itself is not evidence
            own = frozenset().union(*self.tok.get(sid, [frozenset()]))
            if nt and not any(self.w.get(x, 1.0) >= 0.5 for x in nt & own):    # shared words used by 3+ securities don't count
                alt = self._resolve(re.sub(rf"^\s*{re.escape(ticker.strip())}\s*[-–]\s*", "", name), "")
                if alt[1] and alt[1] != sid and alt[3] >= 0.85:
                    return (alt[0], alt[1], "name_over_ticker", alt[3])
            return hit(sid, "ticker", 1.0)
        for m in re.finditer(r"(?:^|[-–«(]\s*)([A-Z][A-Z0-9&. ]{1,11}?)(?=\s*(?:[-–»)]|$))", name or ""):
            c = key(m.group(1))
            if c in self.ticker and c not in STOP:
                return hit(self.ticker[c], "ticker_in_name", 0.95)
        words = key(name).split()                              # "STEQ SA": name starts with a ticker
        if words and words[0] in self.ticker and len(words[0]) >= 3:
            sid = self.ticker[words[0]]
            known = set().union(*self.tok.get(sid, [frozenset()])) | {"SA"}
            if set(self._tokens(" ".join(words[1:]))) <= known:
                return hit(sid, "ticker_in_name", 0.9)
        c = self._concat(name)
        if c in self.concat and len({self.isin.get(x) or x for x in self.concat[c]}) == 1:
            return hit(sorted(self.concat[c])[0], "name", 1.0)
        n = self._tokens(name)
        if not n:
            return "", "", "", 0.0
        best: dict[str, float] = {}
        exact = {self.isin.get(sid) or sid for sid, ts in self.tok.items() if n in ts}
        if len(exact) == 1:                                    # same words as one company's name -> that one
            sid = next(sid for sid, ts in self.tok.items() if n in ts)
            sid = next((x for x, ts in self.tok.items() if n in ts and not x.startswith("NAME:")), sid)
            return hit(sid, "name", 1.0)
        for sid, ts in self.tok.items():
            sc = 0.0
            for a in ts:
                inter = a & n
                if not inter:
                    continue
                wt = lambda x: sum(self.w.get(t, 1.0) for t in x)
                s1 = wt(inter) / wt(a | n)                              # weighted Jaccard
                distinctive = bool(inter - self.generic)
                if distinctive and a <= n and (len(a) >= 2 or len(next(iter(a))) >= 5):
                    s1 = max(s1, 0.8 + 0.2 * len(a) / len(n))
                elif distinctive and n <= a and (len(n) >= 2 or len(next(iter(n))) >= 5):   # "WIFAK BANK", "TELNET"
                    s1 = max(s1, 0.7 + 0.15 * len(n) / len(a))
                sc = max(sc, s1)
            if sc:
                best[sid] = sc
        if not best:
            return "", "", "", 0.0
        ranked = sorted(best.items(), key=lambda x: -x[1])
        sid, sc = ranked[0]
        # the runner-up only matters if it is another company (same ISIN reached by two ids is fine)
        # an old NAME: id tied with an ISIN is usually the same company printed before 2021 -> prefer the ISIN
        if sid.startswith("NAME:"):
            alt = next(((i, s2) for i, s2 in ranked[1:] if not i.startswith("NAME:") and s2 >= sc - 1e-9), None)
            if alt:
                sid, sc = alt
        other = next((s2 for i, s2 in ranked if i != sid and (self.isin.get(i) != self.isin.get(sid) or not self.isin.get(sid))
                      and not (i.startswith("NAME:") and s2 <= sc)), 0.0)
        if sc >= MIN_SCORE and sc - other >= MARGIN:
            return hit(sid, "name", round(sc, 3))
        return "", "", f"ambiguous:{sid}" if sc >= MIN_SCORE else "", round(sc, 3)


def _apply(df: pd.DataFrame, res: Resolver, name_cols: list[str], ticker_col: str | None, prefix: str) -> pd.DataFrame:
    cols = [f"{prefix}isin", f"{prefix}security_id", f"{prefix}link_method", f"{prefix}link_score"]
    df = df.drop(columns=[c for c in cols if c in df.columns])
    out = []
    for _, r in df.iterrows():
        got = ("", "", "", 0.0)
        for c in name_cols:
            g = res.resolve(str(r.get(c, "") or ""), str(r.get(ticker_col, "") or "") if ticker_col else "")
            if g[1]:
                got = g
                break
            if not got[2] and g[2]:
                got = g
        out.append(got)
    df[cols] = pd.DataFrame(out, index=df.index, columns=cols)
    return df


def build(out: Path) -> dict:
    b = out / "bvmt"
    res = Resolver(out)
    rep, stats = [], {}
    say = lambda s="": (rep.append(s), print(s))
    say(f"aliases: {sum(len(v) for v in res.alias.values())} for {len(res.alias)} securities, {len(res.ticker)} tickers")
    jobs = [("block_trades.csv", ["company"], "ticker", ""),
            ("threshold_declarations.csv", ["target", "listing_company"], None, "target_"),
            ("insider_declarations.csv", ["issuer", "listing_company"], None, "issuer_"),
            ("insider_operations.csv", ["issuer"], None, "issuer_"),
            ("foreign_holdings_snapshots.csv", ["company"], "company", "")]     # names are often tickers (DH, ECYCL)
    for fname, cols, tcol, prefix in jobs:
        p = b / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        df = _apply(df, res, cols, tcol, prefix)
        df.to_csv(p, index=False)
        ok = df[f"{prefix}security_id"] != ""
        has_name = df[cols].apply(lambda r: any(str(x).strip() for x in r), axis=1)
        stats[fname] = round(ok[has_name].mean(), 3)
        say(f"\n{fname}: linked {ok.sum()}/{has_name.sum()} rows with a name ({ok[has_name].mean():.1%}); "
            f"methods {df[f'{prefix}link_method'].str.replace(r':.*', '', regex=True).value_counts().to_dict()}")
        un = Counter(str(r[cols[0]]).strip() for _, r in df[~ok & has_name].iterrows() if str(r[cols[0]]).strip())
        say("  most frequent unlinked: " + "; ".join(f"{n} ({c})" for n, c in un.most_common(15)))
    snaps = sorted((b / "issuer_snapshots").glob("*/shareholders.csv"))
    if snaps:                                  # latest snapshot: shareholders / board members that are listed companies
        d0 = snaps[-1].parent
        for fname, col, prefix in (("shareholders.csv", "shareholder", "holder_"), ("board.csv", "member", "member_"),
                                   ("board.csv", "on_behalf_of", "behalf_")):
            df = pd.read_csv(d0 / fname, dtype=str, keep_default_na=False)
            cols = [f"{prefix}isin", f"{prefix}security_id", f"{prefix}link_method", f"{prefix}link_score"]
            df = df.drop(columns=[c for c in cols if c in df.columns])
            df[cols] = pd.DataFrame([res.resolve_strict(n) if n.strip() else ("", "", "", 0.0) for n in df[col]],
                                    index=df.index, columns=cols)
            df.to_csv(d0 / fname, index=False)
            ok = df[f"{prefix}security_id"] != ""
            say(f"\n{d0.name}/{fname} [{col}]: {ok.sum()} of {(df[col].str.strip() != '').sum()} names are listed "
                f"securities ({(df[f'{prefix}link_method'] == 'rejected_strict').sum()} rejected as a different group entity)")
    p = b / "bulletin_notices.csv"
    if p.exists():
        n = pd.read_csv(p, dtype=str, keep_default_na=False)
        n = n.drop(columns=[c for c in ("linked_isins", "linked_security_ids") if c in n.columns])
        # securities already linked in the rows parsed from a notice (block trades, threshold declarations)
        from_rows = defaultdict(list)
        for fname, col in (("block_trades.csv", "security_id"), ("threshold_declarations.csv", "target_security_id")):
            if (b / fname).exists():
                d = pd.read_csv(b / fname, dtype=str, keep_default_na=False)
                if "notice_id" in d.columns:
                    for nid, sid in zip(d.notice_id, d[col]):
                        if nid and sid:
                            from_rows[nid].append(sid)
        li, ls = [], []
        for r in n.itertuples():
            sids = list(from_rows.get(r.id, []))
            for i in r.isins.split():
                sids.append(i)
            for m in r.mnemonics.split():
                sids.append(res.ticker.get(key(m), ""))
            for c in [x.strip() for x in r.companies.split("|") if x.strip()] or [r.title]:
                sids.append(res.resolve(c)[1])
            sids = [s for s in dict.fromkeys(sids) if s]
            ls.append(" ".join(sids))
            li.append(" ".join(dict.fromkeys(res.isin.get(s, s if s.startswith("TN") else "") for s in sids if
                                             res.isin.get(s, s if s.startswith("TN") else ""))))
        n["linked_isins"], n["linked_security_ids"] = li, ls
        n.to_csv(p, index=False)
        ok = n.linked_security_ids != ""
        stats["bulletin_notices.csv"] = round(ok.mean(), 3)
        say(f"\nbulletin_notices.csv: {ok.sum()}/{len(n)} notices linked to >= 1 security ({ok.mean():.1%}); by type: "
            + str(n.assign(ok=ok).groupby("type").ok.mean().round(2).sort_values().to_dict()))
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "checks" / "link_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw")
    build(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
