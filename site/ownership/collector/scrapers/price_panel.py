"""One daily table per share: bulletin prices + traded volume, number of trades, turnover, with the source of each.

    python -m ownership.collector.scrapers.price_panel --out test4

Inputs (all under <out>/bvmt unless said): prices_history.csv (bulletins 2004-2026, prices only), histo_cotation_daily.csv
(the exchange's yearly files 2008-2025: volume INCLUDING block trades, trades, turnover; 2008-2015 from Internet Archive
copies of the old site, = physionomie 99.97-100 % of share-days), histdata/derived/equity_daily.csv
(exchange data files 2026: order-book volume + block volume), block_trades.csv (bulletin notices 2004-2021),
<out>/ilboursa/daily_unadjusted.csv (ilboursa 2006-11 -> today: order-book volume, block trades NOT included),
physionomie_daily.csv (old site's daily "Physionomie boursière" 2004-01 -> 2014-01: official volume INCLUDING blocks, trades,
turnover, close), cours_archive_daily.csv (old site's "Etat des Cours" 2007-10 -> 2014-01: order book, depth).

Output <out>/bvmt/prices_history_plus.csv = prices_history + columns
  volume          shares traded that day, block trades included
  volume_book     central order book only (ilboursa; histdata volume_shares in 2026)
  block_shares    block-trade shares; block_source = histdata (2026) | bulletin_notice (2004-2021-08) |
                  official_minus_book (2021-09 -> 2025: official volume - ilboursa order book)
  trades, turnover_tnd   (official files only)
  vwap, bid_qty, bid, ask, ask_qty   end-of-day order book (old site's archive 2007-2014 only)
  volume_source   histo_cotation (2008-2025) | histdata (2026) | physionomie (2004-2007) | cours_archive+blocks | ilboursa+blocks (book + known blocks; blocks after 2021-08 outside
                  histdata unknown -> lower bound) | untraded | '' (no volume source for that day)
  source          bulletin | histo_cotation | cours_archive | physionomie | ilboursa: rows for sessions without a bulletin
                  of ours come from the official files first, else ilboursa (raw prices, see scrapers/ilboursa.py);
                  physionomie rows have the close only (+ open / high / low from ilboursa when its close agrees)
Report: <out>/checks/price_panel_report.txt (coverage of volume by year, agreement between sources).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build(out: Path) -> str:
    b = out / "bvmt"
    ph = pd.read_csv(b / "prices_history.csv", low_memory=False, parse_dates=["date"])
    ph = ph.drop_duplicates(["security_id", "date"], keep="last")
    key = ["security_id", "date"]
    L = []

    hc = b / "histo_cotation_daily.csv"
    if hc.exists():
        h = pd.read_csv(hc, low_memory=False, parse_dates=["date"], dtype={"group": str, "code": str})
        h = h[(h.kind == "share") & h.security_id.notna()]
        # a share can appear in two groups on one day (move between segments): add them up
        h = h.groupby(key, as_index=False).agg(h_volume=("volume", "sum"), h_trades=("trades", "sum"),
                                               h_turnover=("turnover_tnd", "sum"), h_ok=("turnover_ok", "min"),
                                               h_open=("open", "first"), h_close=("close", "last"),
                                               h_high=("high", "max"), h_low=("low", "min"),
                                               h_ref=("ref_price", "first"), h_name=("name", "first"),
                                               h_isin=("isin", "first"))
    else:
        h = pd.DataFrame(columns=key)
    hd = b / "histdata" / "derived" / "equity_daily.csv"
    if hd.exists():
        e = pd.read_csv(hd, low_memory=False, parse_dates=["date"],
                        usecols=["date", "isin", "volume_shares", "block_shares", "trades", "turnover_tnd",
                                 "block_turnover_tnd", "source"])
        e = e[(e.source != "bulletin") & e.volume_shares.notna()]
        isin2sid = ph.dropna(subset=["isin"]).drop_duplicates("isin").set_index("isin").security_id
        e["security_id"] = e["isin"].map(isin2sid)
        e = e.dropna(subset=["security_id"]).rename(columns={"volume_shares": "e_book", "block_shares": "e_block",
                                                             "trades": "e_trades", "turnover_tnd": "e_turn",
                                                             "block_turnover_tnd": "e_bturn"})
        e = e.drop_duplicates(key)[key + ["e_book", "e_block", "e_trades", "e_turn", "e_bturn"]]
    else:
        e = pd.DataFrame(columns=key)
    il = out / "ilboursa" / "daily_unadjusted.csv"
    if il.exists():
        u = pd.read_csv(il, parse_dates=["date"], low_memory=False)
        u = u.drop_duplicates(key)[key + ["volume_book", "open_raw", "high_raw", "low_raw", "close_raw", "price_check"]]
    else:
        u = pd.DataFrame(columns=key + ["volume_book"])
    ca = b / "cours_archive_daily.csv"                # old site's daily "Etat des Cours" 2007-2014 (order book, depth)
    if ca.exists():
        c = pd.read_csv(ca, parse_dates=["date"], low_memory=False)
        c = c[(c.kind == "share") & c.security_id.notna()].drop_duplicates(key)
        c = c.rename(columns={"volume": "c_volume", "trades": "c_trades", "open": "c_open", "high": "c_high", "low": "c_low",
                              "close": "c_close"})[key + ["c_volume", "c_trades", "c_open", "c_high", "c_low", "c_close",
                                                          "vwap", "bid_qty", "bid", "ask", "ask_qty"]]
    else:
        c = pd.DataFrame(columns=key)
    pf = b / "physionomie_daily.csv"
    if pf.exists():
        f = pd.read_csv(pf, parse_dates=["date"], low_memory=False)
        f = f[f.security_id.notna() & f.volume.notna()]
        f = f.groupby(key, as_index=False).agg(f_volume=("volume", "sum"), f_trades=("trades", "sum"),
                                               f_turn=("turnover_tnd", "sum"), f_close=("close", "last"))
    else:
        f = pd.DataFrame(columns=key)
    bt = pd.read_csv(b / "block_trades.csv", parse_dates=["trade_date"]).dropna(subset=["security_id"])
    bq = bt.groupby(["security_id", "trade_date"]).quantity.sum().rename("bt_block").reset_index() \
        .rename(columns={"trade_date": "date"})
    last_block_notice = bt.trade_date.max()

    # rows for sessions without a bulletin of ours, by source priority (a session is taken from the first source that
    # has it): official yearly files, old site's "Etat des Cours" (OHLC), physionomie (official close; open / high / low
    # from ilboursa when its close agrees), ilboursa
    bdays = set(ph.date)
    cand = []
    if len(h):
        g = h[h.h_volume > 0]
        cand.append(pd.DataFrame({"security_id": g.security_id, "date": g.date, "isin": g.h_isin, "name": g.h_name,
                                  "ref_price": g.h_ref, "open": g.h_open, "high": g.h_high, "low": g.h_low,
                                  "close": g.h_close, "last": g.h_close, "source": "histo_cotation"}))
    if len(c):
        g = c[c.c_close.notna()]
        cand.append(pd.DataFrame({"security_id": g.security_id, "date": g.date, "open": g.c_open, "high": g.c_high,
                                  "low": g.c_low, "close": g.c_close, "last": g.c_close, "source": "cours_archive"}))
    if len(f):
        g = f[f.f_close.notna()]
        if len(u):
            g = g.merge(u[key + ["open_raw", "high_raw", "low_raw", "close_raw"]], on=key, how="left")
            agree = (g.close_raw / g.f_close - 1).abs() <= 0.005
        else:
            g = g.assign(open_raw=pd.NA, high_raw=pd.NA, low_raw=pd.NA)
            agree = pd.Series(False, index=g.index)
        cand.append(pd.DataFrame({"security_id": g.security_id, "date": g.date, "open": g.open_raw.where(agree),
                                  "high": g.high_raw.where(agree), "low": g.low_raw.where(agree), "close": g.f_close,
                                  "last": g.f_close, "source": "physionomie"}))
    if len(u):
        cand.append(pd.DataFrame({"security_id": u.security_id, "date": u.date, "open": u.open_raw, "high": u.high_raw,
                                  "low": u.low_raw, "close": u.close_raw, "last": u.close_raw, "source": "ilboursa"}))
    add, taken = [], set(bdays)
    for g in cand:
        g = g[~g.date.isin(taken)]
        if len(g):
            add.append(g)
            taken |= set(g.date)
    p = ph.assign(source="bulletin")
    if add:
        a = pd.concat(add, ignore_index=True)
        names = ph.drop_duplicates("security_id", keep="last").set_index("security_id")
        for col in ("isin", "name", "market", "ticker"):
            a[col] = a[col].fillna(a.security_id.map(names[col])) if col in a else a.security_id.map(names[col])
        p = pd.concat([p, a], ignore_index=True)

    p = p.merge(h[key + ["h_volume", "h_trades", "h_turnover", "h_ok"]] if len(h) else h, on=key, how="left")
    p = p.merge(e, on=key, how="left") if len(e) else p
    p = p.merge(u[key + ["volume_book"]], on=key, how="left")
    p = p.merge(bq, on=key, how="left")
    if len(c):
        p = p.merge(c[key + ["c_volume", "c_trades", "vwap", "bid_qty", "bid", "ask", "ask_qty"]], on=key, how="left")
    if len(f):
        p = p.merge(f[key + ["f_volume", "f_trades", "f_turn"]], on=key, how="left")
    for col in ("h_volume", "e_book", "e_block", "volume_book", "bt_block", "h_trades", "h_turnover", "e_trades", "e_turn",
                "e_bturn", "c_volume", "c_trades", "f_volume", "f_trades", "f_turn"):
        if col not in p:
            p[col] = pd.NA
    p["volume"] = pd.NA
    p["volume_source"] = ""
    m = p.h_volume.notna()
    p.loc[m, ["volume", "volume_source"]] = list(zip(p.h_volume[m], ["histo_cotation"] * m.sum()))
    m = p.volume.isna() & p.e_book.notna()
    p.loc[m, "volume"] = p.e_book[m] + p.e_block[m].fillna(0)
    p.loc[m, "volume_source"] = "histdata"
    m = p.volume.isna() & p.f_volume.notna()          # physionomie: official, blocks included
    p.loc[m, "volume"] = p.f_volume[m]
    p.loc[m, "volume_source"] = "physionomie"
    m = p.volume.isna() & p.c_volume.notna()          # archive = order book (equal to ilboursa on every day compared)
    p.loc[m, "volume"] = p.c_volume[m] + p.bt_block[m].fillna(0)
    p.loc[m, "volume_source"] = "cours_archive+blocks"
    m = p.volume.isna() & p.volume_book.notna()
    p.loc[m, "volume"] = p.volume_book[m] + p.bt_block[m].fillna(0)
    p.loc[m, "volume_source"] = "ilboursa+blocks"
    p["block_shares"] = p.e_block.where(p.e_block.notna(), p.bt_block)
    p["block_source"] = p.e_block.notna().map({True: "histdata", False: ""})
    p.loc[p.e_block.isna() & p.bt_block.notna(), "block_source"] = "bulletin_notice"
    # after the bulletin notices stop (2021-08) and before histdata (2026): official volume - order book (ilboursa) =
    # block volume, when the gap is beyond ilboursa's rounding of adjusted volumes (+-2 shares or 1 %)
    gap_v = p.h_volume - p.volume_book
    m = p.block_shares.isna() & (p.date > last_block_notice) & (gap_v > (p.h_volume * 0.01).clip(lower=2))
    p.loc[m, "block_shares"] = gap_v[m]
    p.loc[m, "block_source"] = "official_minus_book"
    p["volume_book"] = p.volume_book.where(p.volume_book.notna(), p.e_book).where(lambda v: v.notna(), p.c_volume)
    p["trades"] = p.h_trades.where(p.h_trades.notna(), p.e_trades).where(lambda v: v.notna(), p.f_trades) \
        .where(lambda v: v.notna(), p.c_trades)
    turn_h = p.h_turnover.where(p.h_ok.astype("boolean").fillna(False))
    p["turnover_tnd"] = turn_h.where(turn_h.notna(), p.e_turn + p.e_bturn.fillna(0)).where(lambda v: v.notna(), p.f_turn)
    untraded = p.volume.isna() & (p.open.isna() | p.open.le(0)) & (p.source == "bulletin") & (p.date >= "2006-11-13")
    p.loc[untraded, ["volume", "volume_source"]] = [0, "untraded"]
    p.loc[p.volume_source.eq("ilboursa+blocks") & (p.date > last_block_notice), "volume_source"] = "ilboursa_book"
    p = p.drop(columns=[col for col in p.columns if col.startswith(("h_", "e_", "c_", "f_")) or col == "bt_block"])
    p = p.sort_values(["date", "security_id"])
    p.to_csv(b / "prices_history_plus.csv", index=False)

    traded = p[p.open.gt(0) | p.source.ne("bulletin")]
    y = traded.assign(y=traded.date.dt.year).groupby("y").agg(
        traded_rows=("security_id", "size"),
        with_volume=("volume", lambda s: s.notna().mean()),
        official=("volume_source", lambda s: s.isin(["histo_cotation", "histdata", "physionomie", "cours_archive+blocks"]).mean()),
        ilboursa=("volume_source", lambda s: s.str.startswith("ilboursa").mean()),
        with_turnover=("turnover_tnd", lambda s: s.notna().mean()))
    L.append(f"prices_history_plus: {len(p):,} rows, {p.date.min().date()} -> {p.date.max().date()}; rows added for "
             f"sessions without a bulletin: {p.source.value_counts().to_dict()}")
    L.append("traded share-days by year (bulletin open > 0 or added rows):\n" + y.round(3).to_string())
    L.append("volume_source: " + str(p.volume_source.value_counts().to_dict()))
    both = p[p.volume_source.eq("histo_cotation") & p.volume_book.notna()]
    if len(both):
        book_plus = both.volume_book + both.block_shares.where(both.block_source != "official_minus_book").fillna(0)
        close = lambda a, b: (a - b).abs() <= (b * 0.01).clip(lower=2)      # ilboursa rounds ADJUSTED volumes
        L.append(f"\nofficial volume vs ilboursa book volume on {len(both):,} share-days {both.date.min().year}-{both.date.max().year}: equal within +-2 shares / "
                 f"1 % {close(both.volume_book, both.volume).mean():.1%}; with the known blocks added "
                 f"{close(book_plus, both.volume).mean():.1%}; ilboursa higher {(both.volume_book > both.volume * 1.01 + 2).mean():.1%}"
                 f" (the rest: official > book = block trades, see block_source = official_minus_book)")
        yy = both.assign(y=both.date.dt.year, eq=close(book_plus, both.volume)).groupby("y").eq.mean().round(3)
        L.append("  equal (book + known blocks) by year: " + str(yy.to_dict()))
    L.append("block_source: " + str(p.block_source.value_counts().to_dict()))
    rep = "\n".join(L)
    (out / "checks").mkdir(exist_ok=True)
    (out / "checks" / "price_panel_report.txt").write_text(rep + "\n", encoding="utf-8")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    print(build(Path(ap.parse_args().out)))


if __name__ == "__main__":
    main()
