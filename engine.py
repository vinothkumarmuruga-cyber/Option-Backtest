"""
Backtest engine for the "Nifty_CE_ITM_BEP_Overlay VWAP" Pine Script strategy.

Signal logic is a bar-by-bar port of Signal 3 / Signal 4 from the script:
  Signal 3 : CE bar up   + PE bar down, CE (ATM) touches a PE-VWAP line AND PE (ATM) touches a CE-VWAP line
  Signal 4 : PE bar up   + CE bar down, same touch rule
Trade rules (entry filters, SL, target, trail, exits) follow the buying-only framework.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from io import BytesIO

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #


@dataclass
class Params:
    # strike selection
    # "Open strike + roll on line break" | "Open strike (no roll)" | "Fixed strike"
    strike_mode: str = "Open strike + roll on line break"
    fixed_strike: int = 0
    strike_step: int = 50
    roll_jump: int = 100          # strike shift (points) when the outermost VWAP line breaks
    roll_source: str = "CE"       # "CE": CE LTP vs PE VWAP lines (as on the chart) | "PE": PE LTP vs CE VWAP lines
    carry_rate: float = 6.5       # % p.a., only used to turn parity forward into spot (open strike)
    # signal (same as Pine inputs)
    touch_tol: float = 0.5
    pair_gap: int = 50
    only_change: bool = True
    reset_daily: bool = True
    show3: bool = True
    show4: bool = True
    # entry filters
    f_vwap_side: bool = True      # bought LTP > VWAP and opposite LTP < VWAP
    f_bep: bool = True            # BEP rising / vs previous-day BEP
    bep_lookback: int = 5
    f_gap: bool = True            # LTP - touched VWAP line small
    max_gap_pct: float = 10.0
    f_chop: bool = True           # 2+ flips within N minutes -> skip
    chop_minutes: int = 30
    entry_start: str = "09:45"
    entry_end: str = "14:30"
    squareoff: str = "15:15"
    trade_itm: int = 0            # 0 = ATM, 1 = 1 strike ITM ...
    entry_wait_bars: int = 3      # bars allowed to break signal-bar high
    # exits
    sl_cap_pct: float = 20.0
    min_sl_pct: float = 3.0
    use_vwap_sl: bool = True
    rr: float = 1.5
    partial_pct: float = 50.0
    trail_pct: float = 15.0
    exit_on_opposite: bool = True
    # risk / costs
    max_trades_day: int = 3
    max_consec_sl: int = 2
    lot_size: int = 65
    lots: int = 1
    slippage: float = 0.5         # points per fill
    brokerage: float = 20.0       # Rs per order
    capital: float = 200000.0


# --------------------------------------------------------------------------- #
# Data loading / normalising
# --------------------------------------------------------------------------- #

OPT_RE = re.compile(r"(\d{1,2}[A-Za-z]{3}\d{2,4})(CE|PE|C|P)(\d+(?:\.\d+)?)$", re.I)
OPT_RE2 = re.compile(r"(\d+(?:\.\d+)?)\s*[-_ ]?\s*(CE|PE)\b", re.I)

# Option Data Hub / Upstox downloader files: NIFTY_2026-11-24_25650_CE.csv
FILE_RE = re.compile(r"^(?P<idx>[A-Za-z]+)_(?P<exp>\d{4}-\d{2}-\d{2})_(?P<strike>\d+(?:\.\d+)?)_(?P<typ>CE|PE)\.(?:csv|xlsx|xls)$", re.I)

DT_NAMES = ["datetime", "timestamp", "date_time", "date/time", "time_stamp"]
TYPE_NAMES = ["type", "option_type", "optiontype", "cp", "right", "opt_type", "instrument_type", "call_put"]
STRIKE_NAMES = ["strike", "strike_price", "strikeprice"]
EXPIRY_NAMES = ["expiry", "expiry_date", "expirydate", "exp"]
SYMBOL_NAMES = ["symbol", "tradingsymbol", "trading_symbol", "instrument", "name"]
VOL_NAMES = ["volume", "vol", "qty", "traded_qty", "tradedqty"]


def _pick(cols, names):
    for n in names:
        if n in cols:
            return n
    return None


def read_file(name: str, content: bytes) -> pd.DataFrame:
    """Read csv / xlsx / xls (all sheets) into one raw DataFrame."""
    low = name.lower()
    if low.endswith((".xlsx", ".xlsm", ".xls")):
        sheets = pd.read_excel(BytesIO(content), sheet_name=None)
        return pd.concat(sheets.values(), ignore_index=True)
    return pd.read_csv(BytesIO(content))


def iter_raw(name: str, content: bytes):
    """Yield (filename, raw DataFrame) for csv / xlsx / xls / zip (nested zips and subfolders ok)."""
    import zipfile
    low = name.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(BytesIO(content)) as z:
            for m in sorted(z.namelist()):
                base = m.rsplit("/", 1)[-1]
                if m.endswith("/") or m.startswith("__MACOSX") or base.startswith((".", "~$")):
                    continue
                if base.lower().endswith((".csv", ".xlsx", ".xlsm", ".xls", ".zip")):
                    yield from iter_raw(m, z.read(m))
    elif low.endswith((".csv", ".xlsx", ".xlsm", ".xls")):
        yield name, read_file(name, content)


def _parse_dt(d, cols, dayfirst):
    dtc = _pick(cols, DT_NAMES)
    if "date" in cols and "time" in cols:
        s = d["date"].astype(str).str.strip() + " " + d["time"].astype(str).str.strip()
    elif dtc is not None:
        s = d[dtc]
    else:
        raise ValueError("Need a 'datetime' column (or separate 'date' and 'time' columns).")
    if not pd.api.types.is_numeric_dtype(s) and s.astype(str).head(5).str.match(r"^\d{4}-\d{2}-\d{2}").all():
        dayfirst = False   # ISO dates are never day-first
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().abs().max() > 1e11 else "s"
        return pd.to_datetime(s, unit=unit) + pd.Timedelta(hours=5, minutes=30)
    ts = pd.to_datetime(s, dayfirst=dayfirst, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return ts


def load_spot(raw: pd.DataFrame, dayfirst: bool = False) -> pd.DataFrame:
    """Index (Nifty spot) candles: needs datetime (or date+time) and close; open optional."""
    d = raw.copy()
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    d["dt"] = _parse_dt(d, list(d.columns), dayfirst)
    if "close" not in d:
        raise ValueError("Spot file needs a 'close' column")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d["open"] = pd.to_numeric(d["open"], errors="coerce") if "open" in d else d["close"]
    return d.dropna(subset=["dt", "close"])[["dt", "open", "close"]].drop_duplicates("dt").sort_values("dt")


def normalize(raw: pd.DataFrame, dayfirst: bool = False, fname: str | None = None) -> pd.DataFrame:
    d = raw.copy()
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    cols = list(d.columns)

    d["dt"] = _parse_dt(d, cols, dayfirst)

    # ---- OHLC / volume
    for c in ["open", "high", "low", "close"]:
        if c not in cols:
            raise ValueError(f"Missing column: {c}")
        d[c] = pd.to_numeric(d[c], errors="coerce")
    vc = _pick(cols, VOL_NAMES)
    d["volume"] = pd.to_numeric(d[vc], errors="coerce").fillna(0) if vc else 0.0

    # ---- type / strike / expiry
    tc, kc, ec, sc = (_pick(cols, n) for n in (TYPE_NAMES, STRIKE_NAMES, EXPIRY_NAMES, SYMBOL_NAMES))
    typ = d[tc].astype(str).str.strip().str.upper() if tc else pd.Series(np.nan, index=d.index, dtype=object)
    strike = pd.to_numeric(d[kc], errors="coerce") if kc else pd.Series(np.nan, index=d.index, dtype=float)
    expiry = d[ec].astype(str).str.strip().str.upper() if ec else pd.Series(np.nan, index=d.index, dtype=object)

    if fname:
        mm = FILE_RE.match(fname.replace("\\", "/").rsplit("/", 1)[-1])
        if mm:
            typ = typ.fillna(mm["typ"].upper())
            strike = strike.fillna(float(mm["strike"]))
            expiry = expiry.fillna(f'{mm["idx"].upper()} {mm["exp"]}')

    if sc is not None and (typ.isna().any() or strike.isna().any() or expiry.isna().any()):
        sym = d[sc].astype(str).str.strip()
        m1 = sym.str.extract(OPT_RE)
        m2 = sym.str.extract(OPT_RE2)
        typ = typ.fillna(m1[1]).fillna(m2[1])
        strike = strike.fillna(pd.to_numeric(m1[2], errors="coerce")).fillna(pd.to_numeric(m2[0], errors="coerce"))
        expiry = expiry.fillna(m1[0].str.upper())

    typ = typ.astype(str).str.upper().str[0].map({"C": "CE", "P": "PE"})
    d["type"] = typ
    d["strike"] = strike.astype(float)
    d["expiry"] = expiry.fillna("ALL").astype(str)

    d = d.dropna(subset=["dt", "type", "strike", "open", "high", "low", "close"])
    d = d[["dt", "expiry", "type", "strike", "open", "high", "low", "close", "volume"]]
    d = d.drop_duplicates(["dt", "expiry", "type", "strike"], keep="last")
    return d.sort_values("dt").reset_index(drop=True)


def nearest_expiry_only(df: pd.DataFrame) -> pd.DataFrame:
    """Per index and day keep only the nearest expiry >= that day (downloader files overlap many expiries)."""
    tok = df["expiry"].astype(str).str.split().str[-1]
    ed = pd.to_datetime(tok, format="%Y-%m-%d", errors="coerce")
    alt = pd.to_datetime(tok, format="%d%b%y", errors="coerce")
    ed = ed.fillna(alt)
    if ed.isna().all():
        return df
    day = df["dt"].dt.normalize()
    ik = df["expiry"].astype(str).str.split().str[0].where(df["expiry"].astype(str).str.contains(" "), "")
    mn = ed.where(ed >= day).groupby([ik, day]).transform("min")
    return df[(ed == mn) | ed.isna()].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Demo data (synthetic - only to test the app)
# --------------------------------------------------------------------------- #


def make_demo(days: int = 5, seed: int = 7, base: int = 25650, expiry: str = "23NOV26", return_spot: bool = False, vol: float = 5.0):
    rng = np.random.default_rng(seed)
    erf = np.vectorize(math.erf)
    N = lambda x: 0.5 * (1 + erf(x / math.sqrt(2)))
    strikes = np.arange(base - 500, base + 501, 50)
    start = date(2026, 11, 16)
    ds, d = [], start
    while len(ds) < days:
        if d.weekday() < 5:
            ds.append(d)
        d += timedelta(days=1)
    exp_date = date(2026, 11, 23)
    spot0, out, spots = float(base), [], []
    n = 375
    for day in ds:
        ret = rng.normal(0, vol, n)
        ret = ret - 0.08 * np.cumsum(ret) / np.arange(1, n + 1)  # mild mean reversion
        spot = spot0 + np.cumsum(ret)
        spot0 = spot[-1]
        times = pd.date_range(f"{day} 09:15", periods=n, freq="1min")
        spots.append(pd.DataFrame({"datetime": times, "open": np.r_[spot[0], spot[:-1]].round(2), "close": spot.round(2)}))
        dte = (exp_date - day).days + (n - np.arange(n)) / n
        T = np.maximum(dte, 0.05) / 365
        sig = 0.14
        for k in strikes:
            d1 = (np.log(spot / k) + 0.5 * sig * sig * T) / (sig * np.sqrt(T))
            d2 = d1 - sig * np.sqrt(T)
            ce = spot * N(d1) - k * N(d2)
            pe = k * N(-d2) - spot * N(-d1)
            for typ, px in (("CE", ce), ("PE", pe)):
                px = np.maximum(np.round(px * 20) / 20, 0.05)
                op = np.r_[px[0], px[:-1]]
                hi = np.maximum(op, px) * (1 + rng.uniform(0, 0.004, n))
                lo = np.minimum(op, px) * (1 - rng.uniform(0, 0.004, n))
                vol = rng.integers(100, 5000, n) * 65
                out.append(pd.DataFrame({
                    "datetime": times, "expiry": expiry, "type": typ, "strike": k,
                    "open": op.round(2), "high": hi.round(2), "low": lo.round(2),
                    "close": px.round(2), "volume": vol}))
    res = pd.concat(out, ignore_index=True)
    return (res, pd.concat(spots, ignore_index=True)) if return_spot else res


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #


def _hm(s: str) -> int:
    h, m = str(s).split(":")[:2]
    return int(h) * 60 + int(m)


def _add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Session-reset VWAP of hlc3 per (expiry, day, type, strike) - same as ta.vwap(hlc3)."""
    df = df.sort_values("dt").copy()
    df["date"] = df["dt"].dt.date
    key = ["expiry", "date", "type", "strike"]
    tp = (df["high"] + df["low"] + df["close"]) / 3
    df["_pv"] = tp * df["volume"]
    df["_tp"] = tp
    g = df.groupby(key, sort=False)
    cumpv, cumv = g["_pv"].cumsum(), g["volume"].cumsum()
    cnt = g.cumcount() + 1
    mean_tp = g["_tp"].cumsum() / cnt          # fallback if no volume
    df["vwap"] = np.where(cumv > 0, cumpv / cumv.where(cumv > 0, np.nan), mean_tp)
    return df.drop(columns=["_pv", "_tp"])


def run_backtest(data: pd.DataFrame, p: Params, spot: pd.DataFrame | None = None):
    df = _add_vwap(data)
    key = ["expiry", "date", "type", "strike"]
    lastc = df.groupby(key)["close"].last().to_dict()
    exp_dates = {e: sorted(set(g["date"])) for e, g in df.groupby("expiry")}

    spot_c = spot_o = None
    if spot is not None and len(spot):
        spot_c = spot.set_index("dt")["close"]
        spot_o = spot.set_index("dt")["open"]
    trades, sigs, notes = [], [], []
    for (exp, d), day in df.groupby(["expiry", "date"], sort=True):
        ds = exp_dates[exp]
        i = ds.index(d)
        prev_d = ds[i - 1] if i > 0 else None
        t, s, n = _run_day(exp, d, day, prev_d, lastc, p, spot_c, spot_o)
        trades += t
        sigs += s
        if n:
            notes.append(f"{d} {exp}: {n}")
    tr = pd.DataFrame(trades)
    sg = pd.DataFrame(sigs)
    return tr, sg, notes


def _exp_dt(exp):
    tok = str(exp).split()[-1]
    for f in ("%Y-%m-%d", "%d%b%y"):
        try:
            return pd.to_datetime(tok, format=f)
        except Exception:
            pass
    return None


def _day_slice(s, d):
    lo = pd.Timestamp(d)
    return s[(s.index >= lo) & (s.index < lo + pd.Timedelta(days=1))]


def _run_day(exp, d, day, prev_d, lastc, p: Params, spot_c=None, spot_o=None):
    ser = {(t, float(k)): s.set_index("dt") for (t, k), s in day.groupby(["type", "strike"])}
    both = sorted({k for (t, k) in ser if t == "CE"} & {k for (t, k) in ser if t == "PE"})
    if not both:
        return [], [], "no strike with both CE and PE"
    ks = np.array(both, dtype=float)
    nk = len(ks)
    idx = ser[("CE", both[0])].index
    for typ in ("CE", "PE"):
        for k in both:
            idx = idx.union(ser[(typ, k)].index)
    T = len(idx)
    if T < 10:
        return [], [], "too few bars"
    mins = (idx.hour * 60 + idx.minute).to_numpy()
    cols = np.arange(T)
    step = p.strike_step

    # ---- strike x time matrices (missing bars forward-filled)
    def raw_mat(typ, col):
        return np.vstack([ser[(typ, k)][col].reindex(idx).to_numpy(float) for k in both])

    def ffill2(a):
        return pd.DataFrame(a.T).ffill().to_numpy().T

    Cc, Oo, Hh, Ll, Vw = {}, {}, {}, {}, {}
    for typ in ("CE", "PE"):
        c = ffill2(raw_mat(typ, "close"))
        Cc[typ] = c
        Vw[typ] = ffill2(raw_mat(typ, "vwap"))
        for dct, col in ((Oo, "open"), (Hh, "high"), (Ll, "low")):
            a = raw_mat(typ, col)
            dct[typ] = np.where(np.isnan(a), c, a)

    # ---- spot estimate: your spot file if given, else put-call parity  S = (K + CE - PE) * exp(-r T)
    ed = _exp_dt(exp)
    if ed is not None:
        Tyr = np.maximum((ed + pd.Timedelta(hours=15, minutes=30) - idx).total_seconds().to_numpy(), 0) / (365 * 86400)
    else:
        Tyr = np.zeros(T)
    disc = np.exp(-(p.carry_rate / 100.0) * Tyr)

    sp_ext, so = None, np.nan
    if spot_c is not None:
        sc = _day_slice(spot_c, d)
        if len(sc):
            sp_ext = sc.reindex(sc.index.union(idx)).ffill().bfill().reindex(idx).to_numpy(float)
            first = idx[0]
            if spot_o is not None:
                so_s = _day_slice(spot_o, d)
                so_s = so_s[so_s.index >= first]
                so = float(so_s.iloc[0]) if len(so_s) else np.nan
            if not np.isfinite(so):
                so = float(sp_ext[0])
    if not np.isfinite(so):
        co, po = Oo["CE"][:, 0], Oo["PE"][:, 0]
        ok = np.isfinite(co) & np.isfinite(po)
        if ok.any():
            j = int(np.nanargmin(np.where(ok, np.abs(co - po), np.nan)))
            so = (ks[j] + co[j] - po[j]) * disc[0]

    # ---- open strike, then optional roll with spot
    mode = p.strike_mode
    if mode == "Fixed strike" and p.fixed_strike:
        cur = int(np.argmin(np.abs(ks - p.fixed_strike)))
    elif np.isfinite(so):
        cur = int(np.argmin(np.abs(ks - round(so / step) * step)))
    else:
        cur = nk // 2
    open_i = cur
    roll = mode.startswith("Open strike + roll")
    kmap = {float(k): i for i, k in enumerate(ks)}
    atm_i = np.zeros(T, dtype=int)
    sp_arr = np.full(T, np.nan)
    n_rolls, roll_log = 0, []

    def lv(typ, strike, t):
        i = kmap.get(float(strike))
        return np.nan if i is None else Vw[typ][i, t]

    for t in range(T):
        atm_i[t] = cur                                  # strike in force during bar t (decided at t-1 close)
        if sp_ext is not None:
            sp_arr[t] = sp_ext[t]
        else:
            sp_arr[t] = (ks[cur] + Cc["CE"][cur, t] - Cc["PE"][cur, t]) * disc[t]
        if not roll:
            continue
        K = ks[cur]
        top_k, bot_k = K + 6 * step, K - 6 * step       # outermost VWAP lines (+300 / -300 on the chart)
        if p.roll_source == "CE":
            v = Cc["CE"][cur, t]
            up, dn = v > lv("PE", top_k, t), v < lv("PE", bot_k, t)
        else:                                            # PE premium up = market down
            v = Cc["PE"][cur, t]
            dn, up = v > lv("CE", top_k, t), v < lv("CE", bot_k, t)
        new_k = K + p.roll_jump if up else (K - p.roll_jump if dn else None)
        if new_k is not None and float(new_k) in kmap:
            cur = kmap[float(new_k)]
            n_rolls += 1
            roll_log.append(f"{idx[t].strftime('%H:%M')}{'^' if up else 'v'}{int(new_k)}")
    a = atm_i
    atm_val = ks[a]
    prevc = np.maximum(cols - 1, 0)

    ce_c, ce_h, ce_l, ce_v = Cc["CE"][a, cols], Hh["CE"][a, cols], Ll["CE"][a, cols], Vw["CE"][a, cols]
    pe_c, pe_h, pe_l, pe_v = Cc["PE"][a, cols], Hh["PE"][a, cols], Ll["PE"][a, cols], Vw["PE"][a, cols]
    dce = ce_c - Cc["CE"][a, prevc]          # change vs previous bar of the SAME strike
    dpe = pe_c - Cc["PE"][a, prevc]

    offs = np.arange(-6, 7) * step
    tgt = atm_val[None, :] + offs[:, None]
    j = np.clip(np.searchsorted(ks, tgt), 0, nk - 1)
    valid = ks[j] == tgt
    PV = np.where(valid, Vw["PE"][j, cols[None, :]], np.nan)     # PE VWAP lines
    CV = np.where(valid, Vw["CE"][j, cols[None, :]], np.nan)     # CE VWAP lines

    # ---- raw signals 3 / 4
    tol = p.touch_tol
    ce_touch = (ce_l[None, :] <= PV + tol) & (ce_h[None, :] >= PV - tol)
    pe_touch = (pe_l[None, :] <= CV + tol) & (pe_h[None, :] >= CV - tol)
    pair = (np.abs(offs[:, None] - offs[None, :]) <= p.pair_gap)
    pe_for_i = (pair.astype(int) @ pe_touch.astype(int)) > 0
    any_pair = (ce_touch & pe_for_i).any(axis=0)
    inv3 = any_pair & (dce > 0) & (dpe < 0)
    inv4 = any_pair & (dpe > 0) & (dce < 0)
    l3 = inv3 & ~np.r_[False, inv3[:-1]]
    l4 = inv4 & ~np.r_[False, inv4[:-1]]

    sig_type = np.zeros(T, dtype=int)
    last = 0
    for t in range(T):
        n3 = p.show3 and l3[t] and (not p.only_change or last != 3)
        n4 = p.show4 and l4[t] and (not p.only_change or last != 4)
        if p.show3 and l3[t]:
            last = 3
        if p.show4 and l4[t]:
            last = 4
        sig_type[t] = 3 if n3 else (4 if n4 else 0)

    def best_pair(t):
        best = None
        for i in range(13):
            if not ce_touch[i, t]:
                continue
            for jj in range(13):
                if abs(offs[i] - offs[jj]) <= p.pair_gap and pe_touch[jj, t]:
                    ds_ = abs(ce_c[t] - PV[i, t]) + abs(pe_c[t] - CV[jj, t])
                    if best is None or ds_ < best[0]:
                        best = (ds_, PV[i, t], CV[jj, t])
        return best

    # ---- BEP helpers (same strike as the one in force)
    bep = (ce_c + pe_c) / 2
    lb = p.bep_lookback
    lbc = np.maximum(cols - lb, 0)
    bep_l = np.where(cols >= lb, (Cc["CE"][a, lbc] + Cc["PE"][a, lbc]) / 2, np.nan)
    pc_map = {}
    for kv in np.unique(atm_val):
        x, y = lastc.get((exp, prev_d, "CE", kv)), lastc.get((exp, prev_d, "PE", kv))
        pc_map[kv] = (x + y) / 2 if (x is not None and y is not None) else np.nan
    pc_arr = np.array([pc_map[v] for v in atm_val])

    def opt(typ, kv, fallback):
        i = kmap.get(float(kv))
        if i is None:
            i = kmap[float(fallback)]
        return Oo[typ][i], Hh[typ][i], Ll[typ][i], Cc[typ][i], Vw[typ][i], float(ks[i])

    st_, en_, sq_ = _hm(p.entry_start), _hm(p.entry_end), _hm(p.squareoff)
    trades, sigs = [], []
    pos_end, n_tr, consec = -1, 0, 0
    sig_mins = []

    for t in np.nonzero(sig_type)[0]:
        sg = int(sig_type[t])
        chop = any(mins[t] - m <= p.chop_minutes for m in sig_mins)
        sig_mins.append(mins[t])
        buy_ce = sg == 3
        bought_c = ce_c[t] if buy_ce else pe_c[t]
        bp = best_pair(t)
        gap = None
        if bp:
            gap = (ce_c[t] - bp[1]) if buy_ce else (pe_c[t] - bp[2])

        reason = None
        if t < pos_end:
            reason = "in position"
        elif not (st_ <= mins[t] <= en_):
            reason = "outside time window"
        elif n_tr >= p.max_trades_day:
            reason = "max trades/day"
        elif consec >= p.max_consec_sl:
            reason = "consecutive SL stop"
        elif p.f_chop and chop:
            reason = "chop (2+ flips)"
        elif p.f_vwap_side and not ((ce_c[t] > ce_v[t] and pe_c[t] < pe_v[t]) if buy_ce
                                    else (pe_c[t] > pe_v[t] and ce_c[t] < ce_v[t])):
            reason = "VWAP side filter"
        elif p.f_bep:
            rising = t >= lb and bep[t] > bep_l[t]
            falling = t >= lb and bep[t] < bep_l[t]
            ok = (rising or bep[t] > pc_arr[t]) if buy_ce else (falling or bep[t] < pc_arr[t])
            if not ok:
                reason = "BEP filter"
        if reason is None and p.f_gap and gap is not None and bought_c > 0:
            if abs(gap) / bought_c * 100 > p.max_gap_pct:
                reason = "gap too large"

        entry_i = None
        if reason is None:
            av = atm_val[t]
            tk = av - p.trade_itm * step if buy_ce else av + p.trade_itm * step
            o, h, l, c, v, used_k = opt("CE" if buy_ce else "PE", tk, av)
            sig_hi, sig_lo = h[t], l[t]
            for k in range(t + 1, min(t + p.entry_wait_bars, T - 1) + 1):
                if mins[k] > en_:
                    break
                if h[k] > sig_hi:
                    entry_i = k
                    entry_raw = max(o[k], sig_hi)
                    break
            if entry_i is None:
                reason = "no breakout of signal high"

        if reason is not None:
            sigs.append(dict(date=d, expiry=exp, time=idx[t], signal=sg, atm_strike=atm_val[t],
                             taken=False, reason=reason))
            continue

        entry = entry_raw + p.slippage
        sl0 = max(sig_lo, entry * (1 - p.sl_cap_pct / 100))
        sl0 = min(sl0, entry * (1 - p.min_sl_pct / 100))
        risk = entry - sl0
        legs, why, exit_i = _manage(entry_i, entry, sl0, risk, o, h, l, c, v, mins, sig_type, sg, sq_, p)

        exit_px = [(f, max(px - p.slippage, 0.05)) for f, px in legs]
        pts = sum(f * (px - entry) for f, px in exit_px)
        orders = 2 + (1 if len(legs) > 1 else 0)
        pnl = pts * p.lot_size * p.lots - orders * p.brokerage
        avg_exit = sum(f * px for f, px in exit_px)
        n_tr += 1
        consec = consec + 1 if (why in ("SL", "VWAP SL") and pnl < 0) else 0
        pos_end = exit_i
        sigs.append(dict(date=d, expiry=exp, time=idx[t], signal=sg, atm_strike=atm_val[t],
                         taken=True, reason="TRADE"))
        trades.append(dict(
            date=d, expiry=exp, atm_strike=float(atm_val[t]), spot_est=round(float(sp_arr[t]), 1),
            signal=sg, side="CE" if buy_ce else "PE", traded_strike=used_k, signal_time=idx[t],
            entry_time=idx[entry_i], entry=round(entry, 2), stop=round(sl0, 2),
            target=round(entry + p.rr * risk, 2), exit_time=idx[exit_i], exit=round(avg_exit, 2),
            exit_reason=why, partial_booked=len(legs) > 1, pts=round(pts, 2), pnl=round(pnl, 2),
            r_multiple=round(pts / risk, 2), bars_held=int(exit_i - entry_i),
            vwap_gap=None if gap is None else round(float(gap), 2)))
    note = (f"open strike {int(ks[open_i])} (spot at open ~{so:.0f}, "
            f"{'file' if sp_ext is not None else 'parity'}), strike changes {n_rolls}"
            f"{' [' + ', '.join(roll_log) + ']' if roll_log else ''}, last strike {int(atm_val[-1])}")
    return trades, sigs, note


def _manage(ei, entry, sl0, risk, o, h, l, c, v, mins, sig_type, sg, sq, p: Params):
    T = len(c)
    stop, tgt = sl0, entry + p.rr * risk
    booked, frac_open, legs, runmax = False, 1.0, [], entry
    part = min(max(p.partial_pct / 100, 0.0), 1.0)
    for m in range(ei, T):
        if mins[m] >= sq and m > ei:
            legs.append((frac_open, o[m]))
            return legs, "EOD", m
        if l[m] <= stop:
            fill = o[m] if o[m] < stop else stop
            legs.append((frac_open, fill))
            return legs, ("SL" if not booked else "BE/Trail SL"), m
        if not booked and h[m] >= tgt:
            fill = max(o[m], tgt)
            legs.append((part, fill))
            frac_open = 1 - part
            booked = True
            stop = max(stop, entry)
            if frac_open <= 1e-9:
                return legs, "Target", m
        runmax = max(runmax, h[m])
        if booked:
            stop = max(stop, runmax * (1 - p.trail_pct / 100))
        if p.exit_on_opposite and sig_type[m] not in (0, sg):
            legs.append((frac_open, c[m]))
            return legs, "Opposite signal", m
        if p.use_vwap_sl and c[m] < v[m]:
            legs.append((frac_open, c[m]))
            return legs, "VWAP SL", m
    legs.append((frac_open, c[T - 1]))
    return legs, "EOD", T - 1


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #


def summarize(tr: pd.DataFrame, capital: float) -> dict:
    if tr.empty:
        return {}
    pnl = tr["pnl"]
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    eq = capital + pnl.cumsum()
    dd = eq - eq.cummax()
    gl = abs(losses.sum())
    daily = tr.groupby("date")["pnl"].sum()
    r = {
        "Trades": len(tr),
        "Win rate %": round(len(wins) / len(tr) * 100, 1),
        "Net P&L (Rs)": round(pnl.sum(), 0),
        "Return on capital %": round(pnl.sum() / capital * 100, 2),
        "Profit factor": round(wins.sum() / gl, 2) if gl > 0 else float("inf"),
        "Avg R": round(tr["r_multiple"].mean(), 2),
        "Avg win (Rs)": round(wins.mean(), 0) if len(wins) else 0,
        "Avg loss (Rs)": round(losses.mean(), 0) if len(losses) else 0,
        "Best trade (Rs)": round(pnl.max(), 0),
        "Worst trade (Rs)": round(pnl.min(), 0),
        "Max drawdown (Rs)": round(dd.min(), 0),
        "Max drawdown %": round(dd.min() / capital * 100, 2),
        "Winning days %": round((daily > 0).mean() * 100, 1),
        "Trading days": int(daily.size),
    }
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}
