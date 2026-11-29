import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E

st.set_page_config(page_title="BEP VWAP Backtest", page_icon="📈", layout="wide")
st.title("📈 Nifty CE/PE VWAP Signal Backtest")
st.caption("Upload 1-min historical option data (CSV / Excel) → backtest Signal 3 / Signal 4 buying strategy.")


# ----------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Reading files...")
def load(files, dayfirst):
    frames = []
    for n, b in files:
        for fn, raw in E.iter_raw(n, b):
            try:
                frames.append(E.normalize(raw, dayfirst, fn))
            except Exception as e:
                raise ValueError(f"{fn}: {e}")
    if not frames:
        raise ValueError("No CSV/Excel files found in upload.")
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["dt", "expiry", "type", "strike"], keep="last").sort_values("dt").reset_index(drop=True)


@st.cache_data
def demo(days):
    return E.normalize(E.make_demo(days))


with st.sidebar:
    st.header("1. Data")
    ups = st.file_uploader("Upload ZIP / CSV / Excel (multiple allowed)", type=["zip", "csv", "xlsx", "xls"],
                           accept_multiple_files=True)
    spot_up = st.file_uploader("Nifty spot 1-min file (optional, most accurate)", type=["csv", "xlsx", "xls"],
                               help="Columns: date,time (or datetime), open, close. Without it, spot is estimated "
                                    "from the options by put-call parity.")
    dayfirst = st.checkbox("Dates are DD-MM-YYYY (non-ISO files only)", value=False)
    near = st.checkbox("Nearest expiry only per day (recommended)", value=True,
                       help="Downloader files overlap several expiries; this keeps the current weekly expiry for each day.")
    use_demo = st.checkbox("Use synthetic demo data (only when nothing is uploaded)", value=False)

    st.header("2. Strategy")
    with st.expander("Strike & signal", expanded=True):
        mode = st.radio("Strike selection",
                        ["Open strike + roll on line break", "Open strike (no roll)", "Fixed strike"],
                        help="Open strike = Nifty open rounded to the nearest strike. Roll = when the option premium "
                             "breaks the outermost VWAP line (+300 up / -300 down) the strike shifts by the roll jump.")
        fixed = st.number_input("Fixed strike", 0, 100000, 25650, 50, disabled=mode != "Fixed strike")
        step = st.number_input("Strike step", 1, 500, 50, 1)
        roll_on = mode.startswith("Open strike + roll")
        jump = st.number_input("Roll jump (strike points)", 50, 1000, 100, 50, disabled=not roll_on,
                               help="Premium breaks last UP line -> strike +jump. Breaks last DOWN line -> strike -jump.")
        rsrc = st.selectbox("Roll premium", ["CE", "PE"], disabled=not roll_on,
                            help="CE: CE LTP vs PE VWAP lines (as on your chart). PE: PE LTP vs CE VWAP lines "
                                 "(PE rising = market down, so the strike moves down).")
        carry = st.number_input("Carry rate % p.a. (spot from put-call parity)", 0.0, 20.0, 6.5, 0.5,
                                help="Only used when no spot file is uploaded.")
        tol = st.number_input("Touch tolerance (price)", 0.0, 50.0, 0.5, 0.05)
        gap = st.number_input("Pair gap (strike pts)", 0, 1000, 50, 50)
        only_change = st.checkbox("Only fresh flips (3↔4)", True)
        reset_daily = st.checkbox("Reset flip memory daily", True)
        s3 = st.checkbox("Signal 3 → buy CE", True)
        s4 = st.checkbox("Signal 4 → buy PE", True)
    with st.expander("Entry filters"):
        f_side = st.checkbox("Bought LTP > VWAP, opposite < VWAP", True)
        f_bep = st.checkbox("BEP rising / vs previous-day BEP", True)
        bep_lb = st.number_input("BEP lookback (bars)", 1, 60, 5)
        f_gap = st.checkbox("Skip if LTP-VWAP gap too large", True)
        max_gap = st.number_input("Max gap % of LTP", 0.5, 100.0, 10.0, 0.5)
        f_chop = st.checkbox("Skip chop (2+ flips in window)", True)
        chop_min = st.number_input("Chop window (min)", 1, 240, 30)
        t_start = st.text_input("Entry start", "09:45")
        t_end = st.text_input("Entry end", "14:30")
        itm = st.number_input("Strikes ITM to buy (0 = ATM)", 0, 6, 0)
        wait = st.number_input("Bars allowed to break signal-bar high", 1, 20, 3)
    with st.expander("Exits"):
        sl_cap = st.number_input("Hard SL cap % of premium", 1.0, 90.0, 20.0, 1.0)
        min_sl = st.number_input("Min SL distance %", 0.5, 50.0, 3.0, 0.5)
        vwap_sl = st.checkbox("Exit on close below option VWAP", True)
        rr = st.number_input("Target (R multiple)", 0.5, 10.0, 1.5, 0.25)
        part = st.number_input("Book % at target", 0.0, 100.0, 50.0, 10.0)
        trail = st.number_input("Trail % below high after target", 1.0, 90.0, 15.0, 1.0)
        opp = st.checkbox("Exit on opposite signal", True)
        sq = st.text_input("Square-off time", "15:15")
    with st.expander("Risk & costs"):
        max_tr = st.number_input("Max trades / day", 1, 50, 3)
        max_sl = st.number_input("Stop day after N consecutive SL", 1, 20, 2)
        lot = st.number_input("Lot size", 1, 5000, 65)
        lots = st.number_input("Lots per trade", 1, 500, 1)
        slip = st.number_input("Slippage (points / fill)", 0.0, 20.0, 0.5, 0.05)
        brk = st.number_input("Brokerage (Rs / order)", 0.0, 500.0, 20.0, 1.0)
        cap = st.number_input("Capital (Rs)", 1000.0, 1e9, 200000.0, 10000.0)
    run = st.button("▶ Run backtest", type="primary", width="stretch")

# ----------------------------------------------------------------------------- load
data = None
try:
    if ups:
        data = load(tuple((u.name, u.getvalue()) for u in ups), dayfirst)
        if near:
            data = E.nearest_expiry_only(data)
        use_demo = False
    elif use_demo:
        data = demo(5)
except Exception as e:
    st.error(f"Could not read data: {e}")

spot_df = None
if spot_up is not None:
    try:
        spot_df = E.load_spot(E.read_file(spot_up.name, spot_up.getvalue()), dayfirst)
    except Exception as e:
        st.error(f"Could not read spot file: {e}")

with st.expander("Expected file format / sample"):
    st.markdown(
        "One row per option per minute. Column names are case-insensitive.\n\n"
        "| datetime | expiry | type | strike | open | high | low | close | volume |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        "| 2026-11-16 09:15:00 | 23NOV26 | CE | 25650 | 210.5 | 214 | 208 | 212 | 18000 |\n\n"
        "- `type` = CE/PE (or C/P). `expiry` optional.\n"
        "- **Option Data Hub / Upstox downloader files work as-is**: columns `date,time,timestamp,open,high,low,close,volume,oi` "
        "and the filename `NIFTY_2026-11-24_25650_CE.csv` supplies index, expiry, strike and type. Upload the ZIP it gives you.\n"
        "- Or give a `symbol` column like `NIFTY23NOV26C25650` instead of type/strike/expiry.\n"
        "- Or separate `date` + `time` columns. Excel: all sheets are read. ZIP: every CSV/Excel inside is read and merged.\n"
        "- Needed: ATM strike ± 6 strikes (±300 pts) for both CE and PE, 1-min bars. "
        "Missing strikes are skipped automatically.")
    st.download_button("Download sample CSV (2 days, synthetic)",
                       E.make_demo(2).to_csv(index=False), "sample_options_1min.csv", "text/csv")

if data is None or data.empty:
    st.info("Upload a file (or tick demo data) in the sidebar, then press **Run backtest**.")
    st.stop()

d0, d1 = data["dt"].dt.date.min(), data["dt"].dt.date.max()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(data):,}")
c2.metric("Days", data["dt"].dt.date.nunique())
c3.metric("Expiries", data["expiry"].nunique())
c4.metric("Strikes", data["strike"].nunique())
rng = st.date_input("Backtest date range", (d0, d1), min_value=d0, max_value=d1)
if use_demo:
    st.warning("Demo data is synthetic random data - results mean nothing. Upload real data.")

# ----------------------------------------------------------------------------- run
if run:
    sel = data
    if isinstance(rng, tuple) and len(rng) == 2:
        dd = data["dt"].dt.date
        sel = data[(dd >= rng[0]) & (dd <= rng[1])]
    p = E.Params(
        strike_mode=mode, fixed_strike=int(fixed), strike_step=int(step), roll_jump=int(jump), roll_source=rsrc, carry_rate=carry, touch_tol=tol, pair_gap=int(gap),
        only_change=only_change, reset_daily=reset_daily, show3=s3, show4=s4,
        f_vwap_side=f_side, f_bep=f_bep, bep_lookback=int(bep_lb), f_gap=f_gap, max_gap_pct=max_gap,
        f_chop=f_chop, chop_minutes=int(chop_min), entry_start=t_start, entry_end=t_end, trade_itm=int(itm),
        entry_wait_bars=int(wait), sl_cap_pct=sl_cap, min_sl_pct=min_sl, use_vwap_sl=vwap_sl, rr=rr,
        partial_pct=part, trail_pct=trail, exit_on_opposite=opp, squareoff=sq, max_trades_day=int(max_tr),
        max_consec_sl=int(max_sl), lot_size=int(lot), lots=int(lots), slippage=slip, brokerage=brk, capital=cap)
    with st.spinner("Backtesting..."):
        tr, sg, notes = E.run_backtest(sel, p, spot_df)
    st.session_state["res"] = (tr, sg, notes, p)

if "res" not in st.session_state:
    st.stop()

tr, sg, notes, p = st.session_state["res"]
st.divider()
st.header("Backtest result")

if tr.empty:
    st.warning("No trades. Loosen the filters, widen touch tolerance, or check the data covers ATM ± 6 strikes.")
    if not sg.empty:
        st.subheader("Why signals were skipped")
        st.bar_chart(sg["reason"].value_counts())
    for n in notes:
        st.caption(n)
    st.stop()

S = E.summarize(tr, p.capital)
k = st.columns(6)
k[0].metric("Net P&L", f"₹{S['Net P&L (Rs)']:,.0f}", f"{S['Return on capital %']}%")
k[1].metric("Trades", S["Trades"])
k[2].metric("Win rate", f"{S['Win rate %']}%")
k[3].metric("Profit factor", S["Profit factor"])
k[4].metric("Avg R", S["Avg R"])
k[5].metric("Max drawdown", f"₹{S['Max drawdown (Rs)']:,.0f}", f"{S['Max drawdown %']}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Equity", "Breakdown", "Trades", "Signals", "All stats"])

with tab1:
    t = tr.sort_values("exit_time").reset_index(drop=True)
    t["equity"] = p.capital + t["pnl"].cumsum()
    t["dd"] = t["equity"] - t["equity"].cummax()
    f = go.Figure(go.Scatter(x=t["exit_time"], y=t["equity"], mode="lines+markers", name="Equity"))
    f.update_layout(title="Equity curve", height=360, margin=dict(t=40, b=10))
    st.plotly_chart(f, width="stretch")
    f2 = go.Figure(go.Scatter(x=t["exit_time"], y=t["dd"], fill="tozeroy", line_color="crimson"))
    f2.update_layout(title="Drawdown (Rs)", height=240, margin=dict(t=40, b=10))
    st.plotly_chart(f2, width="stretch")
    daily = tr.groupby("date")["pnl"].sum().reset_index()
    f3 = go.Figure(go.Bar(x=daily["date"].astype(str), y=daily["pnl"],
                          marker_color=np.where(daily["pnl"] >= 0, "seagreen", "crimson")))
    f3.update_layout(title="Daily P&L (Rs)", height=300, margin=dict(t=40, b=10))
    st.plotly_chart(f3, width="stretch")

with tab2:
    def grp(col):
        g = tr.groupby(col).agg(trades=("pnl", "size"), net_pnl=("pnl", "sum"), avg_pnl=("pnl", "mean"),
                                win_rate=("pnl", lambda x: (x > 0).mean() * 100), avg_R=("r_multiple", "mean"))
        return g.round(2)
    a, b = st.columns(2)
    a.subheader("By side"); a.dataframe(grp("side"), width="stretch")
    b.subheader("By exit reason"); b.dataframe(grp("exit_reason"), width="stretch")
    tr2 = tr.assign(entry_hour=pd.to_datetime(tr["entry_time"]).dt.hour)
    a.subheader("By entry hour"); a.dataframe(
        tr2.groupby("entry_hour").agg(trades=("pnl", "size"), net_pnl=("pnl", "sum"),
                                      win_rate=("pnl", lambda x: (x > 0).mean() * 100)).round(2),
        width="stretch")
    b.subheader("By day"); b.dataframe(grp("date"), width="stretch")
    st.subheader("R-multiple distribution")
    st.plotly_chart(go.Figure(go.Histogram(x=tr["r_multiple"], nbinsx=30)).update_layout(height=300),
                    width="stretch")

with tab3:
    st.dataframe(tr, width="stretch", height=480)
    st.download_button("Download trade log CSV", tr.to_csv(index=False), "trade_log.csv", "text/csv")

with tab4:
    if sg.empty:
        st.write("No signals.")
    else:
        st.write("Every Signal 3 / 4 and why it was taken or skipped:")
        st.bar_chart(sg["reason"].value_counts())
        st.dataframe(sg, width="stretch", height=360)
        st.download_button("Download signals CSV", sg.to_csv(index=False), "signals.csv", "text/csv")

with tab5:
    st.dataframe(pd.DataFrame(S.items(), columns=["Metric", "Value"]), width="stretch", hide_index=True)
    st.subheader("Strike log (open strike and changes per day)")
    for n in notes:
        st.caption(n)

st.caption("Assumptions: 1-min bars, entry on break of signal-bar high, SL hit assumed before target within the "
           "same bar, slippage and flat brokerage applied. Not financial advice; past results ≠ future results.")
