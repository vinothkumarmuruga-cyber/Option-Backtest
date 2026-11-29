# BEP VWAP Signal Backtest (Streamlit)

Backtests the Pine Script "Nifty_CE_ITM_BEP_Overlay VWAP" Signal 3 / Signal 4 option-buying strategy
on your own 1-minute historical option data.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (GitHub + Streamlit Cloud)
1. Create a GitHub repo, push `app.py`, `engine.py`, `requirements.txt`.
2. share.streamlit.io -> New app -> pick repo -> main file `app.py` -> Deploy.

## Data format (ZIP of files, CSV or Excel, 1-min bars, one row per option per minute)
`datetime, expiry, type, strike, open, high, low, close, volume`
- type = CE/PE (or C/P); expiry optional
- or a `symbol` column like `NIFTY23NOV26C25650`
- or separate `date` + `time` columns
- Need ATM strike +/- 6 strikes (300 pts) for both CE and PE each day. Volume is needed for true VWAP
  (without volume the VWAP falls back to a running average of hlc3).

## Rules implemented
- Signal 3: CE up + PE down, CE touches a PE-VWAP line and PE touches a CE-VWAP line -> buy CE
- Signal 4: PE up + CE down, same touch rule -> buy PE
- Entry: filters (VWAP side, BEP, gap, chop, time window), then break of signal-bar high within N bars
- Exit: signal-bar-low / hard-cap SL, close below option VWAP, 1:R target (book %, then trail), opposite signal, square-off
- Not modelled: event-day skip, "VWAP lines bunched" skip. Same-bar SL vs target assumes SL first.
