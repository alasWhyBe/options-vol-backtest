# Volatility Forecasting & Delta-Hedged Option Trading

## Problem

Options markets embed expectations of future risk through implied volatility (IV). If a simple
realized-volatility forecast can beat or usefully disagree with IV, that gap could be tradeable.

This project asks two questions on SPY options (2010–2023):

1. Can a simple HAR-style (Heterogeneous Autoregressive) realized-volatility model forecast
   forward volatility as well as, or better than, the market's own IV estimate?
2. Even if it can't beat IV on pure forecast accuracy, can the *disagreement* between the model
   and IV be used to time delta-hedged option trades profitably?

A secondary check (`gold.py`) asks whether the same volatility risk premium framework generalizes
to a different asset (Gold: GVZ implied vol vs. GLD realized vol).

## Approach

**Data**: Historical SPY options, 2010–2023 (quote date, underlying price, strike, DTE, bid/ask,
IV, delta for calls and puts). Filtered to 20–40 DTE, valid bid/ask quotes. Daily ATM contract
selected as the strike closest to spot with DTE closest to 30.

**Feature engineering**:
- Target: forward 5-day realized volatility.
- Predictors: absolute daily log return, 5-day realized vol, 22-day realized vol (HAR-style).
- IV rescaled to a 5-day horizon so it's comparable to the RV target.

**Model**: HAR-OLS linear regression, trained on 2010–2019, tested out-of-sample on 2020–2023
(2020-onward test window keeps the split simple and captures the vol regime shift around COVID).

**Signal & backtest**: `signal = (predicted RV − IV) / IV`. Long an ATM straddle when the signal
is strongly positive (model says vol is cheap), short when strongly negative, flat otherwise. Each
trade is held 5 days and delta-hedged daily, trading through the bid/ask spread. Compared against
two naive baselines: always-long and always-short straddle.

**Cross-asset check**: `gold.py` repeats the implied-vs-realized volatility premium comparison on
GVZ (Gold VIX, via FRED) and GLD (via a market-data API), as a test of whether the same premium
shows up outside SPY.

## Results

**Forecast accuracy** (test period 2020–2023):

| Model | RMSE | Correlation |
|---|---|---|
| IV baseline | 0.01418 | 0.719 |
| RV 5-day baseline | 0.01501 | 0.700 |
| HAR-OLS | 0.01495 | 0.735 |

IV alone is the more accurate pure forecast — the HAR model doesn't beat it on RMSE.

**Trading performance** (delta-hedged, 2020–2023, 486 trades):

| Strategy | Sharpe | Win % |
|---|---|---|
| HAR-timed straddle | ~0.50 | 65.6% |
| Always-short straddle | ~-0.60 | — |
| Always-long straddle | ~-0.80 | — |

**Core finding**: forecast accuracy and trading profitability are not the same thing. IV is the
better pure predictor of realized vol, but the HAR-vs-IV spread still improves trade timing —
mainly by flagging when vol looks rich or cheap relative to the model, rather than by being a
better forecast itself. The signal works as a *filter*, not a better forecast.

**Limitations**: single asset, single linear model, static (non-rolling) train/test split, no
vol-surface features (skew, term structure), and results are sensitive to bid/ask transaction
costs. Long-vol signals were rare and weak in this sample.

Full writeup: [`vol_project_2.pdf`](vol_project_2.pdf) (methodology + final results above).

## Repository contents

```
backtest.py                          # HAR-OLS forecast + delta-hedged straddle backtest engine
gold.py                              # Gold (GVZ/GLD) implied-vs-realized vol premium check
s&p500.py                            # Loads raw SPY options data, extracts IV column
*.sample.csv                         # 100-row samples of each dataset (full files gitignored)
vol_project_2.pdf                    # Project writeup (methodology + results)
requirements.txt
```

The full-size data files (`atm_daily_series.csv`, `test_predictions.csv`,
`all_model_trades.csv`, `all_model_daily_pnl.csv`, `s&p500_2010to2023_1500rows.csv`) are
generated/downloaded outputs and are gitignored — only 100-row samples are tracked here for
illustration.

## Setup

```bash
pip install -r requirements.txt
```

`gold.py` requires a [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) and a
market-data provider API key (`massive` client), set as environment variables or filled in
locally — do not commit them.

## Running the backtest

`backtest.py` is the pipeline that produced the trading results above: it loads a raw SPY
options CSV, builds the HAR features and forward-RV target, fits the OLS model on the pre-2020
split, generates the RV-vs-IV signal, and runs the delta-hedged backtest, writing
`all_model_trades.csv` and `all_model_daily_pnl.csv`.

It expects a CSV with (at minimum) these columns: `QUOTE_DATE`, `UNDERLYING_LAST`,
`EXPIRE_DATE`, `DTE`, `STRIKE`, `C_BID`, `C_ASK`, `C_IV`, `C_DELTA`, `P_BID`, `P_ASK`, `P_IV`,
`P_DELTA` — one row per option contract per quote date, covering enough history to populate both
the pre-2020 training window and the 2020+ test window (multiple years of daily options chains).

Set `CSV_PATH` at the top of `backtest.py` to point at that file, then run:

```bash
python backtest.py
```

**Note on the bundled sample data**: `s&p500_2010to2023_1500rows.csv` in this repo, despite its
name, is a 1,500-row snapshot from a single quote date (2022-10-03) — useful as a schema
reference, but not enough history to actually run the backtest (it needs a training window ending
before 2020 and a test window after). The full multi-year raw options dataset used to produce the
results above is not included in this repository.

`atm_daily_series.csv` and `test_predictions.csv` are artifacts from an earlier, simpler
forecast-only iteration of this project; the script that generated them is no longer available,
so they're included as reference samples only, not reproducible from the code in this repo.

## Credits

Joint project with Roger Holwerda.
