import pandas as pd
import numpy as np
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================
CSV_PATH = "s&p500_2010to2023_1500rows.csv"   # <-- change this
DTE_MIN = 20
DTE_MAX = 40
TARGET_DTE = 30
HOLD_DAYS = 5
TRAIN_END_DATE = "2020-01-01"

# Signal settings
THRESHOLD_QUANTILE = 0.70
SIGNAL_USE_RELATIVE_SPREAD = True   # True: (pred - iv) / iv ; False: pred - iv

# Hedge transaction cost
UNDERLYING_TC_BPS = 1.0

# Outputs
OUT_TRADES = "all_model_trades.csv"
OUT_DAILY_PNL = "all_model_daily_pnl.csv"


# =========================================================
# HELPERS
# =========================================================
def annual_iv_to_horizon(iv_ann, horizon_days, trading_days=252):
    return iv_ann * np.sqrt(horizon_days / trading_days)

def safe_corr(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    mask = (~np.isnan(a)) & (~np.isnan(b))
    a = a[mask]
    b = b[mask]
    if len(a) < 2:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])

def rmse(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    mask = (~np.isnan(a)) & (~np.isnan(b))
    a = a[mask]
    b = b[mask]
    if len(a) < 1:
        return np.nan
    return float(np.sqrt(np.mean((a - b) ** 2)))

def summarize_forecast(y_true, y_pred, name):
    r = rmse(y_true, y_pred)
    c = safe_corr(y_true, y_pred)
    print(f"{name}:")
    print(f"  RMSE = {r:.6f}")
    print(f"  Corr = {c:.6f}")
    return {"model": name, "rmse": r, "corr": c}

def summarize_trades(trades, name, hold_days=HOLD_DAYS):
    if trades is None or len(trades) == 0:
        print(f"\n{name}: no trades")
        return None
    if "strategy" not in trades.columns:
        print(f"\n{name}: no strategy column")
        print("Columns:", list(trades.columns))
        return None

    t = trades[trades["strategy"] == name].copy()
    if len(t) == 0:
        print(f"\n{name}: no trades")
        return None

    mean_pnl = t["trade_pnl"].mean()
    std_pnl = t["trade_pnl"].std(ddof=1)
    median_pnl = t["trade_pnl"].median()
    winrate = (t["trade_pnl"] > 0).mean()
    sharpe = (mean_pnl / std_pnl) * np.sqrt(252 / hold_days) if std_pnl and std_pnl > 0 else np.nan

    print(f"\n{name}")
    print(f"Trades: {len(t)}")
    print(f"Avg PnL: {mean_pnl:.6f}")
    print(f"Median PnL: {median_pnl:.6f}")
    print(f"Std PnL: {std_pnl:.6f}")
    print(f"Win rate: {winrate:.2%}")
    print(f"Sharpe (approx): {sharpe:.2f}")

    return {
        "strategy": name,
        "trades": int(len(t)),
        "avg_pnl": float(mean_pnl),
        "median_pnl": float(median_pnl),
        "std_pnl": float(std_pnl) if pd.notna(std_pnl) else np.nan,
        "winrate": float(winrate),
        "sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
    }


# =========================================================
# 1) LOAD + CLEAN
# =========================================================
if not Path(CSV_PATH).exists():
    raise FileNotFoundError(f"Could not find {CSV_PATH}. Update CSV_PATH first.")

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.replace("[", "", regex=False).str.replace("]", "", regex=False)

required_cols = [
    "QUOTE_DATE", "UNDERLYING_LAST", "EXPIRE_DATE", "DTE", "STRIKE",
    "C_BID", "C_ASK", "C_IV", "C_DELTA",
    "P_BID", "P_ASK", "P_IV", "P_DELTA"
]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing columns in CSV: {missing_cols}")

df["QUOTE_DATE"] = pd.to_datetime(df["QUOTE_DATE"], errors="coerce")
df["EXPIRE_DATE"] = pd.to_datetime(df["EXPIRE_DATE"], errors="coerce")

num_cols = [
    "UNDERLYING_LAST", "DTE", "STRIKE",
    "C_BID", "C_ASK", "C_IV", "C_DELTA",
    "P_BID", "P_ASK", "P_IV", "P_DELTA"
]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=required_cols).copy()

# Basic quote sanity
df = df[
    (df["C_BID"] > 0) &
    (df["C_ASK"] >= df["C_BID"]) &
    (df["P_BID"] > 0) &
    (df["P_ASK"] >= df["P_BID"])
].copy()

# Mid prices
df["C_MID"] = 0.5 * (df["C_BID"] + df["C_ASK"])
df["P_MID"] = 0.5 * (df["P_BID"] + df["P_ASK"])

# DTE filter
df = df[(df["DTE"] >= DTE_MIN) & (df["DTE"] <= DTE_MAX)].copy()

# Stable ATM-ish selection
df["ABS_STRIKE_DIST"] = (df["STRIKE"] - df["UNDERLYING_LAST"]).abs()
df["DTE_DIST_TO_TARGET"] = (df["DTE"] - TARGET_DTE).abs()

atm = (
    df.sort_values(["QUOTE_DATE", "ABS_STRIKE_DIST", "DTE_DIST_TO_TARGET"])
      .groupby("QUOTE_DATE", as_index=False)
      .first()
      .copy()
)

atm = atm.sort_values("QUOTE_DATE").reset_index(drop=True)

print("Rows in cleaned df:", len(df))
print("Daily ATM rows:", len(atm))


# =========================================================
# 2) UNDERLYING SERIES + TARGET + FEATURES
# =========================================================
spy = (
    atm[["QUOTE_DATE", "UNDERLYING_LAST"]]
    .drop_duplicates()
    .sort_values("QUOTE_DATE")
    .rename(columns={"UNDERLYING_LAST": "SPY"})
    .reset_index(drop=True)
)

spy["LOG_RETURN"] = np.log(spy["SPY"] / spy["SPY"].shift(1))

# Target: future realized vol over HOLD_DAYS
future_sq = sum(spy["LOG_RETURN"].shift(-i).pow(2) for i in range(1, HOLD_DAYS + 1))
spy["RV_FUTURE"] = np.sqrt(future_sq)

# HAR-style features
spy["ABS_RET_1D"] = spy["LOG_RETURN"].abs()
spy["NEG_RET_1D"] = (spy["LOG_RETURN"] < 0).astype(float)
spy["RET_5D"] = spy["LOG_RETURN"].rolling(5).sum()
spy["RV_5D"] = np.sqrt(spy["LOG_RETURN"].pow(2).rolling(5).sum())
spy["RV_10D"] = np.sqrt(spy["LOG_RETURN"].pow(2).rolling(10).sum())
spy["RV_22D"] = np.sqrt(spy["LOG_RETURN"].pow(2).rolling(22).sum())
spy["VOL_OF_VOL_22"] = spy["RV_5D"].rolling(22).std()
spy["RET_SKEW_22"] = spy["LOG_RETURN"].rolling(22).skew()

feature_cols = [
    "ABS_RET_1D",
    "NEG_RET_1D",
    "RET_5D",
    "RV_5D",
    "RV_10D",
    "RV_22D",
    "VOL_OF_VOL_22",
    "RET_SKEW_22",
]

# For this run, only HAR OLS is used in the final results
har_cols = ["ABS_RET_1D", "RV_5D", "RV_22D"]

atm = atm.merge(
    spy[["QUOTE_DATE", "RV_FUTURE"] + feature_cols],
    on="QUOTE_DATE",
    how="left"
)

atm = atm.dropna(subset=["RV_FUTURE"] + feature_cols + ["C_IV", "P_IV"]).copy()
atm["IV_ATM_ANN"] = 0.5 * (atm["C_IV"] + atm["P_IV"])
atm["IV_5D"] = annual_iv_to_horizon(atm["IV_ATM_ANN"], HOLD_DAYS)

print("ATM rows after feature merge:", len(atm))


# =========================================================
# 3) TRAIN / TEST SPLIT
# =========================================================
train = atm[atm["QUOTE_DATE"] < TRAIN_END_DATE].copy()
test_all = atm[atm["QUOTE_DATE"] >= TRAIN_END_DATE].copy()

if len(train) < 50:
    raise ValueError("Training sample too small. Move TRAIN_END_DATE later.")
if len(test_all) < 50:
    raise ValueError("Test sample too small. Move TRAIN_END_DATE earlier.")

X_train_har = train[har_cols].copy()
X_test_har = test_all[har_cols].copy()

y_train = train["RV_FUTURE"].copy()
y_test = test_all["RV_FUTURE"].copy()

print("\nForecast evaluation")
forecast_rows = []

# Baselines
forecast_rows.append(summarize_forecast(y_test.values, test_all["RV_5D"].values, "baseline_rv5d"))
forecast_rows.append(summarize_forecast(y_test.values, test_all["IV_5D"].values, "baseline_iv"))

# HAR OLS
X_har_i = np.column_stack([np.ones(len(X_train_har)), X_train_har.values])
beta_har = np.linalg.lstsq(X_har_i, y_train.values, rcond=None)[0]

def predict_har_ols(X_df):
    X_i = np.column_stack([np.ones(len(X_df)), X_df.values])
    return X_i @ beta_har

pred_har = predict_har_ols(X_test_har)
test_all["PRED_HAR_OLS"] = pred_har
forecast_rows.append(summarize_forecast(y_test.values, pred_har, "har_ols"))


# =========================================================
# 4) SIGNAL FROM HAR OLS VS IV
# =========================================================
pred_col = "PRED_HAR_OLS"
tag = "har_ols"

pred = test_all[pred_col]
iv = test_all["IV_5D"]

if SIGNAL_USE_RELATIVE_SPREAD:
    spread = (pred - iv) / iv
    spread_col = "REL_SPREAD_HAR_OLS"
else:
    spread = pred - iv
    spread_col = "ABS_SPREAD_HAR_OLS"

threshold = float(spread.abs().quantile(THRESHOLD_QUANTILE))
signal_col = "SIGNAL_HAR_OLS"

test_all[spread_col] = spread
test_all[signal_col] = np.where(
    spread > threshold, 1,
    np.where(spread < -threshold, -1, 0)
)

print(f"\nSignal diagnostics: {tag}")
print(test_all[spread_col].describe())
print(f"Threshold = {threshold:.6f}")
print(test_all[signal_col].value_counts(dropna=False).sort_index())

test_all["SIGNAL_ALWAYS_SHORT"] = -1
test_all["SIGNAL_ALWAYS_LONG"] = 1


# =========================================================
# 5) BACKTEST ENGINE
# =========================================================
df_keyed = df.set_index(["QUOTE_DATE", "EXPIRE_DATE", "STRIKE"]).sort_index()

def run_backtest(signal_col, pred_col, spread_col, threshold_value, tag):
    trades = []
    daily_rows = []

    stats = {
        "total_test_days": 0,
        "signal_zero": 0,
        "too_close_to_end": 0,
        "missing_contract_path": 0,
        "executed": 0
    }

    trade_dates = np.array(sorted(test_all["QUOTE_DATE"].unique()))
    i = 0

    while i < len(trade_dates):
        entry_date = trade_dates[i]
        row_entry = test_all.loc[test_all["QUOTE_DATE"] == entry_date].iloc[0]
        stats["total_test_days"] += 1

        direction = int(row_entry[signal_col])
        if direction == 0:
            stats["signal_zero"] += 1
            i += 1
            continue

        expiry = row_entry["EXPIRE_DATE"]
        strike = float(row_entry["STRIKE"])

        window = trade_dates[i : i + HOLD_DAYS + 1]
        if len(window) < HOLD_DAYS + 1:
            stats["too_close_to_end"] += 1
            break

        exit_date = window[-1]

        path = []
        missing = False

        for d in window:
            key = (d, expiry, strike)
            if key not in df_keyed.index:
                missing = True
                break

            r = df_keyed.loc[key]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]

            path.append({
                "date": d,
                "S": float(r["UNDERLYING_LAST"]),
                "c_bid": float(r["C_BID"]),
                "c_ask": float(r["C_ASK"]),
                "c_mid": float(r["C_MID"]),
                "c_delta": float(r["C_DELTA"]),
                "p_bid": float(r["P_BID"]),
                "p_ask": float(r["P_ASK"]),
                "p_mid": float(r["P_MID"]),
                "p_delta": float(r["P_DELTA"]),
            })

        if missing:
            stats["missing_contract_path"] += 1
            i += 1
            continue

        entry = path[0]
        entry_px = (entry["c_ask"] + entry["p_ask"]) if direction == 1 else (entry["c_bid"] + entry["p_bid"])

        cash = 0.0
        cash -= direction * entry_px

        total_delta = entry["c_delta"] + entry["p_delta"]
        hedge_shares = 0.0
        target_shares = -direction * total_delta

        traded_shares = target_shares - hedge_shares
        cash -= traded_shares * entry["S"]
        cash -= abs(traded_shares * entry["S"]) * (UNDERLYING_TC_BPS / 1e4)
        hedge_shares = target_shares

        for t in range(1, len(path)):
            cur = path[t]

            total_delta = cur["c_delta"] + cur["p_delta"]
            target_shares = -direction * total_delta

            traded_shares = target_shares - hedge_shares
            cash -= traded_shares * cur["S"]
            cash -= abs(traded_shares * cur["S"]) * (UNDERLYING_TC_BPS / 1e4)
            hedge_shares = target_shares

            straddle_mid = cur["c_mid"] + cur["p_mid"]
            opt_value_mid = direction * straddle_mid
            port_value = cash + hedge_shares * cur["S"] + opt_value_mid

            daily_rows.append({
                "strategy": tag,
                "trade_entry_date": entry_date,
                "date": cur["date"],
                "expiry": expiry,
                "strike": strike,
                "direction": direction,
                "pred_rv": float(row_entry[pred_col]) if pred_col is not None else np.nan,
                "iv_5d": float(row_entry["IV_5D"]),
                "spread_signal": float(row_entry[spread_col]) if spread_col is not None else np.nan,
                "portfolio_value": port_value
            })

        exit_row = path[-1]
        exit_px = (exit_row["c_bid"] + exit_row["p_bid"]) if direction == 1 else (exit_row["c_ask"] + exit_row["p_ask"])
        cash += direction * exit_px

        traded_shares = -hedge_shares
        cash -= traded_shares * exit_row["S"]
        cash -= abs(traded_shares * exit_row["S"]) * (UNDERLYING_TC_BPS / 1e4)
        hedge_shares = 0.0

        trades.append({
            "strategy": tag,
            "entry_date": entry_date,
            "exit_date": exit_date,
            "expiry": expiry,
            "strike": strike,
            "direction": direction,
            "entry_straddle_px": entry_px,
            "exit_straddle_px": exit_px,
            "pred_rv": float(row_entry[pred_col]) if pred_col is not None else np.nan,
            "iv_5d": float(row_entry["IV_5D"]),
            "spread_signal": float(row_entry[spread_col]) if spread_col is not None else np.nan,
            "threshold": float(threshold_value) if threshold_value is not None else np.nan,
            "trade_pnl": cash
        })

        stats["executed"] += 1
        i += HOLD_DAYS

    print(f"\nDEBUG {tag}: {stats}")
    return pd.DataFrame(trades), pd.DataFrame(daily_rows)


# =========================================================
# 6) RUN BACKTESTS
# =========================================================
trade_frames = []
daily_frames = []

tr_har, dd_har = run_backtest(
    signal_col=signal_col,
    pred_col=pred_col,
    spread_col=spread_col,
    threshold_value=threshold,
    tag="timed_har_ols_straddle"
)

if len(tr_har) > 0:
    trade_frames.append(tr_har)
if len(dd_har) > 0:
    daily_frames.append(dd_har)

# Benchmarks
tr_short, dd_short = run_backtest(
    signal_col="SIGNAL_ALWAYS_SHORT",
    pred_col=None,
    spread_col=None,
    threshold_value=None,
    tag="always_short_straddle"
)
tr_long, dd_long = run_backtest(
    signal_col="SIGNAL_ALWAYS_LONG",
    pred_col=None,
    spread_col=None,
    threshold_value=None,
    tag="always_long_straddle"
)

if len(tr_short) > 0:
    trade_frames.append(tr_short)
if len(dd_short) > 0:
    daily_frames.append(dd_short)

if len(tr_long) > 0:
    trade_frames.append(tr_long)
if len(dd_long) > 0:
    daily_frames.append(dd_long)

trades_df = pd.concat(trade_frames, ignore_index=True) if len(trade_frames) > 0 else pd.DataFrame()
daily_df = pd.concat(daily_frames, ignore_index=True) if len(daily_frames) > 0 else pd.DataFrame()

trades_df.to_csv(OUT_TRADES, index=False)
daily_df.to_csv(OUT_DAILY_PNL, index=False)

print(f"\nSaved trades -> {OUT_TRADES} ({len(trades_df):,} trades)")
print(f"Saved daily pnl -> {OUT_DAILY_PNL} ({len(daily_df):,} rows)")


# =========================================================
# 7) SUMMARIES
# =========================================================
print("\n========== FORECAST SUMMARY ==========")
forecast_df = pd.DataFrame(forecast_rows).sort_values("rmse")
print(forecast_df.to_string(index=False))

print("\n========== TRADING SUMMARY ==========")
strategy_names = list(trades_df["strategy"].unique()) if len(trades_df) > 0 else []
trade_summary_rows = []
for s in strategy_names:
    out = summarize_trades(trades_df, s)
    if out is not None:
        trade_summary_rows.append(out)

if len(trade_summary_rows) > 0:
    trade_summary_df = pd.DataFrame(trade_summary_rows).sort_values("sharpe", ascending=False)
    print("\nRanked trading results:")
    print(trade_summary_df.to_string(index=False))


# =========================================================
# 8) DIRECTION BREAKDOWN FOR TIMED STRATEGY
# =========================================================
timed_only = trades_df[trades_df["strategy"] == "timed_har_ols_straddle"].copy() if len(trades_df) > 0 else pd.DataFrame()
if len(timed_only) > 0:
    print("\n========== DIRECTION BREAKDOWN ==========")
    print("\ntimed_har_ols_straddle")
    print(timed_only["direction"].value_counts().sort_index())
    print(timed_only.groupby("direction")["trade_pnl"].agg(["count", "mean", "median", "std"]).to_string())