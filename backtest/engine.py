from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


def _build_run_tag(symbols: list[str], interval: str, run_start: str, run_end: str) -> str:
    """
    Build a compact run tag to avoid Windows path-length issues.
    """
    joined = ",".join(symbols)
    digest = hashlib.sha1(joined.encode("utf-8")).hexdigest()[:10]
    if len(symbols) <= 5:
        symbols_part = "-".join(symbols)
    else:
        symbols_part = f"{len(symbols)}syms-{symbols[0]}-{symbols[-1]}"
    return f"{symbols_part}_{interval}_{run_start}_{run_end}_{digest}"


def _compute_ts_from_tt1(tt1: pd.Series, window: int = 63) -> pd.Series:
    roll_mean = tt1.rolling(window, min_periods=window).mean()
    roll_std = tt1.rolling(window, min_periods=window).std(ddof=0).replace(0, np.nan)
    return (tt1 - roll_mean) / roll_std


def _read_signal_csv(path: Path, symbol: str, ts_window: int = 63) -> pd.DataFrame:
    """
    Load Date, Close, and trend signal `ts` (rolling z-score of tt1).
    If `ts` is absent (legacy CSV), compute from `tt1` with the same window.
    """
    df = pd.read_csv(path)
    if "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError(f"{path} must contain Date and Close columns")
    if "ts" in df.columns:
        out = df[["Date", "Close", "ts"]].copy()
    elif "tt1" in df.columns:
        tmp = df[["Date", "Close", "tt1"]].copy()
        tt1 = pd.to_numeric(tmp["tt1"], errors="coerce")
        tmp["ts"] = _compute_ts_from_tt1(tt1, ts_window)
        out = tmp[["Date", "Close", "ts"]]
    else:
        raise ValueError(f"{path} must contain ts or tt1 column")
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").set_index("Date")
    return out.rename(columns={"Close": f"{symbol}_Close", "ts": f"{symbol}_ts"})


def _build_benchmark_equity(
    dates: pd.DatetimeIndex,
    *,
    symbol: str,
    interval: str,
    initial_capital: float,
    align_start: pd.Timestamp | None = None,
) -> pd.Series | None:
    """
    Buy-and-hold benchmark on ``dates`` (normalized).

    If ``align_start`` is set, only ``dates >= align_start`` are returned and the series is
    normalized so the **first** row equals ``initial_capital`` (same economic start as the
    strategy when it first takes market exposure).
    """
    if len(dates) == 0:
        return None
    dates_norm = pd.DatetimeIndex(dates).normalize()
    if align_start is not None:
        a0 = pd.Timestamp(align_start).normalize()
        sub_mask = dates_norm >= a0
        sub_dates = dates_norm[sub_mask]
        if len(sub_dates) == 0:
            return None
        start = sub_dates.min().strftime("%Y-%m-%d")
    else:
        sub_dates = dates_norm
        start = dates_norm.min().strftime("%Y-%m-%d")

    # yfinance `end` is exclusive
    end = (dates_norm.max() + timedelta(days=1)).strftime("%Y-%m-%d")
    hist = yf.Ticker(symbol).history(start=start, end=end, interval=interval, auto_adjust=True)
    if hist.empty or "Close" not in hist.columns:
        return None
    close = hist["Close"].copy()
    close.index = pd.to_datetime(close.index)
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_localize(None)
    close.index = close.index.normalize()
    close = close.groupby(close.index).last()
    close = close.reindex(sub_dates).ffill().bfill()
    if close.isna().all() or float(close.iloc[0]) == 0.0:
        return None
    bench = (close / float(close.iloc[0])) * float(initial_capital)
    bench.index = sub_dates
    return bench


def run_backtest_from_signal_csvs(
    signal_csv_by_symbol: dict[str, str | Path],
    *,
    interval: str = "1d",
    initial_capital: float = 100_000.0,
    benchmark_symbol: str = "QQQ",
    results_root: Path | None = None,
    output_subdir: str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """
    Multi-symbol backtest on **union of all calendar dates** in the provided CSVs (no inner-join
    truncation to the shortest ticker). Each day, a symbol is eligible for the long basket only
    if ``ts[t]`` and ``ts[t-1]`` are both finite (IPO / sparse names simply do not contribute until
    they have data). Held positions earn that day's ``Close`` return; if ``pct_change`` is NaN
    (missing bar), that name contributes **0** PnL for that day.
    """
    if not signal_csv_by_symbol:
        raise ValueError("signal_csv_by_symbol must not be empty")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be > 0")

    clean_symbols = sorted([s.upper().strip() for s in signal_csv_by_symbol.keys() if s.strip()])
    frames: list[pd.DataFrame] = []
    normalized_paths: dict[str, Path] = {}
    for symbol in clean_symbols:
        csv_path = Path(signal_csv_by_symbol[symbol]).resolve()
        if not csv_path.exists():
            raise ValueError(f"Signal CSV not found for {symbol}: {csv_path}")
        normalized_paths[symbol] = csv_path
        frames.append(_read_signal_csv(csv_path, symbol))

    wide = pd.concat(frames, axis=1, join="outer").sort_index()
    wide = wide[~wide.index.duplicated(keep="first")]
    if len(wide) < 3:
        raise ValueError("Not enough calendar rows after merging signal CSVs for backtest")

    close_cols = [f"{s}_Close" for s in clean_symbols]
    ts_cols = [f"{s}_ts" for s in clean_symbols]

    close_df = wide[close_cols].copy()
    ts_df = wide[ts_cols].copy()
    close_returns = close_df.pct_change()
    valid_ts = ts_df.notna() & ts_df.shift(1).notna()
    signal_up = ts_df.gt(ts_df.shift(1)) & valid_ts
    signal_up.columns = clean_symbols

    dates = wide.index
    equity_curve: list[float] = [float(initial_capital)]
    daily_pnl_rows: list[dict[str, Any]] = []
    contribution = {s: 0.0 for s in clean_symbols}
    capital = float(initial_capital)

    weights_prev = {s: 0.0 for s in clean_symbols}
    daily_pnl_rows.append({"Date": dates[0].strftime("%Y-%m-%d"), "PortfolioPnL": 0.0})
    first_trading_date: pd.Timestamp | None = None

    for i in range(1, len(dates)):
        dt = dates[i]
        pnl_today = 0.0
        for s in clean_symbols:
            w = weights_prev[s]
            if w == 0.0:
                continue
            r_raw = close_returns.loc[dt, f"{s}_Close"]
            r = 0.0 if pd.isna(r_raw) else float(r_raw)
            pnl_s = capital * w * r
            contribution[s] += pnl_s
            pnl_today += pnl_s
        capital += pnl_today
        equity_curve.append(capital)
        daily_pnl_rows.append({"Date": dt.strftime("%Y-%m-%d"), "PortfolioPnL": pnl_today})
        if first_trading_date is None and abs(pnl_today) > 1e-6:
            first_trading_date = pd.Timestamp(dt).normalize()

        investable = [s for s in clean_symbols if signal_up.loc[dt, s] == True]
        if investable:
            w = 1.0 / len(investable)
            weights_prev = {s: (w if s in investable else 0.0) for s in clean_symbols}
        else:
            weights_prev = {s: 0.0 for s in clean_symbols}

    equity_series = pd.Series(equity_curve, index=dates, name="Equity")
    benchmark_equity = _build_benchmark_equity(
        dates,
        symbol=benchmark_symbol.upper().strip(),
        interval=interval,
        initial_capital=initial_capital,
        align_start=first_trading_date,
    )
    cummax = equity_series.cummax()
    drawdown_series = (equity_series / cummax) - 1.0
    total_pnl = float(equity_series.iloc[-1] - initial_capital)
    total_return = float((equity_series.iloc[-1] / initial_capital) - 1.0)

    contrib_df = (
        pd.DataFrame([{"symbol": s, "pnl_amount": float(v)} for s, v in contribution.items()])
        .sort_values("pnl_amount", ascending=False)
        .reset_index(drop=True)
    )
    contrib_df["pct_of_total_pnl"] = contrib_df["pnl_amount"] / total_pnl if abs(total_pnl) > 1e-12 else 0.0
    top10 = contrib_df.head(10).copy()

    root = results_root or Path(__file__).resolve().parent.parent
    result_dir = root / "results" / "backtest"
    if output_subdir:
        result_dir = result_dir / output_subdir
    result_dir.mkdir(parents=True, exist_ok=True)
    run_start = dates.min().strftime("%Y%m%d")
    run_end = dates.max().strftime("%Y%m%d")
    run_tag = _build_run_tag(clean_symbols, interval, run_start, run_end)

    equity_path = result_dir / f"{run_tag}_equity_curve.csv"
    drawdown_path = result_dir / f"{run_tag}_drawdown_curve.csv"
    pnl_path = result_dir / f"{run_tag}_daily_pnl.csv"
    top10_path = result_dir / f"{run_tag}_top10_contributors.csv"

    equity_series.rename("equity").to_csv(equity_path, index_label="Date")
    drawdown_series.rename("drawdown").to_csv(drawdown_path, index_label="Date")
    pd.DataFrame(daily_pnl_rows).to_csv(pnl_path, index=False)
    top10.to_csv(top10_path, index=False)

    equity_plot_path: Path | None = None
    drawdown_plot_path: Path | None = None
    if save_plot:
        plot_start = first_trading_date if first_trading_date is not None else equity_series.index.min()
        eq_plot = equity_series[equity_series.index >= plot_start]
        if len(eq_plot) > 0:
            cummax_plot = eq_plot.cummax()
            drawdown_plot_series = (eq_plot / cummax_plot) - 1.0
        else:
            drawdown_plot_series = drawdown_series

        fig1, ax1 = plt.subplots(figsize=(11, 5))
        ax1.plot(eq_plot.index, eq_plot.values, color="navy", linewidth=1.6, label="Strategy")
        if benchmark_equity is not None:
            bench_plot = benchmark_equity.reindex(eq_plot.index).ffill()
            if not bench_plot.isna().all():
                ax1.plot(
                    bench_plot.index,
                    bench_plot.values,
                    color="dimgray",
                    linewidth=1.4,
                    linestyle="--",
                    label=f"Buy & Hold {benchmark_symbol.upper().strip()} (same start)",
                )
        if first_trading_date is not None:
            t0_label = first_trading_date.strftime("%Y-%m-%d")
            eq_title = f"Portfolio Equity (from first live exposure, {t0_label})"
            dd_title = f"Portfolio Drawdown (from first live exposure, {t0_label})"
        else:
            eq_title = "Portfolio Equity Curve"
            dd_title = "Portfolio Drawdown Curve"
        ax1.set_title(eq_title)
        ax1.set_ylabel("Portfolio Value")
        ax1.set_xlabel("Date")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left")
        fig1.tight_layout()
        equity_plot_path = result_dir / f"{run_tag}_equity_curve.png"
        fig1.savefig(equity_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(11, 5))
        ax2.plot(drawdown_plot_series.index, drawdown_plot_series.values, color="crimson", linewidth=1.6)
        ax2.fill_between(
            drawdown_plot_series.index, drawdown_plot_series.values, 0.0, color="crimson", alpha=0.2
        )
        ax2.set_title(dd_title)
        ax2.set_ylabel("Drawdown")
        ax2.set_xlabel("Date")
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        drawdown_plot_path = result_dir / f"{run_tag}_drawdown_curve.png"
        fig2.savefig(drawdown_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig2)

    print(
        "[backtest] Calendar: union of all symbol dates "
        f"({dates.min().date()} -> {dates.max().date()}), {len(dates)} days. "
        "Long basket uses only symbols with valid ts[t] and ts[t-1] each day; "
        "missing daily returns on held names count as 0 (no inner-join truncation)."
    )

    return {
        "symbols": clean_symbols,
        "interval": interval,
        "calendar_mode": "union_all_dates",
        "strategy_note": (
            "Union calendar across tickers; each day only names with finite ts[t] and ts[t-1] "
            "can enter the equal-weight long. Missing Close pct_change for a held name → 0 PnL that day."
        ),
        "start_date": dates.min().isoformat()[:10],
        "end_date": dates.max().isoformat()[:10],
        "initial_capital": initial_capital,
        "final_equity": float(equity_series.iloc[-1]),
        "total_pnl": total_pnl,
        "total_return": total_return,
        "max_drawdown": float(drawdown_series.min()),
        "rows": int(len(dates)),
        "run_tag": run_tag,
        "benchmark_symbol": benchmark_symbol.upper().strip(),
        "benchmark_available": benchmark_equity is not None,
        "first_trading_date": (
            first_trading_date.strftime("%Y-%m-%d") if first_trading_date is not None else None
        ),
        "benchmark_note": (
            "Buy & hold normalized to initial capital on the first strategy day with non-zero "
            "position PnL; equity/drawdown plots omit prior cash-only period."
            if first_trading_date is not None
            else "No non-zero PnL day found; benchmark and plots use full calendar."
        ),
        "signal_csv_by_symbol": {k: str(v) for k, v in normalized_paths.items()},
        "equity_csv_path": str(equity_path.resolve()),
        "drawdown_csv_path": str(drawdown_path.resolve()),
        "daily_pnl_csv_path": str(pnl_path.resolve()),
        "top10_csv_path": str(top10_path.resolve()),
        "equity_plot_path": str(equity_plot_path.resolve()) if equity_plot_path else None,
        "drawdown_plot_path": str(drawdown_plot_path.resolve()) if drawdown_plot_path else None,
        "top10_contributors": top10.to_dict(orient="records"),
    }
