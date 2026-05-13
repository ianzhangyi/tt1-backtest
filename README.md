# tt1-backtest

Backtest repo that reads OBV-MACD CSV files and runs a daily rebalance strategy.

Rule:
- day 1 collects signal only, no holdings
- invest in symbols where `tt1[t] > tt1[t-1]`
- equal weight across investable symbols
- rebalance daily at close

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Run from CSV

```powershell
.\.venv\Scripts\python.exe run_backtest_from_csv.py --symbol-csv AAPL=C:\path\AAPL_obv_macd_data.csv MSFT=C:\path\MSFT_obv_macd_data.csv NVDA=C:\path\NVDA_obv_macd_data.csv --initial-capital 100000
```

Outputs:
- `results/backtest/*_equity_curve.csv`
- `results/backtest/*_drawdown_curve.csv`
- `results/backtest/*_top10_contributors.csv`
