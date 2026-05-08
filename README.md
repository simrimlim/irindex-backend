# IR Index Backend

A FastAPI backend for technical analysis on equities — pulls market data, computes indicators (SMA, RSI, MACD, VWAP), generates signals, and runs simple backtests.

## Stack
- Python · FastAPI · pandas · NumPy
- Polygon.io for market data

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env   # add your own POLYGON_API_KEY
uvicorn main:app --reload
```

The API key is yours to bring — get one at [polygon.io](https://polygon.io).
