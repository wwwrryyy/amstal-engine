# Amstal Engine (`amstal-engine`)

Python data, signal, risk, and live IPC inference engine for US equity swing analysis, built to pair with [`amstal-terminal`](https://github.com/wwwrryyy/amstal-terminal).

For full specifications and system design, see [`PRD.md`](./PRD.md) and [`architecture.md`](./architecture.md).

## What It Does

- **Market & Filing Data**: Loads OHLCV market data (`yfinance` / Parquet), SEC EDGAR filings (XBRL & Form 4), and news sentiment.
- **Signals & Risk**: Runs LightGBM and PyTorch models to generate equity signals, market regime states, and portfolio sizing recommendations.
- **Local IPC**: Serves JSON-RPC requests over Unix Domain Socket (`/tmp/amstal.sock`) and streams live updates over WebSocket (`ws://127.0.0.1:8194`).

## Directory Layout

```text
amstal-engine/
├── src/
│   ├── main.py        # Engine daemon entrypoint & live stream loop
│   ├── data/          # Market data, SEC EDGAR, fundamentals, and universe loaders
│   ├── features/      # Feature engineering, news sentiment, and peer graphs
│   ├── models/        # LightGBM, PyTorch, and regime models
│   ├── label/         # Target labeling and sample weights
│   ├── risk/          # Calibration and position sizing
│   ├── ipc/           # Unix socket server, WebSocket broadcaster, live providers
│   └── backtest/      # Walk-forward backtesting and metrics
├── scripts/           # Training, spec audit, and validation scripts
└── tests/             # Unit and IPC tests
```

## Quick Start

```bash
git clone git@github.com:wwwrryyy/amstal-engine.git
cd amstal-engine
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest tests/
python scripts/audit_specs.py
python src/main.py
```

Set `SEC_EDGAR_USER_AGENT` before querying SEC EDGAR endpoints (see [`.env.example`](./.env.example)).

## License

[MIT](./LICENSE). Research software provided as-is; not investment advice.
