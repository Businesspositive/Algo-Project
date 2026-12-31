# Algo-Project

Algo-Project is a Python-based algorithmic trading framework for market screening, strategy backtesting, and paper trading. It combines configurable data sources, market-regime detection, strategy routing, and simulated broker execution.

> This project is for research and education. It does not provide guaranteed returns or financial advice. Use paper trading and testnet integrations before considering any live deployment.

## Features

- Market-regime detection using volatility and trend indicators
- Strategy routing based on the detected market regime
- RSI mean-reversion, Donchian breakout, and momentum strategies
- Fyers and Yahoo Finance data-source implementations
- Daily NSE market screening
- Paper-trading orchestration with position, exposure, and trade-history tracking
- Fyers paper broker and optional Binance testnet broker support
- Backtesting utilities and pytest coverage

## Requirements

- Python 3.10 or later
- `pip`
- Internet access for live or historical market data
- Fyers credentials for the Fyers market-data and authentication workflows

## Installation

```bash
git clone https://github.com/Businesspositive/Algo-Project.git
cd Algo-Project

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For development:

```bash
pip install -r requirements-dev.txt
```

## Configuration

Create a `.env` file in the project root and configure the Fyers variables required by the selected workflow:

```dotenv
client_id=your_fyers_client_id
client_secret=your_fyers_client_secret
FYERS_REDIRECT_URI=http://127.0.0.1:5000/webhook
FYERS_AUTH_CODE=one_time_auth_code
FYERS_PIN=optional_refresh_pin
```

`FYERS_AUTH_CODE` is needed when generating the initial access token. `FYERS_PIN` is optional and may be used during token refresh.

Never commit `.env`, API keys, access tokens, or PINs. The project ignores `.env` and other local secret files.

## Usage

### Run a market-regime scan

```bash
python main_regime_scan.py
```

The scan uses Fyers data and prints eligible symbols and strategy signals for the configured NIFTY 50-style universe.

### Run the paper-trading workflow

```bash
python orchestrator.py
```

The orchestrator uses simulated execution and logs trades to `paper_trade_log.csv` by default. Broker and data-provider configuration must be reviewed before running.

### Run the webhook example

```bash
python main.py
```

This starts a local Flask server with a webhook endpoint at `http://127.0.0.1:5000/webhook`.

## Testing

```bash
pytest -q
```

Tests use deterministic fixtures and simulated components. They should not require live broker credentials or submit real orders.

## Project Structure

```text
core/
  data/          Data-source interfaces and Fyers/Yahoo Finance implementations
  strategies/    Strategy implementations and registry
regimes/         Regime detection and stability logic
screens/         Daily market-selection workflow
backtester/      Backtesting utilities
tests/           Unit and integration tests
docs/            Setup, architecture, and development guides
brokers.py       Simulated and testnet broker implementations
orchestrator.py  Paper-trading execution loop
main_regime_scan.py
                 Daily market-screening entry point
main.py          Flask webhook example
```

## Documentation

- [Setup](docs/SETUP.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Development](docs/DEVELOPMENT.md)
