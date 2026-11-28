# ML-Stock-Analysis

ML-Stock-Analysis trains models for Indonesian equities, generates daily 5- and 10-session forecasts, and displays the results in a Streamlit Analytics Hub.

## Setup

Run the commands from the repository root. Both setups read and write pipeline artifacts under `data/`. Keep the seed files in `data/base/` available for the first model development run.

### Conda

Install Conda and Chrome or Chromium. The supplied environment installs Python 3.10, .NET SDK 8, and the pipeline's Python dependencies.

```bash
conda env create -f environment.yml
conda activate base_stocknub
```

Start the Organizer API before running daily forecasts from step `0`. Point `ORGANIZER_BASE_URL` at its host address. If you use the Organizer project's default Docker port, set it in the same shell where you run forecasts.

```bash
export ORGANIZER_BASE_URL=http://127.0.0.1:8001
```

The IDX download step opens a dedicated local browser window when it needs new market data. Complete any IDX verification there. Set `CHROME_BINARY` to the browser executable if it is installed in a custom location.

### Docker Compose

Install Docker with the Compose plugin. Copy the example configuration if you are setting up this checkout for the first time, then create the external network if it does not already exist.

```bash
test -f .env || cp .env.example .env
docker network inspect stock-analysis-backend >/dev/null 2>&1 || docker network create stock-analysis-backend
docker compose up --build -d --wait pipeline-service
```

Start the Organizer API on `stock-analysis-backend` before running daily forecasts from step `0`. The example `.env` points to `http://organizer-api:8000`, the Organizer project's default address on that network. Edit `ORGANIZER_BASE_URL` in `.env` if the API uses a different address reachable from the container.

Open [the IDX desktop](http://127.0.0.1:7900/vnc.html), select **Connect**, and complete any IDX verification in Chromium. Use the port from `IDX_DESKTOP_PORT` if you changed it in `.env`. The service keeps the browser available between jobs and stores its profile in the `idx-chrome-profile` volume. The repository is mounted at `/app`, so the container writes pipeline outputs to the host's `data/` directory.

## Run the entrypoints

Run model development first if `data/prod/` lacks trained models or the selected ticker list. Then run daily forecasts to refresh production forecasts and scores. Start the Analytics Hub to browse those artifacts.

### 1. Model development

This job fetches historical data, selects tickers, builds features and labels, trains model versions 1–4, and generates forecasts. It rebuilds `data/dev/` from `data/prod/` or falls back to `data/base/` on a fresh checkout. A successful run replaces `data/prod/` with the contents of `data/dev/`.

**Conda**

```bash
python -m entrypoints.model_development_pipeline
```

**Docker**

```bash
docker compose exec pipeline-service python -m entrypoints.model_development_pipeline --with_docker
```

The default run covers steps `0` through `15`. Use `--start_step N` and `--end_step N` to choose an inclusive range. Add `--skip_prod_sync` when resuming with existing intermediate files in `data/dev/`. A successful partial run also promotes `data/dev/` to production.

### 2. Daily forecasts

This job runs against `data/prod/`. It refreshes market data, forecasts with the trained models, and generates scores and trading simulations. Step `0` reads the production ticker list and selected ticker list and fetches additional tickers from the Organizer API.

**Conda**

```bash
python -m entrypoints.daily_forecasts
```

**Docker**

```bash
docker compose exec pipeline-service python -m entrypoints.daily_forecasts --with_docker
```

The default run covers steps `0` through `11`. Use `--start_step N` to resume at a later step if the preceding outputs are already available. For a host scheduler, use `docker compose exec -T` with the same command.

### 3. Analytics Hub

The Analytics Hub reads production artifacts and displays model performance, trading simulations, and daily recommendations.

**Conda**

```bash
python -m streamlit run entrypoints/analytics_hub.py
```

**Docker**

```bash
docker compose up --build initialize-analytics-hub
```

Open [the Analytics Hub](http://127.0.0.1:8501).

## Optional services

- **JupyterLab** launches with `jupyter lab` in Conda or `docker compose up --build initialize-jupyter-lab` in Docker. Open [JupyterLab](http://127.0.0.1:8888).
- **FastAPI** launches with `docker compose up --build initialize-fastapi`. Open [Swagger UI](http://127.0.0.1:8002/docs) or use the host port set by `API_PORT` in `.env`.
