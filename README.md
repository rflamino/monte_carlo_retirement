# Retirement Monte Carlo Simulator

A Python Monte Carlo tool that projects portfolio longevity in retirement. It estimates the working months needed to hit a target success rate under stochastic returns, inflation, and tax rules.

Includes a **FastAPI backend** and **React frontend** for interactive simulation and charts, plus a CLI that writes logs and PNG plots.

## Features

* **Monte Carlo simulation** — Thousands of paths for market volatility and sequence-of-returns risk.
* **JSON configuration** — Scenarios are fully driven by config files (validated with Pydantic).
* **Dual-asset portfolio** — Equity (Inv1) + inflation-linked safer asset (Inv2), with rebalancing and tax on sales/gains.
* **Lognormal returns** — Arithmetic mean/vol in config; converted so \(E[\text{annual gross}] = 1 + \text{mean}\). Optional equity–inflation correlation across the full `[-1, 1]` range.
* **Monthly inflation accrual** — Price level compounds monthly (no full-year bump on partial years).
* **Age-based other income** — Pensions, Social Security, rent, etc. via `current_age` + `start_at_age`. Fixed terms are anchored to `start_at_age`, so a lease or annuity keeps its real-world end date when you defer retirement. Lump-sum inheritances are received at a given age (including during the working years) and invested after tax.
* **Success = funded spending** — A path succeeds if every retirement year’s expenses are covered by portfolio withdrawals and/or after-tax other income. Ending at \$0 is allowed when income alone covers spending.
* **Verified bracket search** — Brackets and bisects the transition, then checks every month in the statistically plausible target region and requires a sustained pass, so an isolated lucky probe cannot pull the recommended date earlier. Search and final runs use independent seed streams.
* **Web UI** — Form + JSON config editor, dark mode, field tip balloons, live SSE progress, trajectory bands with numbered timeline markers, final-balance histogram.
* **REST API** — FastAPI with Swagger at `/docs`.
* **CLI** — PNG plots and detailed logs.

## Prerequisites

* Python 3.13+
* [`uv`](https://docs.astral.sh/uv/) (recommended)
* Node.js 18+ and npm (frontend only)

## Project Structure

```
monte_carlo_retirement/
├── config.json            # Default scenario
├── pyproject.toml
├── tests/                 # Regression tests (pytest)
├── backend/
│   ├── main.py            # CLI entry point
│   ├── server.py          # FastAPI entry point
│   ├── config.py          # Pydantic models & validation
│   ├── simulation.py      # Core Monte Carlo engine
│   ├── results.py         # Result assembly & results JSON
│   ├── plotting.py        # Matplotlib (CLI)
│   ├── utils.py
│   └── constants.py
└── frontend/
    ├── package.json
    ├── vite.config.js     # Dev proxy → :8080
    └── src/
        ├── App.jsx
        ├── main.jsx
        ├── api.js
        ├── download.js    # Blob download helper
        ├── theme.js       # Light/dark theme
        └── components/
            ├── ConfigEditor.jsx
            ├── SummaryCard.jsx
            ├── TrajectoryChart.jsx
            ├── WithdrawalRateChart.jsx
            ├── SearchCurveChart.jsx
            ├── RuinHistogramChart.jsx
            ├── HistogramChart.jsx
            └── SimulationProgress.jsx
```

## Quick Start

### Option A: Web UI (backend + frontend)

```bash
# 1. Install Python dependencies
uv sync

# 2. Start the API server (port 8080)
uv run python backend/server.py

# 3. In a second terminal, install and start the frontend (port 3000)
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000**. The default config loads automatically—edit via the form (or JSON), then **Run Simulation**. Progress streams live during search and the final run.

### Option B: CLI only

```bash
uv run python backend/main.py
uv run python backend/main.py my_scenario.json
```

### Tests

```bash
uv sync --group dev
uv run pytest tests/ -v
```

## How the model works

### Timeline

1. **Accumulation** — `working_months` of contributions, returns, inflation, and tax.
2. **Retirement** — `retirement_years` of spending. Net portfolio withdrawal each month =
   \(\max(0,\ \text{expenses} - \text{after-tax other income})\).
   Any surplus after-tax income is invested in the portfolio.

**Retirement age** = `current_age + working_months / 12`.

### Success definition

A path is **successful** if every monthly retirement expense is funded (from the portfolio and/or other income). It may end with a \$0 balance if later income (e.g. a pension) covers expenses. Failure occurs on the first month where the after-tax liquidation value of the portfolio cannot provide the remaining cash need.

Reported success probability uses this flag (not “final balance > 0”).

### First-year withdrawal rate

Median over paths of  
`(first-year gross portfolio withdrawal) / (balance at retirement start)`,  
with each withdrawal inflation-adjusted back to retirement-date dollars. This is comparable to the Trinity/Bengen convention. Other income that offsets spending reduces this rate.

### Other income timing

**Monthly** streams (pensions, rent) begin at:

\[
\max(\text{retirement age},\ \texttt{start\_at\_age})
\]

Payments start on the first monthly payment date at or after that age. Indexed streams track the simulated monthly price level from T=0; non-indexed streams lock their nominal amount on the first payment date.

`duration_years` is a **fixed term anchored to `start_at_age`**, so payments stop at `start_at_age + duration_years` no matter when you retire. A 35-year lease from age 40 always ends at age 75: retiring at 59 collects 16 years of it, retiring at 65 collects 10, and a term that already expired during the working years pays nothing at all (and draws no timeline marker — the run logs a warning instead). Deferring retirement never extends a fixed-term stream.

**Lump-sum** streams (`kind: "lump_sum"`, e.g. an inheritance) are received at `start_at_age` even if that is still during the working phase. The after-tax amount is deposited into the portfolio (and in retirement it first offsets that month’s spending). Indexed lump sums grow with the price level until receipt; non-indexed lump sums pay the T=0 nominal. An age already in the past is ignored (put it in `initial_balance`).

**Breaking change:** `start_after_retirement_years` was replaced by `start_at_age`. Old configs must be updated (set `current_age` and each stream’s `start_at_age`).

### Search algorithm

1. Coarse bracket (stepping working months until target probability is met).
2. Bisection to locate the transition.
3. Month-by-month verification in a **narrow band** around that transition (about 12 months below the last miss, and not earlier than the latest *clear* miss). The noise margin is a 3-sigma binomial SE at the target rate — so a 99% target with 200 search sims uses ~2pp, not an ~11pp worst-case band that used to re-scan from month 0.
4. An earlier month is accepted only on a **sustained pass**: it and every later month in the verified band must clear the target. Taking the plain minimum over the band would accept a single probe that drew favourable noise, recommending a date the surrounding months contradict.
5. Final detailed run with `num_simulations_main` on an independent seed stream.

The selected working period is an **estimate**, not a mathematical guarantee. The search stops at the first month whose noisy estimate reaches the target, so the accepted month sits right at the acceptance boundary and the independent final run can land either side of it. Measured on the shipped config across six seeds, final-run success averaged 96.7% against a 97.0% target, with a per-seed spread of roughly ±1.3pp. Raise `num_simulations_search` (and `num_simulations_main`) to tighten both the bias and the spread.

-----

## API Endpoints

Interactive docs: `http://localhost:8080/docs`.

| Method | Path | Description |
| :----- | :--- | :---------- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/config/default` | Bundled `config.json` template |
| `POST` | `/api/validate` | Validate config without simulating |
| `POST` | `/api/simulate` | Full simulation → plot-ready JSON |
| `POST` | `/api/simulate/stream` | Same, with SSE progress then result |

### `POST /api/simulate` request body

```json
{
  "config": { /* same schema as config.json */ },
  "working_months_override": 180
}
```

* `config` — required.
* `working_months_override` — optional; skips search and runs with this many working months.

### Response

| Field | Content |
| :---- | :------ |
| `scenario` | Scenario nickname |
| `seed` | Actual RNG seed used (even when config `seed` was `null`) |
| `summary` | Estimated/overridden working months, **retirement age**, success probability, first-year real withdrawal rate, median balances, percentiles (P1–P99) |
| `trajectory` | Time-indexed nominal percentiles (P5–P95) and sample paths; partial working years use the exact retirement date |
| `trajectory_real` | Same structure in today’s purchasing power (÷ cumulative inflation) |
| `withdrawal_rate` | Real annual withdrawal-rate percentiles, observation counts, and total paths. Later years are conditional on paths that funded the complete year |
| `search_curve` | Search probes `{ points, target_probability, selected_working_months }` |
| `ruin_histogram` | `years_to_ruin` for paths that failed during retirement, plus `failure_count`, `pre_retirement_failures` (accumulation-phase failures, excluded from `years_to_ruin`), and `total_paths` |
| `histogram` | Aligned `final_balances`, `start_balances`, and `success_flags`; successful $0 outcomes remain in the cohort |
| `reference_lines` | `{ name, year }` markers (retirement start, income streams); years are from T=0 on the trajectory grid |

### SSE events (`/api/simulate/stream`)

| Event type | Content |
| :--------- | :------ |
| `phase` | `{ phase: "search" \| "final_sim", message }` |
| `search_iter` | `{ iteration, working_months, probability, target, sim_count }` |
| `search_complete` | `{ working_months, working_years, probability }` |
| `result` | `{ data: <full response> }` |
| `error` | `{ message }` |

-----

## Configuration Reference (`config.json`)

### 1. General scenario settings

| Key | Type | Description |
| :--- | :--- | :--- |
| `scenario` | String | Nickname for plots and logs. |
| `current_age` | Float | Age at T=0 (required). Used with income `start_at_age`. |
| `retirement_years` | Integer | Years of retirement to simulate. |
| `target_probability` | Float | Target success rate % (e.g. `97.0`). |

### 2. Current financials (T = 0)

| Key | Type | Description |
| :--- | :--- | :--- |
| `initial_balance` | Float | Portfolio value today. |
| `monthly_contribution` | Float | Monthly savings while working. |
| `contribution_growth_rate_annual` | Float | Annual growth of contributions (e.g. `0.04`). |
| `monthly_expenses` | Float | Retirement spending in today’s purchasing power. |

### 3. Investment allocation & returns

Asset 2 weight = `1 - allocation_inv1_pct`.

**Asset 1 (equities / risk)** — Lognormal. Config mean/vol are **arithmetic** annual; the engine converts so \(E[\text{gross}] = 1 + \text{mean}\).

| Key | Type | Description |
| :--- | :--- | :--- |
| `allocation_inv1_pct` | Float | Weight in Asset 1 (e.g. `0.60`). |
| `inv1_returns_mean` | Float | Expected annual arithmetic return. |
| `inv1_returns_volatility` | Float | Annual std. dev. (typical equities ~0.15; very low values understate risk). |

**Asset 2 (safer)** — Inflation × real premium (both lognormal, multiplied monthly).

| Key | Type | Description |
| :--- | :--- | :--- |
| `inv2_premium_over_inflation_mean` | Float | Expected real premium. |
| `inv2_premium_over_inflation_volatility` | Float | Premium volatility. |

### 4. Taxation

**Realized gains** (tax on sale / withdrawal of gains):

* `invX_use_realized_gains_tax_system`: `true`
* `invX_realized_gains_tax_rate`: rate on gains (e.g. `0.10`)

Average cost basis is preserved through losses, withdrawals, and rebalancing. Withdrawal capacity is evaluated after realized-gain tax, and rebalancing uses net sale proceeds.

**Annual tax on gains** (e.g. come-cotas style):

* `invX_use_realized_gains_tax_system`: `false`
* `invX_annual_tax_on_gains_rate`: annual rate on gains

Annual tax is calculated from monthly market profit/loss, excluding contributions, withdrawals, and internal rebalancing transfers. Tax periods follow absolute 12-month boundaries across accumulation and retirement; retirement does not reset the tax year. Any final partial period is settled at the simulation horizon.

### 5. Inflation

Accrues **monthly**. Retirement expenses and indexed income are priced from the simulated price level at the start of each month.

| Key | Type | Description |
| :--- | :--- | :--- |
| `inflation_rate_mean` | Float | Average annual inflation. |
| `inflation_rate_volatility` | Float | Inflation volatility. |
| `equity_inflation_correlation` | Float | Corr. of equity and inflation log-shocks (default `0.0`). |

### 6. Simulation technicals

| Key | Type | Description |
| :--- | :--- | :--- |
| `num_simulations_main` | Integer | Paths in the final run (e.g. 1000+; 10000+ for production). |
| `num_simulations_search` | Integer | Paths per search probe (bracket + bisection). Small values make the chosen months noisier vs the final run. |
| `starting_working_months_search` | Integer | Where the search starts (`0` = today). |
| `seed` | Integer `0`–`4294967295` / `null` | Reproducibility; `null` = random. Search and final use separate streams. Capped at 2^32−1, the largest seed numpy's legacy generator accepts. |
| `num_processes` | Integer / `null` | Parallel workers; `null` or `1` = sequential. One pool is created per run and reused across every search probe, so this is a real speedup (on an 8-core Windows box, 5 batches of 300 paths took 14.2s sequential, 8.7s at 2, 7.0s at 4, and 6.6s at 8). Don't exceed your physical core count. |

### 7. Other income streams

List of objects. Monthly example:

```json
{
  "name": "State Pension",
  "kind": "monthly",
  "monthly_amount_today": 4000.0,
  "start_at_age": 65.0,
  "duration_years": null,
  "inflation_indexed": true,
  "tax_rate": 0.275
}
```

Inheritance / lump-sum example:

```json
{
  "name": "Inheritance",
  "kind": "lump_sum",
  "lump_sum_today": 200000.0,
  "start_at_age": 70.0,
  "inflation_indexed": true,
  "tax_rate": 0.0
}
```

| Key | Type | Description |
| :--- | :--- | :--- |
| `name` | String | Label (charts, logs, reference markers). |
| `kind` | `"monthly"` / `"lump_sum"` | Recurring income vs one-time amount. Defaults to `"monthly"`. |
| `monthly_amount_today` | Float | Monthly amount in T=0 real terms (`kind: monthly`). |
| `lump_sum_today` | Float | One-time amount in T=0 real terms (`kind: lump_sum`). |
| `start_at_age` | Float | Age when the stream becomes eligible (lump sums: age received). |
| `duration_years` | Integer / `null` | Fixed term in years measured from `start_at_age`, so payments stop at `start_at_age + duration_years` regardless of the retirement date; `null` = indefinite. Ignored for lump sums. |
| `inflation_indexed` | Boolean | Monthly: `true` tracks inflation from T=0; `false` locks nominal at first payment. Lump sum: `true` inflates until receipt; `false` pays the T=0 nominal. |
| `tax_rate` | Float | Flat tax on this stream (`0`–`1`). |

-----

## Outputs

### CLI

* **Log:** `ret_proj_log_YYYYMMDD_HHMMSS.log`
* **Results JSON:** `ret_proj_[Scenario]_[Timestamp]_RESULTS.json` — full run envelope (`generated_at`, `seed`, `config`, summary, trajectories, histograms, search curve). Same shape as the web “Download results” file.
* **Histogram:** `ret_proj_[Scenario]_[Timestamp]_HIST.png`
* **Trajectories:** `ret_proj_[Scenario]_[Timestamp]_TRAJ.png`

### Web UI

* **Config editor** — Form sections with tips, Load/Save/Reset, Form ↔ JSON, dark mode toggle.
* **Summary card** — Working period, retirement age, success %, target, first-year withdrawal rate, median balances, percentiles.
* **Download results** — Saves a self-contained JSON envelope (config + seed + all chart data) matching the CLI `*_RESULTS.json` file.
* **Success vs working period** — Search curve of success probability by months saved (target + selected estimate).
* **Portfolio trajectories** — Percentile bands, median, sample paths; toggle **Nominal** vs **Real (today’s $)**; numbered reference markers.
* **Withdrawal rate over time** — Inflation-adjusted portfolio withdrawal as % of the balance at retirement start (Trinity/Bengen basis), with a **4% reference line**. Constant-real spending is flat; the series falls when pensions or other income begin.
* **Years to ruin** — Among failed paths, when (years into retirement) the portfolio could no longer fund spending.
* **Final balance histogram** — Outcome distribution with median line.
* **Live progress** — Search iterations and probability vs target.

## Notes & caveats

* Equity volatility in sample configs may be intentionally low for experimentation; raise toward ~15% for more realistic sequence risk.
* Spending is modeled as constant real `monthly_expenses` (no healthcare ramp or spending smile).
* **Expenses are real, contributions are nominal.** `monthly_expenses` is repriced every month by the simulated price level, while `monthly_contribution` grows only by `contribution_growth_rate_annual`. If that rate is below your inflation mean, contributions shrink in real terms — the shipped config's 4% growth against 6.2% mean inflation loses about 2% of purchasing power per year. Set `contribution_growth_rate_annual` to at least `inflation_rate_mean` to hold savings constant in today's dollars.
* Other-income tax is a flat rate, not progressive brackets. Surplus after-tax income (including inheritances) is invested at the target allocation.
* Prefer a larger `num_simulations_search` if the final-run success rate often undershoots the search result.
