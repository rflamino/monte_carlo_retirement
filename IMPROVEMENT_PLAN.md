# Monte Carlo Retirement Simulator — Code Review & Detailed Improvement Plan

> **Audit Date:** 2026-11-26  
> **Repository:** `monte_carlo_retirement`  
> **Scope:** Full-stack review of `backend/`, `frontend/`, `tests/`, configuration, tooling, and financial modeling engine.

---

## 1. Executive Summary & Current Baseline

### Verified Baseline Metrics
| Check | Current Result | Notes |
| :--- | :--- | :--- |
| **Backend Tests (`pytest`)** | **40 / 40 passed** (4.72s) | Strong math/accounting regression tests; gaps in API, CLI, plotting, and search edge cases. |
| **Python Linter (`ruff check`)** | **8 errors** | 7× `E402` in `backend/server.py`, 1× `E712` in `tests/test_simulation_correctness.py`. |
| **Frontend Build (`vite build`)** | **Passed** (4.79s) | Bundle warning: single `659.55 kB` JS chunk (`187.81 kB` gzip) with no code-splitting. |
| **Frontend Tests / Linting** | **None configured** | No ESLint, Prettier, Vitest, or TypeScript in `frontend/package.json`. |
| **Baseline Performance (`config.json`, 1 process, seed=42)** | **Search: 31.76s (26 probes)**<br>**Main (1,000 sims): 5.40s** | Pure-Python monthly inner loop (~54s CPU time for 10,000 paths as in `Reinaldo.json`). |

### Key Strengths Worth Preserving
The codebase already has a thoughtful financial foundation that should be protected during refactoring:
- **Exact lognormal parameterization** (`arithmetic_to_log_params`) ensuring $E[\text{annual gross}] = 1 + \text{mean}$, and exact multiplicative inflation × real-premium compounding for Asset 2.
- **Independent seed streams** (`np.random.SeedSequence.spawn(2)`) separating search from final simulation, combined with **common random numbers (CRN)** across working-month candidates.
- **Funded-spending success definition** properly allowing `$0` terminal balance when pension/other income covers remaining expenses.
- **Tax-aware rebalancing and average cost-basis tracking** preserving basis across unrealized losses, sales, and withdrawals, plus fixed-term income anchoring to `start_at_age`.
- **Clean UX core**: dual Form/JSON config editor, dark mode, live SSE search progress, self-contained JSON export, and interactive Recharts visualizations.

### Headline Findings
1. **Critical logic & performance bug in search Phase 3 (`backend/simulation.py:1638-1654`)**: The dense month-by-month verification sweep is **mathematically dead code** for moving `best` earlier — Phase 2's bisection invariant guarantees `probability_cache[best - 1] < target`, causing the sustained-pass backward walk to `break` on its very first iteration every single time while wasting 10–12 extra Monte Carlo batches (~40–50% of search runtime).
2. **Silent exception traceback loss**: All 9 `logger.error(..., exc_info=True)` calls across the backend silently drop stack traces because Loguru ignores standard-library `exc_info=True`.
3. **Subtle React theme race condition & UI bugs**: Charts call `getComputedStyle()` via `cssVar()` synchronously during render *before* `App.jsx`'s `useEffect` updates `data-theme`, leaving SVG chart colors stuck on the previous theme when toggling Light/Dark. `ConfigEditor.jsx` also gets permanently stuck on `"Loading configuration…"` if the backend is unavailable, and `App.css` references an undefined `--text-primary` variable.
4. **Vectorization opportunity (10×–50× speedup)**: Replacing the per-path pure-Python monthly loop and Windows `multiprocessing.Pool` IPC with a vectorized NumPy simulation kernel will cut 10,000-path runtime from tens of seconds to sub-second execution.
5. **Financial modeling gaps**: Annual (`come-cotas`) taxation lacks loss carryforward and triggers cross-asset realized-gains sales; mandatory monthly rebalancing creates excessive realized-gains tax drag; `SummaryCard` and `HistogramChart` only display nominal dollars (which severely distort purchasing power over 50+ years).

---

## 2. Prioritized Findings Matrix

| ID | Priority | Category | Location | Issue Summary | Impact / Effort |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **F-01** | **P0** | Correctness / Perf | `backend/simulation.py:1577-1654`<br>`tests/test_simulation_correctness.py:374-407` | Phase 3 search verification loop is mathematically dead code (always breaks at `best - 1`); wastes ~40–50% of search runtime; unit test masks it. | High / Low |
| **F-02** | **P0** | UX / Bug | `frontend/src/components/ConfigEditor.jsx:297-307,442-448` | Failed default config fetch leaves UI permanently stuck on `"Loading configuration…"` with no error or retry button. | High / Low |
| **F-03** | **P0** | UX / Bug | `frontend/src/App.jsx:51-53`<br>`frontend/src/components/*Chart.jsx` | Charts read `cssVar()` during render before `useEffect` sets `data-theme`, causing half-dark/half-light stale chart colors on theme toggle. | High / Low |
| **F-04** | **P1** | Observability | `backend/main.py:68`, `server.py:275`, `simulation.py:1293,1371,1374,1384,1406`, `plotting.py:199,474` | `logger.error(..., exc_info=True)` silently drops tracebacks in Loguru (verified empirically). | High / Low |
| **F-05** | **P1** | Reliability / Security | `backend/server.py:178-184,292-375,415-423` | Uncancellable SSE threads/pools on disconnect, zero concurrency limits, unbounded `num_simulations`/`retirement_years`/`num_processes`, invalid `CORS(* + credentials)`, `0.0.0.0` + `reload=True` default. | High / Medium |
| **F-06** | **P1** | Math / Stats | `backend/simulation.py:1455-1602`<br>`backend/config.py:114-128` | Small `num_simulations_search` cannot resolve high targets (e.g., 600 sims @ 99.9% forces 100.0% = 0 failures); normal SE approximation breaks near $p \to 1$. | High / Medium |
| **F-07** | **P1** | Financial Model | `backend/simulation.py:564-653` | Annual (`come-cotas`) tax has no loss carryforward (taxes recovery gains) and sells realized-tax assets pro-rata to pay another asset's annual tax. | High / Medium |
| **F-08** | **P1** | UX / Bug | `frontend/src/App.css:1123,1164`<br>`TrajectoryChart.jsx:54,211`<br>`HistogramChart.jsx:54,134-137` | Undefined `--text-primary` CSS var; `$0M` repeated Y-axis ticks for portfolios `< $1M`; raw float tooltips (`Year 1.0833333333333333`); duplicate categorical bin labels break histogram median `ReferenceLine`. | High / Low |
| **F-09** | **P1** | Docs / Bug | `backend/config.py:53-56`<br>`frontend/src/components/ConfigEditor.jsx:887` | `duration_years` docstring & UI tooltip still describe old retirement-anchored behavior instead of `start_at_age`-anchored fixed terms. | Medium / Low |
| **F-10** | **P1** | Performance | `backend/simulation.py:679-1418` | Pure-Python path loop + Windows `multiprocessing.Pool` IPC + duplicate `DataFrame(real_trajectories_raw).transpose()` calls. Vectorization yields 10×–50× speedup. | Very High / High |
| **F-11** | **P1** | API / Schema | `backend/server.py:120-124,248-288`<br>`backend/config.py:70-156` | `SimulationRequest.config` typed as `Dict[str, Any]` breaks OpenAPI docs and flattens 422 errors; `extra="ignore"` hides config typos; warnings only go to backend logs; `/api/validate` unused by frontend. | High / Medium |
| **F-12** | **P2** | UX / Financial Clarity | `frontend/src/components/SummaryCard.jsx`<br>`frontend/src/components/HistogramChart.jsx` | Summary card and final-balance histogram show only nominal dollars (misleading over 50+ yr inflation horizons) and lack Real (today's $) mode. | High / Low |
| **F-13** | **P2** | Edge Cases | `backend/simulation.py:728-750,937-946,1161-1184`<br>`backend/results.py:53,109,144-154,167,223`<br>`backend/utils.py:9-11,30` | T=0 lump-sum discontinuity (`working_months=0` vs `1`); final-tax failure WR inconsistency; timestamp seed collision & legacy `MAX_SEED` cap; out-of-horizon markers; `int(k*100)` truncation; `27.5%` logged as `28%`. | Medium / Low |
| **F-14** | **P2** | Architecture | `backend/simulation.py`, `server.py`, `main.py`, `plotting.py`<br>`frontend/src/components/ConfigEditor.jsx` | 1,661-line `simulation.py` & 1,042-line `ConfigEditor.jsx` monoliths; bare sibling imports break `python -m` / `uvicorn backend.server:app`; 3× duplicated orchestration; non-thread-safe `pyplot` calls; relative `server.log` clutter. | High / Medium |
| **F-15** | **P2** | UX / A11y | `frontend/src/components/ConfigEditor.jsx`<br>`frontend/src/App.jsx`, `api.js` | Form editing friction (`v ?? 0` on clear, `PercentInput` rounding every keystroke, `min=0` blocks negative returns); missing `htmlFor`/`id`; index keys on dynamic stream list; no `localStorage` draft save; no Abort/Cancel; no Error Boundary; SSE `\r\n\r\n` fragility. | Medium / Medium |
| **F-16** | **P2** | Testing / DevOps | `tests/`, `pyproject.toml`, `.gitignore`, `run.bat`, `frontend/` | 8 Ruff errors; zero API/CLI/plotting/frontend test coverage; no CI/CD; `.gitignore:86` trailing space/case typo; `vite build` 659 kB chunk warning; Windows-only launcher. | High / Medium |
| **F-17** | **P3** | Financial Features | Full Stack | Rebalancing frequency & cash-flow rebalancing, dynamic withdrawal guardrails (Guyton-Klinger / VPW), spending smile & one-time expenses, glidepaths, configurable currency (`$`, `R$`, `€`), scenario comparison, sensitivity grid, load saved results JSON. | Very High / High |

---

## 3. Detailed Technical Review & Improvement Specifications

### Pillar 1: Critical Correctness Bugs & Silent Failures (P0 / P1)

#### 1.1 Fix Dead-Code Phase 3 Search Verification (`F-01`)
**Location:** `backend/simulation.py:1577-1654`, `tests/test_simulation_correctness.py:374-407`

**Root Cause Analysis:**
In Phase 2 (`lines 1578-1588`), bisection maintains the strict loop invariant `prob[lo] < target` and `prob[hi] >= target` with `best == hi`. When `while hi - lo > 1` terminates, **`lo == best - 1`** and `probability_cache[best - 1] < target_probability_pct` is mathematically guaranteed.
Phase 3 then tests every month in `range(verification_start, best + 1)` (skipping cached entries), and runs:
```python
earliest = best
month = best - 1
while month >= verification_start:
    probability = probability_cache.get(month)
    if probability is None or probability < target_probability_pct:
        break
    earliest = month
    month -= 1
```
Because `probability_cache[best - 1]` is **always** `< target_probability_pct`, this loop breaks on its first iteration in 100% of runs. In our baseline run on `config.json`, Phase 3 wasted ~12 of the 26 search probes without being mathematically capable of changing `best`.
Furthermore, `test_search_accepts_sustained_earlier_pass` (`tests/test_simulation_correctness.py:374-407`) uses a monotone step at month 20 (`working_months >= 20`), so Phase 2 bisection *already* landed on 20 — the test comment (`# Bisect lands on 24`) is incorrect and masked the dead code.

**Action Plan:**
1. Clarify the exact statistical property the search should enforce:
   - **Backward check (avoiding local dip trapping bisection too high):** Only needed if bisection *actually* bounced off an isolated local dip (e.g., month 23 dipped below target while months 20, 21, 22 passed). In that case, a *contiguous run of `k` passes* (e.g., `k=3` consecutive months) or a *windowed pass rate* would be required — not "every month up to `best`" (which by construction includes the dip at `best - 1`!).
   - **Forward check (preventing isolated lucky hits from pulling `best` too early — the actual risk in practice!):** If bisection lands on `best` due to lucky noise, months `best + 1 .. best + k` might fall below target! Checking a small forward confirmation window (e.g., `best + 1, best + 2` — or re-evaluating `best` with higher sample size / Wilson lower confidence bound) directly guards against optimistic estimates.
2. **Adaptive two-stage search:** Use coarse `num_simulations_search` during bracket/bisection to locate `[lo, hi]`, then refine the narrow `[best - pad, best + pad]` neighborhood with a larger sample (or progressive doubling) and a **Wilson score interval** check so the reported estimate closely tracks the final run.
3. Rewrite `test_search_accepts_sustained_earlier_pass` with a genuine non-monotone dip (e.g., passes at 18–22, single-month dip at 23, passes at 24+) and add a test verifying probe count efficiency (no wasted full-band sweeps when monotonicity holds).

---

#### 1.2 Search Sample-Size Resolution & Binomial Uncertainty (`F-06`)
**Location:** `backend/simulation.py:1596-1602`, `backend/config.py:114-128`

**Problem:**
- Observed directly in `server.log` using `Reinaldo.json` (`num_simulations_search = 600`, `target_probability = 99.9%`): 599/600 = `99.83%` fails, forcing `600/600 = 100.00%` (zero failures allowed). One outlier tail path forces extra years of work.
- `p_tgt = min(0.99, max(0.01, target_probability_pct / 100.0))` clips targets above 99% and applies a Wald normal approximation that is inaccurate near 0% and 100%.

**Action Plan:**
- Compute minimum recommended resolution: when `(100 - target_probability) / 100 < 1 / num_simulations_search` (or expected failures `< 5`), emit a structured config warning (`"With 600 search sims, a 99.9% target effectively requires 100% (0 failures). Increase num_simulations_search to ≥ 2,000–5,000 for accurate tail targeting."`).
- Replace the Wald `3 * sqrt(p(1-p)/n)` margin with a **Wilson score confidence interval** (works cleanly across `[0, 1]`, including `99.9%` and `100%`).
- Once simulation is vectorized (Pillar 2), default `num_simulations_search` can safely increase from `300` to `1,000–2,000` with faster runtime than today.

---

#### 1.3 Fix Loguru Silent Traceback Loss (`F-04`)
**Location:**
- `backend/main.py:68`
- `backend/server.py:275`
- `backend/simulation.py:1293, 1371, 1374, 1384, 1406`
- `backend/plotting.py:199, 474`

**Problem:** Verified via runtime test that `logger.error("...", exc_info=True)` in Loguru outputs only the message string and silently discards the stack trace.

**Action Plan:**
- Replace every `logger.error(f"...", exc_info=True)` with `logger.exception(f"...")` (or `logger.opt(exception=True).error(...)`).
- Add a Ruff/pytest regression check ensuring `exc_info=` is never passed to Loguru.

---

#### 1.4 Financial Accounting & Edge-Case Fixes (`F-07`, `F-09`, `F-13`)
1. **Annual (`come-cotas`) Tax Model (`backend/simulation.py:564-653`):**
   - **Add per-asset tax-loss carryforward (high-water mark):** Maintain `loss_carryforward_inv1` / `loss_carryforward_inv2` across tax periods. If `gain_invX < 0`, add `-gain_invX` to carryforward; if `gain_invX > 0`, offset carryforward first before computing `tax_due_invX`. Make carryforward configurable (`annual_tax_loss_carryforward: bool = True`) to preserve backward compatibility if needed.
   - **Deduct annual tax from the taxed asset first:** Deduct `tax_due_inv1` directly from `balance_inv1` and `tax_due_inv2` directly from `balance_inv2` (matching real `come-cotas` share redemption), falling back to the other asset *only* if the taxed asset has insufficient balance — avoiding spurious realized-gains tax on the other asset.
   - **Final partial tax-year failure (`backend/simulation.py:1161-1184`):** If `tax_failed` occurs when settling the final partial period, set `withdrawal_rate_trajectory[-1] = float("nan")` (matching mid-year failure semantics on line 1136).
2. **T=0 Lump-Sum Consistency (`backend/simulation.py:728-750, 937-946`):**
   - Document and align behavior when `start_at_age == current_age` (`event_month == 0`) for `working_months == 0` vs `working_months >= 1`, so `yearly_trajectory[0]` and `Start Balance` behave predictably and without a discontinuity at `working_months = 0`.
3. **Seed Generation & Removing `MAX_SEED` Legacy Cap (`backend/utils.py:9-11`, `backend/simulation.py:1357-1361`, `backend/constants.py:5-7`):**
   - Replace SHA-256 of timestamp (`_generate_seed_from_timestamp`) with `secrets.randbelow(MAX_SEED + 1)` (eliminating same-millisecond seed collisions on Windows and off-by-one modulo `2**32 - 1`).
   - Replace `trajectory_df.sample(..., random_state=self.main_seed)` with `np.random.default_rng(self.main_seed).choice(...)` to remove the dependency on NumPy's legacy `RandomState`.
4. **Results Assembly Cleanups (`backend/results.py`):**
   - Filter or warn on `reference_lines` whose `year > total_horizon_years` (e.g., an inheritance at age 95 when simulation ends at age 90).
   - Replace `int(col * 100)` / `int(k * 100)` (`lines 53, 109, 167`) with `round(k * 100)` to prevent floating-point truncation bugs (e.g., `int(0.29 * 100) == 28`).
   - Replace `summary_df["Success"]` on `line 223` with `successful_mask` (already computed defensively on line 94).
   - Store `months_to_ruin` or round `years_to_ruin` to 3 decimals (`line 191`) instead of 1 decimal.
5. **Logging & Tooltip Accuracy (`F-09`, `F-13`):**
   - Update `OtherIncomeStreamConfig.duration_years` docstring (`backend/config.py:53-56`) and UI tooltip (`frontend/src/components/ConfigEditor.jsx:887`) to accurately state that fixed terms are anchored to `start_at_age` (ending at `start_at_age + duration_years`).
   - Change `tax_rate * 100:.0f%` to `:.1f%` (or `:g%`) in `backend/utils.py:30` and `backend/plotting.py:100,104` so `27.5%` does not print as `28%`.

---

### Pillar 2: Performance Engineering (10×–50× Speedup) (`F-10`)

#### 2.1 Vectorized NumPy Simulation Engine
**Current Bottleneck:**
`_run_single_simulation_path` executes a pure-Python loop over 600–900 months for each path sequentially inside worker processes. Running 10,000 paths requires ~6–9 million Python loop iterations, heavy dict/list allocations, pickle serialization over IPC pipes, and repeated Pandas DataFrame transposes.

**Target Design:**
Implement a vectorized batch engine (`simulate_batch_vectorized`) operating on contiguous 1D `float64` / `bool` NumPy arrays of shape `(N,)` across all `N` paths simultaneously:
- Pre-generate correlated shocks in chunks or shape `(total_months, N, 3)` (or step month-by-month with `rng.standard_normal((N, 3))` in chunks of 12 months to keep peak memory under ~10 MB even at `N = 50,000`!).
  - *CRN compatibility note:* To preserve exact path-seed determinism (and identical results for any given path `i` across `working_months`), either generate path-indexed shocks in blocks `(chunk_paths, total_months, 3)` per fixed block of e.g. `B = 1024` paths (using per-block `SeedSequence` children), OR initialize vectorized Philox/PCG64 streams so `N` paths remain chunk-independent and reproducible!
- Vectorize `_deposit_cash`, `_calculate_withdrawal_and_update`, `_rebalance_portfolio`, and `_apply_annual_gain_taxes` with branchless `np.where` / `np.maximum` / `np.minimum` operations.
- Store yearly trajectories directly in preallocated `(N, n_points)` `float64` arrays (and `(N, retirement_years)` for withdrawal rates) instead of Python lists of dicts.
- Compute quantiles directly via `np.quantile(traj_arr, percentiles, axis=0)` and `np.nanquantile(wr_arr, ...)` — completely removing Pandas DataFrame construction/transpose overhead (including the duplicate `pd.DataFrame(real_trajectories_raw).transpose()` bug on `backend/simulation.py:1364` and `1378`).
- **Expected Result:** `1,000` paths in **~20–50 ms** (down from 5.40s -> **>100× speedup**); `10,000` paths in **~200–400 ms** on a single core (eliminating Windows `multiprocessing.Pool` startup overhead altogether, while still optionally supporting chunked parallelism for `N >= 50,000`).
- **Verification:** Run equivalence tests asserting vectorized outputs match the reference scalar implementation within `rtol=1e-10` on deterministic and stochastic paths before deprecating the scalar path loop.

#### 2.2 Frontend Rendering & Bundle Performance
- Wrap `buildChartData`, `binData`, `binRuinYears`, and `prepareReferenceMarkers` in `useMemo` so theme switches and parent updates don't re-sort 10,000-element arrays on every render.
- Add `build.rollupOptions.output.manualChunks` in `frontend/vite.config.js` to split `recharts` + `d3-*` and `react`/`react-dom` into separate cacheable vendor chunks, eliminating the `> 500 kB` Vite build warning.

---

### Pillar 3: Backend Architecture, API Design, Reliability & Security (`F-05`, `F-11`, `F-14`)

#### 3.1 Package Structure & Module Decomposition
Split the 1,661-line `backend/simulation.py` and clean up bare imports so the project runs cleanly as a proper Python package (`uvicorn backend.server:app`, `python -m backend.main`, and `pytest`):

```text
backend/
├── __init__.py
├── constants.py
├── schemas/
│   ├── config.py        # Config, OtherIncomeStreamConfig, structured warnings
│   └── responses.py     # SimulationRequest, SimulationResponse, SSE event schemas
├── engine/
│   ├── returns.py       # arithmetic_to_log_params, correlated shock generation
│   ├── income.py        # stream_* scheduling & cashflow window helpers
│   ├── tax.py           # realized gains, annual tax + loss carryforward, rebalancing
│   ├── simulator.py     # vectorized batch simulation engine
│   └── search.py        # adaptive bracket/bisection + Wilson verification search
├── services/
│   └── runner.py        # unified orchestration (search -> final -> results) used by CLI & API
├── results.py           # JSON result & envelope assembly
├── plotting.py          # OO Matplotlib charts (CLI)
├── server.py            # FastAPI routes, SSE lifecycle, concurrency & cancellation
├── main.py              # argparse/typer CLI entry point
└── utils.py             # CSPRNG seed helper, structured logging helpers
```

- Fix all 7 Ruff `E402` import-order issues in `backend/server.py`.
- Rename `Config.Nickname` -> `Config.scenario` (keeping a deprecated property alias `Nickname` if external callers expect it) to remove awkward `by_alias` toggling everywhere.
- Consolidate duplicated summary calculations (`backend/main.py:126-147` vs `backend/results.py:89-103`) and 3× duplicated simulation orchestration (`main.py`, `/api/simulate`, `/api/simulate/stream`) into `backend/services/runner.py`.

#### 3.2 API Contracts, Validation & Structured Warnings (`F-11`)
- **Type `SimulationRequest.config: Config` directly** (`backend/server.py:121`):
  - Eliminates boilerplate `try: Config(**body.config)` in 3 endpoints.
  - Restores full Pydantic schema documentation in Swagger `/docs`.
  - Returns standard FastAPI structured field-level `422` validation details so the frontend can highlight exact offending inputs.
- **Strict config validation & DoS bounds (`backend/config.py`):**
  - Set `extra="forbid"` on `Config` and `OtherIncomeStreamConfig` so misspelled JSON keys fail loudly instead of being silently ignored.
  - Add sane upper bounds (`retirement_years: le=100`, `num_simulations_main: le=100_000`, `num_simulations_search: le=50_000`, `starting_working_months_search: le=720`, `num_processes: le=max(1, os.cpu_count() or 1)` or clamp internally with a warning).
  - Add `@model_validator` cross-field checks (e.g., `kind == "lump_sum"` warns/errors if `lump_sum_today == 0` while `monthly_amount_today > 0`; warn if `current_age + retirement_years > 120`).
- **Surface model warnings to API/UI:**
  - Add a `collect_config_warnings(config, working_months=None) -> List[str]` function returning actionable warnings for:
    1. Low equity volatility (`< 5%`, noting `config.json` currently uses `2%`).
    2. High inflation volatility (`> 5%`).
    3. `contribution_growth_rate_annual < inflation_rate_mean` (real contribution erosion).
    4. Search sample resolution too coarse for `target_probability`.
    5. Fixed-term income streams expiring before retirement or lump sums in the past / past simulation horizon.
  - Return `warnings` in `POST /api/validate` AND in `SimulationResponse` so the Web UI displays a non-blocking amber warning banner.

#### 3.3 Concurrency, Cancellation, Security & Deployment (`F-05`)
- **Fix SSE async lifecycle (`backend/server.py:292-375`):**
  - Replace deprecated `asyncio.get_event_loop()` with `asyncio.get_running_loop()`.
  - Pass a `threading.Event` `cancel_event` into `find_minimum_working_months` and `run_monte_carlo_simulations`.
  - Monitor `await request.is_disconnected()` (and `asyncio.CancelledError` inside `event_generator`'s `finally:` block) to immediately set `cancel_event.set()` and terminate worker pools when a user cancels or closes the tab.
  - Guard `_emit` against closed event loops (`if loop.is_closed(): return`).
  - Add an `asyncio.Semaphore` (e.g., `MAX_CONCURRENT_SIMULATIONS = 2`, env-configurable) so concurrent requests cannot spawn unbounded worker processes and exhaust RAM/CPU.
- **Fix CORS & Network Exposure (`backend/server.py:178-184, 415-423`):**
  - Replace `allow_origins=["*"]` + `allow_credentials=True` with explicit `CORS_ORIGINS` env var defaulting to `["http://localhost:3000", "http://127.0.0.1:3000"]` and `allow_credentials=False` (no cookies/auth used).
  - Default `uvicorn.run` host to `127.0.0.1` (overridable via `HOST` env var), `PORT=8080`, and `RELOAD=false` unless `RELOAD=true` / dev mode.
  - Optionally mount `frontend/dist` with `StaticFiles` when present (`SERVE_STATIC=true`), enabling single-process local deployment without needing Vite dev server.
- **Fix Log File Path Clutter:**
  - Write server logs to a dedicated configurable `LOG_DIR` (e.g. `logs/server.log`, gitignored) or disable file logging when `TESTING=1`, preventing `server.log` and `backend/server.log` from accumulating in repo root and during `pytest` runs.

#### 3.4 CLI & Matplotlib Plotting Improvements (`backend/main.py`, `backend/plotting.py`)
- Replace `sys.argv[1]` in `backend/main.py` with `argparse` supporting:
  - `config` positional argument (default `config.json`)
  - `--working-months INT` (skip search)
  - `--seed INT`
  - `--sims INT` / `--search-sims INT`
  - `--output-dir PATH` (default `./outputs` so runs don't clutter repo root)
  - `--no-plots` / `--json-only`
  - Non-zero exit codes (`sys.exit(1)`) on config errors or unachievable target probability (currently `return` exits with status `0`!).
- Refactor `backend/plotting.py`:
  - Switch from global `plt.*` state to thread-safe OO API (`fig, ax = plt.subplots(...)`).
  - Replace 20 overlapping individual `ax.text()` boxes (`lines 123-166`) with a single well-aligned summary side panel or `anchored_box`.
  - Use dynamic axis scaling (`$k` vs `$M`) and adaptive histogram binning (`bins="auto"` or Freedman-Diaconis capped at 80) instead of hardcoded `bins=100` in millions.
  - Optionally generate real-dollar trajectory, withdrawal-rate, search-curve, and years-to-ruin PNGs for full CLI/Web parity.

---

### Pillar 4: Frontend Architecture, Bug Fixes, UX & Accessibility (`F-02`, `F-03`, `F-08`, `F-12`, `F-15`)

#### 4.1 Fix Immediate Frontend Bugs
1. **Theme Toggle Chart Sync (`F-03`):**
   - Stop calling `getComputedStyle()` (`cssVar()`) inside React render functions.
   - Define a deterministic `CHART_PALETTES = { light: { ... }, dark: { ... } }` object in `frontend/src/theme.js` (keeping CSS tokens and chart tokens in sync), AND/OR call `applyTheme(next)` inside `useLayoutEffect` / synchronously inside `toggleTheme`. Charts will immediately re-render with 100% consistent colors on the first frame.
2. **Default Config Load Error Recovery (`F-02`):**
   - In `ConfigEditor.jsx:442-448`, track explicit `loadStatus: 'loading' | 'ready' | 'error'`. When `loadStatus === 'error'`, render the error message, a **Retry** button, and a **Load JSON File** / **Switch to JSON** fallback instead of hanging forever on `"Loading configuration…"`.
3. **Undefined CSS Variable (`F-08`):**
   - Replace `var(--text-primary)` with `var(--text)` in `frontend/src/App.css:1123` and `1164`.
4. **Smart Formatting & Chart Precision (`F-08`):**
   - Create a shared `frontend/src/format.js` utility:
     - `formatCurrencyShort(val, symbol = '$')`: renders `$0`, `$250k`, `$1.2M`, `$15M` adaptively — eliminating repeated `$0M` Y-axis ticks for sub-$1M and real-dollar portfolios (`TrajectoryChart.jsx:211`).
     - `formatYear(y)`: formats `1.0833333333333333` cleanly as `Year 1.1 (1 yr 1 mo)` instead of raw 16-digit floats in `TrajectoryChart.jsx:54` and `WithdrawalRateChart.jsx:64`.
   - Fix `HistogramChart.jsx:134-137` median `ReferenceLine`: switch from duplicate-prone string `label` categories to unique bin keys (or numeric `mid` X-axis with explicit bin width) so two narrow bins rounding to the same `$0.2M` label never collide.
   - Deduplicate `REF_LINE_COLORS_*`, `RefMarkerLabel`, and `prepareReferenceMarkers` into `frontend/src/components/chartHelpers.js`, with collision-aware horizontal proximity lane stacking (only bump `lane` when two markers are within `Δx < 4%` of chart span) applied to both `TrajectoryChart` and `WithdrawalRateChart`.

#### 4.2 Refactor `ConfigEditor.jsx` & Upgrade Form UX (`F-14`, `F-15`)
- Split the 1,042-line `ConfigEditor.jsx` into focused modules:
  - `components/config/TipBalloon.jsx`
  - `components/config/FormControls.jsx` (`Field`, `NumberInput`, `PercentInput`, `MoneyInput`, `Toggle`, `Section`)
  - `components/config/IncomeStreamsSection.jsx`
  - `components/config/ConfigEditor.jsx` (orchestration, toolbar, JSON mode)
- **Fix Input Editing Ergonomics:**
  - Keep a local string draft state in `NumberInput` / `PercentInput` / `MoneyInput` while focused, committing parsed numeric values on valid input or blur — fixes clearing-jumps-to-`0` (`v ?? 0`), preserves precision > 2 decimals in `PercentInput`, and prevents cursor jumps.
  - Allow negative expected returns & inflation in `PercentInput` (`min={-99.9}` for return/premium/inflation means; keep `min={0}` for volatility, allocation, tax rates).
  - Add `max={4294967295}` on Seed input and integer validation on `retirement_years`, `num_simulations_*`, `workingMonths`.
- **Integrate `POST /api/validate` & Surface Warnings:**
  - Debounce-call `/api/validate` (or validate before submit) to show inline field-level errors and non-blocking amber modeling warnings (e.g., low equity volatility, contribution erosion, coarse search sims).
- **Resilience & State Polish:**
  - Persist the active config draft in `localStorage` (with a clear "Reset to default" button).
  - Assign a stable client-side `_id` (`crypto.randomUUID()`) to each income stream item (stripping `_id` before API submission/export) instead of using array index `key={i}`.
  - Clear `flash()` timer with a `useRef` + `useEffect` cleanup.
  - Add **Cancel Simulation** button backed by `AbortController` passed through `runSimulationStream` (`api.js`), and harden SSE frame splitting with `buffer.split(/\r?\n\r?\n/)`.
  - Add a top-level React `ErrorBoundary` around the results pane so a malformed JSON or chart edge case degrades gracefully.
  - Display simulation errors prominently inside `<main className="content">` (with a dismiss button) rather than tucked at the bottom of the narrow sidebar.
  - Fix `downloadResultsJson` (`App.jsx:14-38`): align `generated_at` to standard UTC ISO-8601 (`new Date().toISOString()`) matching backend `make_results_envelope`, and persist the backend-canonicalized config (returned or validated) so defaulted fields are not missing.

#### 4.3 Real Purchasing Power Parity & Accessibility (`F-12`, `F-15`)
- **Real-dollar parity in `SummaryCard` & `HistogramChart`:**
  - Include `median_start_balance_real`, `median_final_balance_successful_real`, `final_balance_percentiles_real`, and `histogram.final_balances_real` in `assemble_simulation_result` (trivial: divide each path's start balance by `Inflation At Retirement` and final balance by its terminal cumulative inflation!).
  - Add a **Nominal / Real (today's $)** toggle to `HistogramChart` and a **Nominal / Real** toggle (or paired values) in `SummaryCard` — also balancing `.metrics-grid` into a clean 3×3 layout with Seed & Real Median balances.
- **Accessibility (WCAG 2.1 AA):**
  - Generate an input `id` via `useId()` inside `Field` and wire `<label htmlFor={id}>` to the inner `<input>` so labels are clickable and announced by screen readers.
  - Add `aria-expanded` and `aria-controls` on accordion `Section` headers (`ConfigEditor.jsx:268`).
  - Add `aria-live="polite"` on `SimulationProgress` status announcements and `role="alert"` on error banners.

---

### Pillar 5: Financial Modeling & Product Capabilities Roadmap (`F-17`)

Once core correctness and vectorized performance are in place, the following domain upgrades will elevate this from a solid prototype to an institutional-grade personal retirement planning simulator:

1. **Tax-Smart Rebalancing & Configurable Rebalancing Policy:**
   - Add `rebalancing_frequency: Literal["monthly", "quarterly", "annual", "threshold", "none"]` and `rebalancing_threshold_pct: float = 0.05`.
   - Add `cashflow_rebalancing: bool = True`: direct accumulation contributions (and lump sums) preferentially toward the underweight asset, and draw retirement withdrawals preferentially from the overweight asset — dramatically reducing unnecessary realized capital gains tax drag.
2. **Dynamic Withdrawal Strategies:**
   - Support selectable withdrawal rules beyond constant-real Bengen spending:
     - `constant_real` (current default)
     - `guardrails` (Guyton-Klinger: adjust spending ±10% when current withdrawal rate breaches upper/lower guardrails, with optional floor)
     - `percentage_with_floor_ceiling` (e.g., 4% of current portfolio bounded between `$8k` and `$14k` real/mo)
   - Track and report **spending cut frequency & average spending fulfilled %** alongside portfolio survival.
3. **Flexible Cash-Flow & Expense Modeling:**
   - Generalize `other_income_streams` (or add `planned_expenses`) to support:
     - **One-time expenses** (home purchase, wedding, long-term care event) and **recurring expense phases** (e.g., "Go-Go / Slow-Go / No-Go" spending smile, mortgage payoff at age 58, healthcare ramp after age 75).
     - **Contribution phase changes** (e.g., sabbaticals, Coast FIRE / part-time work before full retirement).
   - Configurable **cash-flow timing** (`withdrawal_timing: Literal["start_of_month", "end_of_month"]`).
4. **Portfolio & Market Realism:**
   - **Glidepath / Bond Tent**: Allow `allocation_inv1_pct` to transition linearly across age milestones (e.g., 80% equity until age 55 -> 50% at retirement -> 60% by age 75) to evaluate sequence-of-returns protection.
   - **Correlated multi-asset / fat-tailed returns**: Add `inv1_inv2_correlation`, optional **Student-t** shock degrees-of-freedom (`return_tail_df`) for realistic market crash tails, and an optional **Historical Block Bootstrap** mode (sampling actual historical market/inflation blocks).
5. **Interactive Decision-Support UX:**
   - **Configurable Currency & Locale** (`currency_code: "USD" | "BRL" | "EUR" | "GBP"`, formatting `$` / `R$` / `€` / `£` consistently across UI, logs, and CLI plots).
   - **Import Results JSON**: Allow dragging/loading any saved `*_RESULTS.json` file back into the dashboard to inspect charts without re-running.
   - **Side-by-Side Scenario Comparison**: Pin a baseline run and overlay a modified run (e.g., 60/40 vs 80/20, or +$1k/mo savings) showing delta in required working months, retirement age, SWR, and median real legacy.
   - **2D Sensitivity Analysis Table / Heatmap**: Instant (thanks to vectorization!) grid showing success probability across `Working Years × Monthly Expenses` or `Allocation × Monthly Expenses`.
   - **Richer Tail-Risk Metrics**: Shortfall severity (% of retirement years unfunded on failed paths), worst-case minimum real balance, and cumulative lifetime taxes paid (capital gains + annual + income tax).

---

### Pillar 6: Testing, Quality Assurance & DevOps (`F-16`)

#### 6.1 Backend Test Suite Expansion
Add targeted test modules under `tests/`:
- `tests/test_api.py`: Full `TestClient` coverage for `GET /api/health`, `GET /api/config/default`, `POST /api/validate` (valid, invalid 422 field errors, warnings), `POST /api/simulate` (search mode, override mode, unachievable target 400), and `POST /api/simulate/stream` (phase/iter/result/error SSE events, disconnect cancellation).
- `tests/test_cli.py`: CLI argument parsing, exit codes on failure, output files generated in `tmp_path` (`--output-dir`).
- `tests/test_plotting.py`: Smoke tests verifying histogram & trajectory PNG generation (normal, zero successful paths, partial working years, lump sums) without exceptions or open figure leaks.
- `tests/test_edge_cases.py`:
  - `allocation_inv1_pct` at `0.0` and `1.0`
  - `monthly_expenses == 0.0`
  - `realized_gains_tax_rate == 1.0` and `annual_tax_on_gains_rate == 1.0`
  - Annual tax loss carryforward & per-asset deduction
  - Non-indexed monthly stream locking nominal value at `start_at_age` vs `retirement_age`
  - `equity_inflation_correlation = -0.5` and `+0.5` empirical correlation check
  - `num_simulations_main = 1`
  - Vectorized engine vs reference scalar engine numerical equivalence (`rtol=1e-10`)
- Add `pytest-cov` to `[dependency-groups].dev` and target **≥ 85% line coverage** on `backend/`.

#### 6.2 Frontend Testing & Static Quality
- Add `vitest`, `@testing-library/react`, `@testing-library/jest-dom`, `jsdom`, `eslint`, and `prettier` to `frontend/package.json`.
- Write unit tests for:
  - `format.js` (`formatCurrencyShort`, `formatYear`)
  - `HistogramChart` `binData` & `RuinHistogramChart` `binRuinYears` (including single-value, zero-value, and 10,000-path inputs)
  - `api.js` SSE stream parser (chunk boundaries, `\r\n\r\n`, malformed JSON, missing terminal event, `AbortError`)
  - `ConfigEditor` (load failure + retry UI, Form ↔ JSON sync, add/remove streams, validation errors)
- Consider progressive TypeScript migration (starting with `api.js`, `theme.js`, `format.js`, and shared API response types generated from FastAPI's OpenAPI schema via `openapi-typescript`).

#### 6.3 Tooling, Repo Hygiene & CI/CD
- **Fix `.gitignore`:**
  - Fix line 86 trailing space & case (`reinaldo.json ` -> `Reinaldo.json` and `reinaldo.json`).
  - Add `logs/` and `outputs/` directories.
  - Delete untracked stale logs (`server.log`, `backend/server.log`) once logging writes to `logs/`.
- **Configure Linters & Type Checking in `pyproject.toml`:**
  - Add `[tool.ruff]` (`line-length = 100`, `select = ["E", "F", "I", "W", "B", "UP"]`) and fix all 8 current Ruff errors.
  - Add `mypy` or `pyright` to dev dependencies and enforce clean typing across `backend/`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):**
  - Backend job: `uv sync --group dev` -> `ruff check` -> `pytest --cov=backend`.
  - Frontend job: `npm ci` -> `npm run lint` -> `npm test` -> `npm run build`.
- **Cross-Platform Developer & Production Packaging:**
  - Improve `run.bat` (check `.venv`, wait for port 8080/3000 readiness instead of blind `timeout /t 2`) and add a cross-platform `Makefile` / `justfile` + `Dockerfile` (multi-stage: build Vite frontend -> serve via FastAPI + Uvicorn).

---

## 4. Phased Implementation Roadmap

### Phase 1 — Quick Wins & Critical Bug Fixes (1–2 days)
*Goal: Eliminate all P0/P1 defects, broken tests, lint errors, and misleading UI/docs with zero breaking API changes.*
1. Fix Loguru `exc_info=True` -> `logger.exception(...)` across all 9 backend sites (`F-04`).
2. Fix Phase 3 search dead-code sweep (`F-01`) and update `test_search_accepts_sustained_earlier_pass`.
3. Fix `ConfigEditor` error/retry state when default config fails to load (`F-02`).
4. Fix React chart theme synchronization (`F-03`) and `--text-primary` CSS variable (`F-08`).
5. Fix `TrajectoryChart` `$0M` tick formatting, raw float tooltips, and `HistogramChart` median `ReferenceLine` label collisions (`F-08`).
6. Fix `duration_years` docstring & UI tooltip (`F-09`), tax `%` log precision, `results.py` rounding/mask cleanups (`F-13`), `.gitignore` trailing space, and all 8 Ruff lint errors (`F-16`).

**Phase 1 Exit Criteria:** `ruff check backend tests` passes with 0 errors; `pytest` passes with fixed search & edge-case tests; manual UI check confirms clean theme toggle, `<$1M` chart axes, and graceful offline startup.

---

### Phase 2 — Backend Hardening, API Polish & Real-Dollar Parity (2–4 days)
*Goal: Harden FastAPI concurrency/security, fix accounting subtleties, and expose real-dollar summaries and config warnings.*
1. Type `SimulationRequest.config: Config` directly, enforce `extra="forbid"` and DoS upper bounds, and return structured `warnings` from `/api/validate` and simulation endpoints (`F-11`).
2. Fix SSE lifecycle (`get_running_loop()`, disconnect/cancel `threading.Event`, `asyncio.Semaphore`), CORS config, env-driven host/port/reload, and dedicated `logs/` directory (`F-05`).
3. Fix annual (`come-cotas`) tax loss carryforward and per-asset tax deduction (`F-07`).
4. Add Real (today's $) metrics to `SummaryCard` and Real/Nominal toggle to `HistogramChart` (`F-12`).
5. Wire frontend `/api/validate`, warning banners, `AbortController` Cancel button, `localStorage` draft persistence, and React `ErrorBoundary` (`F-15`).
6. Add `test_api.py`, `test_cli.py`, `test_plotting.py`, and GitHub Actions CI (`F-16`).

**Phase 2 Exit Criteria:** Swagger `/docs` displays full config schema; cancelling an in-flight SSE run immediately aborts backend work; backend coverage ≥ 85%; CI green on push.

---

### Phase 3 — Modularization & Vectorized Simulation Engine (4–6 days)
*Goal: Deliver 10×–50× faster simulations and clean, maintainable package architecture on both backend and frontend.*
1. Decompose `backend/simulation.py` into `backend/engine/{returns,income,tax,simulator,search}.py` and `backend/services/runner.py`, using proper package imports (`F-14`).
2. Implement vectorized NumPy simulation kernel (`F-10`) and verify numerical equivalence against the scalar reference across all 40+ tests.
3. Upgrade search to adaptive Wilson-interval targeting (taking advantage of sub-second batch speed to boost search accuracy).
4. Refactor `ConfigEditor.jsx` into modular subcomponents, fix numeric/percent input ergonomics, add `useMemo`, WCAG `htmlFor`/`id` accessibility, Vite `manualChunks`, and Vitest frontend tests (`F-14`, `F-15`, `F-16`).
5. Upgrade `backend/main.py` with `argparse` + proper exit codes and refactor `backend/plotting.py` to OO Matplotlib.

**Phase 3 Exit Criteria:** `config.json` full search + 1,000-sim run completes in **< 1.5s** (down from 37.2s); `10,000` paths complete in **< 1s**; `vite build` emits zero chunk-size warnings; backend + frontend test suites both green.

---

### Phase 4 — Financial Realism Upgrades (1–2 weeks)
*Goal: Add the highest-value real-world retirement planning mechanics enabled by the fast engine.*
1. Configurable rebalancing policy (monthly/quarterly/annual/threshold bands) + tax-smart cash-flow rebalancing.
2. Dynamic withdrawal strategies (Guyton-Klinger guardrails, percentage floor/ceiling) + start/end-of-month withdrawal timing toggle.
3. Planned one-time & phased expenses (spending smile, healthcare ramp, mortgage payoff).
4. Age-based allocation glidepath / retirement bond tent + `inv1_inv2_correlation` + optional fat-tail (Student-t) / historical block-bootstrap returns.

---

### Phase 5 — Decision-Support UX & Packaging (1–2 weeks)
*Goal: Turn the web app into a complete interactive retirement planning workbench.*
1. Configurable currency & locale (`USD`, `BRL`, `EUR`, `GBP`).
2. Load saved `*_RESULTS.json` back into the dashboard for inspection.
3. Side-by-side Scenario Comparison (pin baseline vs challenger run with delta metrics and overlaid median trajectories).
4. Interactive 2D Sensitivity Analysis heatmap (`Working Years × Spending` / `Allocation × Spending`) + shortfall severity & lifetime tax-drag cards.
5. Single-command production bundle (FastAPI serving `frontend/dist`) + multi-stage `Dockerfile`.

---

## 5. Recommended First Actions

If starting implementation immediately, execute these five high-leverage items first (estimated ~half a day, zero architectural risk):
1. Fix the **Phase 3 search dead-code loop** (`backend/simulation.py:1638-1654`) for an immediate ~40–50% search speedup and genuine non-monotone protection.
2. Fix **Loguru `exc_info=True`** -> `logger.exception(...)` so production/dev errors actually log tracebacks.
3. Fix the **React chart theme-sync bug** (`App.jsx` + `theme.js`) and **`ConfigEditor` offline load hang**.
4. Fix **`$0M` chart Y-axis ticks**, **raw float year tooltips**, **`--text-primary`**, and **`duration_years` docs/tooltip**.
5. Fix the **8 Ruff lint errors** and **`.gitignore` line 86**.
