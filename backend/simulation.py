import math
import multiprocessing
import multiprocessing.pool
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger

from config import Config
from constants import MAX_SEED, MONTHS_PER_YEAR, SMALL_EPSILON
from utils import _generate_seed_from_timestamp


def arithmetic_to_log_params(mean: float, vol: float) -> Tuple[float, float]:
    """
    Convert arithmetic annual mean/vol to lognormal parameters so that
    E[annual gross return] == 1 + mean.
    """
    if mean <= -1.0:
        raise ValueError("Arithmetic mean must be greater than -100%.")
    if vol < 0:
        raise ValueError("Volatility cannot be negative.")
    if vol == 0:
        # Degenerate: deterministic growth
        return math.log(1.0 + mean), 0.0
    one_plus_mean = 1.0 + mean
    sigma_log = math.sqrt(math.log(1.0 + (vol**2) / (one_plus_mean**2)))
    mu_log = math.log(one_plus_mean) - 0.5 * sigma_log**2
    return mu_log, sigma_log


def wilson_score_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> Tuple[float, float]:
    """Two-sided Wilson score confidence interval in percentage points [0, 100]."""
    if total <= 0:
        return 0.0, 0.0
    p = min(1.0, max(0.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def wilson_half_width_pct(
    target_probability_pct: float, total: int, z: float = 2.5758293035489004
) -> float:
    """Wilson score half-width (percentage points) around a target probability."""
    if total <= 0:
        return 100.0
    p = min(1.0, max(0.0, target_probability_pct / 100.0))
    z2 = z * z
    denom = 1.0 + z2 / total
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return min(100.0, half * 100.0)


def retirement_age(current_age: float, working_months: int) -> float:
    """Age at the start of retirement given age at T=0 and months worked."""
    return current_age + working_months / MONTHS_PER_YEAR


def stream_payment_start_age(
    current_age: float, working_months: int, start_at_age: float
) -> float:
    """
    Age when income payments actually begin during the retirement phase.
    Eligible from start_at_age, but only paid after retirement starts.
    """
    return max(retirement_age(current_age, working_months), float(start_at_age))


def stream_payment_start_month_index(
    current_age: float, working_months: int, start_at_age: float
) -> int:
    """First retirement-month index whose payment date is at/after eligibility."""
    retirement_start = retirement_age(current_age, working_months)
    eligible_age = stream_payment_start_age(
        current_age, working_months, start_at_age
    )
    return max(
        0,
        int(
            math.ceil(
                (eligible_age - retirement_start) * MONTHS_PER_YEAR
                - SMALL_EPSILON
            )
        ),
    )


def stream_payment_end_month_index(
    current_age: float,
    working_months: int,
    start_at_age: float,
    duration_years: Optional[int],
) -> Optional[int]:
    """
    Exclusive retirement-month index at which a fixed-term stream stops paying.

    The term runs ``duration_years`` from ``start_at_age`` (eligibility), so a
    fixed-term stream keeps its real-world end date instead of sliding with a
    deferred retirement. ``None`` pays indefinitely. A result at or below the
    payment start month means the term expired before retirement began.
    """
    if duration_years is None:
        return None
    end_age = float(start_at_age) + duration_years
    return int(
        math.ceil(
            (end_age - retirement_age(current_age, working_months))
            * MONTHS_PER_YEAR
            - SMALL_EPSILON
        )
    )


def stream_is_lump_sum(stream) -> bool:
    """True for one-time inheritance-style streams."""
    return getattr(stream, "kind", "monthly") == "lump_sum"


def stream_has_cashflow(stream) -> bool:
    """Whether the stream should affect the simulation / timeline markers."""
    if stream_is_lump_sum(stream):
        return getattr(stream, "lump_sum_today", 0.0) > SMALL_EPSILON
    return (
        stream.monthly_amount_today > SMALL_EPSILON
        and stream.duration_years != 0
    )


def stream_event_month_from_t0(
    current_age: float, event_age: float
) -> Optional[int]:
    """
    First month index from T=0 when age reaches ``event_age``.

    0 means the event is at simulation start. ``None`` means the age is
    already in the past (treat as already received / in initial_balance).
    """
    years = float(event_age) - float(current_age)
    if years < -SMALL_EPSILON:
        return None
    if years <= SMALL_EPSILON:
        return 0
    return int(math.ceil(years * MONTHS_PER_YEAR - SMALL_EPSILON))


def stream_retirement_payment_window(
    current_age: float, working_months: int, stream
) -> Optional[Tuple[int, Optional[int]]]:
    """
    Retirement-month payment window ``[start, end)`` for a monthly stream.

    ``end`` is ``None`` for indefinite streams. Returns ``None`` when the stream
    never pays: no configured cashflow, or a fixed term that already expired by
    the time retirement begins.
    """
    if stream_is_lump_sum(stream) or not stream_has_cashflow(stream):
        return None
    start_month = stream_payment_start_month_index(
        current_age, working_months, stream.start_at_age
    )
    end_month = stream_payment_end_month_index(
        current_age,
        working_months,
        stream.start_at_age,
        stream.duration_years,
    )
    if end_month is not None and end_month <= start_month:
        return None
    return start_month, end_month


def stream_marker_year_from_t0(
    current_age: float, working_months: int, stream
) -> Optional[float]:
    """Years from T=0 to the first cashflow, for chart reference markers."""
    if not stream_has_cashflow(stream):
        return None
    if stream_is_lump_sum(stream):
        event_month = stream_event_month_from_t0(current_age, stream.start_at_age)
        if event_month is None:
            return None
        return event_month / MONTHS_PER_YEAR
    window = stream_retirement_payment_window(
        current_age, working_months, stream
    )
    if window is None:
        return None
    return (working_months + window[0]) / MONTHS_PER_YEAR


def age_at_retirement_year(
    current_age: float, working_months: int, year_num: int
) -> float:
    """Age at the start of retirement year ``year_num`` (0 = first retirement year)."""
    return retirement_age(current_age, working_months) + year_num


def years_from_t0_to_age(current_age: float, target_age: float) -> float:
    """Years from simulation start until reaching ``target_age`` (may be 0 if already past)."""
    return max(0.0, float(target_age) - float(current_age))


def median_first_year_withdrawal_rate(summary_df: pd.DataFrame) -> float:
    """
    Median per-path first-year real gross withdrawal / start-of-retirement balance.
    Withdrawals are deflated to retirement-date dollars (Trinity/Bengen basis).
    """
    if summary_df.empty:
        return float("nan")
    start = summary_df["Start Balance"]
    withdrawal_column = (
        "First Year Real Gross Withdrawal"
        if "First Year Real Gross Withdrawal" in summary_df.columns
        else "First Year Gross Withdrawal"
    )
    withdraw = summary_df[withdrawal_column]
    valid = (start > SMALL_EPSILON) & withdraw.notna()
    if not valid.any():
        return float("nan")
    rates = (withdraw[valid] / start[valid]) * 100.0
    return float(rates.median())


def trajectory_time_points(
    working_months: int, retirement_years: int
) -> List[float]:
    """
    Actual year values for yearly trajectory samples.

    Full accumulation years are sampled at integer years. A partial final working
    year adds a sample at the exact retirement date, then retirement samples occur
    at one-year intervals from that date.
    """
    full_working_years, remaining_months = divmod(
        working_months, MONTHS_PER_YEAR
    )
    points: List[float] = [0.0]
    points.extend(float(year) for year in range(1, full_working_years + 1))

    retirement_time = working_months / MONTHS_PER_YEAR
    if remaining_months:
        points.append(retirement_time)

    points.extend(
        retirement_time + year
        for year in range(1, retirement_years + 1)
    )
    return points


# One simulator per worker process, installed by the pool initializer so that
# individual tasks carry only (working_months, path_seed) instead of re-pickling
# the whole simulator for every path.
_WORKER_SIMULATOR: Optional["RetirementMonteCarloSimulator"] = None


def _init_path_worker(simulator: "RetirementMonteCarloSimulator") -> None:
    """Install the parent's simulator snapshot in this worker process."""
    global _WORKER_SIMULATOR
    _WORKER_SIMULATOR = simulator


def _run_path_in_worker(
    working_months: int, path_seed: int
) -> Dict[str, Union[float, List[float]]]:
    """Pool task body. Path results depend only on immutable simulator state."""
    if _WORKER_SIMULATOR is None:
        raise RuntimeError("Worker pool was not initialized with a simulator.")
    return _WORKER_SIMULATOR._run_single_simulation_path(working_months, path_seed)


class RetirementMonteCarloSimulator:
    """
    A Monte Carlo simulator for retirement planning.

    Simulates portfolio performance over a working accumulation phase and a retirement
    decumulation phase, taking into account inflation, taxes, contributions, expenses,
    and other variables.

    Holds a reusable worker pool when ``num_processes`` exceeds 1. Call ``close()``
    (or use the simulator as a context manager) to release those processes.
    """

    def __init__(self, params_model: Config, main_seed_override: Optional[int] = None):
        self.params_model = params_model.model_copy(deep=True)

        if main_seed_override is not None:
            if not 0 <= main_seed_override <= MAX_SEED:
                raise ValueError(
                    f"main_seed_override must be between 0 and {MAX_SEED}."
                )
            self.main_seed = main_seed_override
        elif self.params_model.seed is not None:
            self.main_seed = self.params_model.seed
        else:
            self.main_seed = _generate_seed_from_timestamp()

        # Independent seed streams: search vs final run (avoids selection bias).
        seed_seq = np.random.SeedSequence(self.main_seed)
        self._search_seed_seq, self._final_seed_seq = seed_seq.spawn(2)
        self._stream_name = "final"
        self._active_seed_seq = self._final_seed_seq
        # Cache path seeds per (stream, n) so common random numbers are reused
        # across working-month candidates without advancing the SeedSequence.
        self._path_seed_cache: Dict[Tuple[str, int], List[int]] = {}

        p = self.params_model
        self._inv1_mu_log, self._inv1_sigma_log = arithmetic_to_log_params(
            p.inv1_returns_mean, p.inv1_returns_volatility
        )
        self._inf_mu_log, self._inf_sigma_log = arithmetic_to_log_params(
            p.inflation_rate_mean, p.inflation_rate_volatility
        )
        self._inv2_prem_mu_log, self._inv2_prem_sigma_log = arithmetic_to_log_params(
            p.inv2_premium_over_inflation_mean,
            p.inv2_premium_over_inflation_volatility,
        )

        # Direct correlated-normal construction supports the full [-1, 1] range,
        # including the singular perfect-correlation endpoints.
        self._equity_inflation_rho = p.equity_inflation_correlation

        # Lazily created and reused across batches; see _worker_pool.
        self._pool: Optional[multiprocessing.pool.Pool] = None
        self._pool_procs: Optional[int] = None

        logger.info(
            f"Simulator initialized for scenario '{self.params_model.Nickname}' "
            f"with main seed: {self.main_seed}"
        )

    def use_search_seeds(self) -> None:
        """Use the search seed stream for subsequent simulation batches."""
        self._stream_name = "search"
        self._active_seed_seq = self._search_seed_seq

    def use_final_seeds(self) -> None:
        """Use the independent final-run seed stream."""
        self._stream_name = "final"
        self._active_seed_seq = self._final_seed_seq

    def _path_seeds(self, num_simulations: int) -> List[int]:
        """
        Derive a fixed list of 128-bit path seeds from the active SeedSequence.
        Same seed list is reused across working-month candidates (common random numbers).
        Full 128-bit entropy avoids 32-bit birthday collisions at large sample sizes.
        """
        cache_key = (self._stream_name, num_simulations)
        if cache_key not in self._path_seed_cache:
            # Spawn once and cache; do not re-spawn on subsequent calls.
            children = self._active_seed_seq.spawn(num_simulations)
            self._path_seed_cache[cache_key] = [
                int.from_bytes(
                    c.generate_state(4, dtype=np.uint32).tobytes(), "little"
                )
                for c in children
            ]
        return self._path_seed_cache[cache_key]

    def __getstate__(self) -> dict:
        """Worker copies never own a pool, and pools are not picklable anyway."""
        state = self.__dict__.copy()
        state["_pool"] = None
        state["_pool_procs"] = None
        return state

    def _worker_pool(self, num_procs: int) -> "multiprocessing.pool.Pool":
        """
        Reuse a single pool across batches.

        The search evaluates dozens of working-month candidates, and on ``spawn``
        platforms every fresh pool re-imports numpy/pandas in each worker. Creating
        the pool once amortises that over the whole run. Worker state derives only
        from ``params_model`` and the log parameters fixed in ``__init__``, so the
        snapshot handed to the initializer stays valid for the simulator's life.
        """
        if self._pool is not None and self._pool_procs != num_procs:
            self.close()
        if self._pool is None:
            self._pool = multiprocessing.Pool(
                processes=num_procs,
                initializer=_init_path_worker,
                initargs=(self,),
            )
            self._pool_procs = num_procs
        return self._pool

    def close(self) -> None:
        """Release worker processes. Safe to call repeatedly."""
        pool, self._pool, self._pool_procs = self._pool, None, None
        if pool is None:
            return
        try:
            pool.terminate()
            pool.join()
        except Exception as e:  # pragma: no cover - teardown must not mask results
            logger.warning(f"Error shutting down worker pool: {e}")

    def __enter__(self) -> "RetirementMonteCarloSimulator":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    def _calculate_withdrawal_and_update(
        self,
        bal_inv: float,
        cb_inv: float,
        net_withdrawal_target_for_inv: float,
        use_real_tax: bool,
        real_tax_rate: float,
    ) -> Tuple[float, float, float, float]:
        """
        Calculates the gross withdrawal needed to meet a net target, considering taxes,
        and updates average cost basis.

        Cost basis may legitimately exceed market value after a loss.  The basis removed
        on sale is therefore proportional to shares sold, not capped at sale proceeds.

        Returns (new_balance, new_cost_basis, gross_withdrawal, net_cash_delivered).
        """
        if bal_inv <= SMALL_EPSILON or net_withdrawal_target_for_inv <= 0:
            return max(0.0, bal_inv), max(0.0, cb_inv), 0.0, 0.0

        gain_fraction = max(0.0, bal_inv - cb_inv) / bal_inv
        effective_tax_fraction = (
            gain_fraction * real_tax_rate
            if use_real_tax and real_tax_rate > 0
            else 0.0
        )
        net_fraction = max(SMALL_EPSILON, 1.0 - effective_tax_fraction)
        gross_withdrawal = min(
            net_withdrawal_target_for_inv / net_fraction,
            bal_inv,
        )

        fraction_sold = min(1.0, gross_withdrawal / bal_inv)
        basis_removed = cb_inv * fraction_sold
        taxable_gain = max(0.0, gross_withdrawal - basis_removed)
        tax_paid = (
            taxable_gain * real_tax_rate
            if use_real_tax and real_tax_rate > 0
            else 0.0
        )
        net_cash_delivered = max(0.0, gross_withdrawal - tax_paid)

        new_balance_inv = max(0.0, bal_inv - gross_withdrawal)
        new_cost_basis_inv = max(0.0, cb_inv - basis_removed)
        if new_balance_inv <= SMALL_EPSILON:
            new_balance_inv = 0.0
            new_cost_basis_inv = 0.0

        return (
            new_balance_inv,
            new_cost_basis_inv,
            gross_withdrawal,
            net_cash_delivered,
        )

    @staticmethod
    def _net_liquidation_value(
        balance: float,
        cost_basis: float,
        use_realized_gains_tax: bool,
        realized_gains_tax_rate: float,
    ) -> float:
        """Cash available after fully liquidating an asset and paying gains tax."""
        if balance <= SMALL_EPSILON:
            return 0.0
        taxable_gain = max(0.0, balance - cost_basis)
        tax = (
            taxable_gain * realized_gains_tax_rate
            if use_realized_gains_tax and realized_gains_tax_rate > 0
            else 0.0
        )
        return max(0.0, balance - tax)

    def _deposit_cash(
        self,
        amount: float,
        bal_inv1: float,
        cb_inv1: float,
        bal_inv2: float,
        cb_inv2: float,
    ) -> Tuple[float, float, float, float]:
        """Invest after-tax cash at the target allocation; cash in is new basis."""
        if amount <= SMALL_EPSILON:
            return bal_inv1, cb_inv1, bal_inv2, cb_inv2
        d1 = amount * self.params_model.allocation_inv1_pct
        d2 = amount - d1
        return bal_inv1 + d1, cb_inv1 + d1, bal_inv2 + d2, cb_inv2 + d2

    @staticmethod
    def _after_tax_lump_nominal(stream, price_level: float) -> float:
        gross = (
            stream.lump_sum_today * price_level
            if stream.inflation_indexed
            else stream.lump_sum_today
        )
        return gross * (1.0 - stream.tax_rate)

    def _rebalance_portfolio(
        self,
        bal_inv1: float,
        cb_inv1: float,
        bal_inv2: float,
        cb_inv2: float,
    ) -> Tuple[float, float, float, float]:
        """
        Rebalances the two-asset portfolio to target allocations, applying
        realized gains taxes on any sales required for rebalancing.

        Returns (new_bal_inv1, new_cb_inv1, new_bal_inv2, new_cb_inv2).
        """
        p = self.params_model
        total_balance = bal_inv1 + bal_inv2

        if total_balance <= SMALL_EPSILON:
            return bal_inv1, cb_inv1, bal_inv2, cb_inv2

        target_bal1_before_tax = total_balance * p.allocation_inv1_pct
        drift1 = bal_inv1 - target_bal1_before_tax
        if abs(drift1) <= SMALL_EPSILON:
            return bal_inv1, cb_inv1, bal_inv2, cb_inv2

        if drift1 > 0:
            # Sell Inv1.  Because tax reduces the final portfolio, solve the sale
            # amount x from: bal1 - x = alloc1 * (total - tax_rate_on_sale * x).
            gain_fraction = max(0.0, bal_inv1 - cb_inv1) / bal_inv1
            tax_per_dollar = (
                gain_fraction * p.inv1_realized_gains_tax_rate
                if p.inv1_use_realized_gains_tax_system
                else 0.0
            )
            denominator = max(
                SMALL_EPSILON,
                1.0 - p.allocation_inv1_pct * tax_per_dollar,
            )
            gross_sale = min(bal_inv1, drift1 / denominator)
            fraction_sold = gross_sale / bal_inv1
            basis_removed = min(cb_inv1, cb_inv1 * fraction_sold)
            taxable_gain = max(0.0, gross_sale - basis_removed)
            tax_paid = (
                taxable_gain * p.inv1_realized_gains_tax_rate
                if p.inv1_use_realized_gains_tax_system
                else 0.0
            )
            net_purchase = gross_sale - tax_paid

            new_bal_inv1 = max(0.0, bal_inv1 - gross_sale)
            new_cb_inv1 = max(0.0, cb_inv1 - basis_removed)
            new_bal_inv2 = bal_inv2 + net_purchase
            new_cb_inv2 = cb_inv2 + net_purchase
        else:
            # Sell Inv2, with the symmetric tax-aware target equation.
            drift2 = bal_inv2 - total_balance * p.allocation_inv2_pct
            gain_fraction = max(0.0, bal_inv2 - cb_inv2) / bal_inv2
            tax_per_dollar = (
                gain_fraction * p.inv2_realized_gains_tax_rate
                if p.inv2_use_realized_gains_tax_system
                else 0.0
            )
            denominator = max(
                SMALL_EPSILON,
                1.0 - p.allocation_inv2_pct * tax_per_dollar,
            )
            gross_sale = min(bal_inv2, drift2 / denominator)
            fraction_sold = gross_sale / bal_inv2
            basis_removed = min(cb_inv2, cb_inv2 * fraction_sold)
            taxable_gain = max(0.0, gross_sale - basis_removed)
            tax_paid = (
                taxable_gain * p.inv2_realized_gains_tax_rate
                if p.inv2_use_realized_gains_tax_system
                else 0.0
            )
            net_purchase = gross_sale - tax_paid

            new_bal_inv2 = max(0.0, bal_inv2 - gross_sale)
            new_cb_inv2 = max(0.0, cb_inv2 - basis_removed)
            new_bal_inv1 = bal_inv1 + net_purchase
            new_cb_inv1 = cb_inv1 + net_purchase

        if new_bal_inv1 <= SMALL_EPSILON:
            new_bal_inv1, new_cb_inv1 = 0.0, 0.0
        if new_bal_inv2 <= SMALL_EPSILON:
            new_bal_inv2, new_cb_inv2 = 0.0, 0.0
        return new_bal_inv1, new_cb_inv1, new_bal_inv2, new_cb_inv2

    def _apply_annual_gain_taxes(
        self,
        balance_inv1: float,
        cost_basis_inv1: float,
        balance_inv2: float,
        cost_basis_inv2: float,
        gain_inv1: float,
        gain_inv2: float,
        loss_carryforward_inv1: float = 0.0,
        loss_carryforward_inv2: float = 0.0,
    ) -> Tuple[float, float, float, float, bool, float, float]:
        """
        Deduct annual mark-to-market taxes for one completed tax period.

        Gains are market P&L accumulated monthly, so contributions, withdrawals, and
        internal rebalancing transfers are excluded. Prior-period net losses carry
        forward per asset (high-water mark) so recovery gains are not double-taxed.
        Each asset pays its own annual tax first (come-cotas style), tapping the
        other asset only on a shortfall. Returns ``tax_failed`` when net
        liquidation value cannot pay the assessed bill.
        """
        p = self.params_model
        if not p.inv1_use_realized_gains_tax_system:
            net_gain_inv1 = gain_inv1 - loss_carryforward_inv1
            if net_gain_inv1 > 0.0:
                tax_due_inv1 = net_gain_inv1 * p.inv1_annual_tax_on_gains_rate
                new_loss_cf_inv1 = 0.0
            else:
                tax_due_inv1 = 0.0
                new_loss_cf_inv1 = -net_gain_inv1
        else:
            tax_due_inv1 = 0.0
            new_loss_cf_inv1 = 0.0

        if not p.inv2_use_realized_gains_tax_system:
            net_gain_inv2 = gain_inv2 - loss_carryforward_inv2
            if net_gain_inv2 > 0.0:
                tax_due_inv2 = net_gain_inv2 * p.inv2_annual_tax_on_gains_rate
                new_loss_cf_inv2 = 0.0
            else:
                tax_due_inv2 = 0.0
                new_loss_cf_inv2 = -net_gain_inv2
        else:
            tax_due_inv2 = 0.0
            new_loss_cf_inv2 = 0.0

        total_tax_due = tax_due_inv1 + tax_due_inv2
        total_paid = 0.0

        # Pay each asset's annual tax directly from that asset first.
        if tax_due_inv1 > SMALL_EPSILON:
            balance_inv1, cost_basis_inv1, _, paid1 = (
                self._calculate_withdrawal_and_update(
                    balance_inv1,
                    cost_basis_inv1,
                    tax_due_inv1,
                    False,
                    0.0,
                )
            )
            total_paid += paid1

        if tax_due_inv2 > SMALL_EPSILON:
            balance_inv2, cost_basis_inv2, _, paid2 = (
                self._calculate_withdrawal_and_update(
                    balance_inv2,
                    cost_basis_inv2,
                    tax_due_inv2,
                    False,
                    0.0,
                )
            )
            total_paid += paid2

        # Only tap the other asset if the taxed asset could not cover its own bill.
        shortfall = total_tax_due - total_paid
        if shortfall > SMALL_EPSILON:
            cap1 = self._net_liquidation_value(
                balance_inv1,
                cost_basis_inv1,
                p.inv1_use_realized_gains_tax_system,
                p.inv1_realized_gains_tax_rate,
            )
            if cap1 > SMALL_EPSILON and shortfall > SMALL_EPSILON:
                balance_inv1, cost_basis_inv1, _, extra1 = (
                    self._calculate_withdrawal_and_update(
                        balance_inv1,
                        cost_basis_inv1,
                        min(shortfall, cap1),
                        p.inv1_use_realized_gains_tax_system,
                        p.inv1_realized_gains_tax_rate,
                    )
                )
                total_paid += extra1
                shortfall = total_tax_due - total_paid

            cap2 = self._net_liquidation_value(
                balance_inv2,
                cost_basis_inv2,
                p.inv2_use_realized_gains_tax_system,
                p.inv2_realized_gains_tax_rate,
            )
            if cap2 > SMALL_EPSILON and shortfall > SMALL_EPSILON:
                balance_inv2, cost_basis_inv2, _, extra2 = (
                    self._calculate_withdrawal_and_update(
                        balance_inv2,
                        cost_basis_inv2,
                        min(shortfall, cap2),
                        p.inv2_use_realized_gains_tax_system,
                        p.inv2_realized_gains_tax_rate,
                    )
                )
                total_paid += extra2

        tax_failed = total_paid < total_tax_due - SMALL_EPSILON

        (
            balance_inv1,
            cost_basis_inv1,
            balance_inv2,
            cost_basis_inv2,
        ) = self._rebalance_portfolio(
            balance_inv1,
            cost_basis_inv1,
            balance_inv2,
            cost_basis_inv2,
        )

        return (
            balance_inv1,
            cost_basis_inv1,
            balance_inv2,
            cost_basis_inv2,
            tax_failed,
            new_loss_cf_inv1,
            new_loss_cf_inv2,
        )

    def _draw_shock_path(self, n_months: int, path_seed: int) -> np.ndarray:
        """
        Pre-draw correlated standard-normal shocks of shape (n_months, 3) for
        (equity, inflation, inv2 premium).
        """
        rng = np.random.default_rng(path_seed)
        independent = rng.standard_normal((n_months, 3))
        equity = independent[:, 0]
        rho = self._equity_inflation_rho
        inflation = (
            rho * equity
            + math.sqrt(max(0.0, 1.0 - rho * rho)) * independent[:, 1]
        )
        premium = independent[:, 2]
        return np.column_stack((equity, inflation, premium))

    def _monthly_gross_from_shock(
        self, mu_log: float, sigma_log: float, z: float
    ) -> float:
        """Monthly gross return factor from annual log params and a unit shock."""
        return float(
            math.exp(mu_log / MONTHS_PER_YEAR + sigma_log / math.sqrt(MONTHS_PER_YEAR) * z)
        )

    def _run_single_simulation_path(
        self, working_months: int, path_seed: int
    ) -> Dict[str, Union[float, List[float]]]:
        """
        Runs a single simulation path for a given number of working months and seed.

        Returns a dict with Start Balance, Final Balance, Success (funded all spending),
        First Year Gross Withdrawal, Trajectory, WithdrawalRateTrajectory (real % of
        start-of-retirement balance per retirement year), and Inflation At Retirement.
        """
        p = self.params_model
        total_months = working_months + p.retirement_years * MONTHS_PER_YEAR
        shocks = self._draw_shock_path(max(total_months, 1), path_seed)

        yearly_trajectory: List[float] = [p.initial_balance]
        # Price level (cumulative inflation from T=0) at each trajectory point.
        trajectory_price_levels: List[float] = [1.0]
        # Real withdrawal rate vs nest egg at retirement (Bengen/Trinity style):
        # (nominal gross withdraw / start_balance) * (I_ret / I_year_start) * 100.
        withdrawal_rate_trajectory: List[float] = []
        # Elapsed retirement years at the first unfunded monthly payment; NaN if success.
        years_to_ruin: float = float("nan")

        balance_inv1 = p.initial_balance * p.allocation_inv1_pct
        balance_inv2 = p.initial_balance - balance_inv1
        cost_basis_inv1 = balance_inv1
        cost_basis_inv2 = balance_inv2

        current_monthly_contribution = p.monthly_contribution
        gain_inv1_tax_year_acc = 0.0
        gain_inv2_tax_year_acc = 0.0
        loss_carryforward_inv1 = 0.0
        loss_carryforward_inv2 = 0.0

        master_cumulative_inflation = 1.0
        shock_idx = 0
        pre_retirement_tax_failed = False

        lump_details: List[dict] = []
        for income_config in p.other_income_streams:
            if not stream_is_lump_sum(income_config):
                continue
            event_month = stream_event_month_from_t0(
                p.current_age, income_config.start_at_age
            )
            if event_month is None:
                continue
            lump_details.append(
                {"config": income_config, "event_month": event_month}
            )

        # Lump sums dated at current_age arrive before any working-month growth.
        # If retirement starts immediately (working_months == 0), they are
        # applied in the first retirement month instead so they can offset spending.
        if working_months > 0:
            t0_lumps = sum(
                self._after_tax_lump_nominal(detail["config"], 1.0)
                for detail in lump_details
                if detail["event_month"] == 0
            )
            (
                balance_inv1,
                cost_basis_inv1,
                balance_inv2,
                cost_basis_inv2,
            ) = self._deposit_cash(
                t0_lumps,
                balance_inv1,
                cost_basis_inv1,
                balance_inv2,
                cost_basis_inv2,
            )
            if t0_lumps > SMALL_EPSILON:
                yearly_trajectory[0] = balance_inv1 + balance_inv2

        # --- ACCUMULATION (WORKING) PHASE ---
        for m_idx in range(1, working_months + 1):
            if (m_idx - 1) % MONTHS_PER_YEAR == 0 and m_idx > 1:
                # Start of a new contribution year.
                current_monthly_contribution *= (
                    1 + p.contribution_growth_rate_annual
                )

            z_eq, z_inf, z_prem = shocks[shock_idx]
            shock_idx += 1

            monthly_gross_inv1 = self._monthly_gross_from_shock(
                self._inv1_mu_log, self._inv1_sigma_log, z_eq
            )
            monthly_gross_inf = self._monthly_gross_from_shock(
                self._inf_mu_log, self._inf_sigma_log, z_inf
            )
            monthly_gross_prem = self._monthly_gross_from_shock(
                self._inv2_prem_mu_log, self._inv2_prem_sigma_log, z_prem
            )
            # Inv2: inflation component * premium component (both as gross factors).
            monthly_gross_inv2 = monthly_gross_inf * monthly_gross_prem

            gain_inv1_tax_year_acc += balance_inv1 * (monthly_gross_inv1 - 1.0)
            gain_inv2_tax_year_acc += balance_inv2 * (monthly_gross_inv2 - 1.0)
            balance_inv1 *= monthly_gross_inv1
            balance_inv2 *= monthly_gross_inv2
            master_cumulative_inflation *= monthly_gross_inf

            contrib_m_inv1 = (
                current_monthly_contribution * p.allocation_inv1_pct
            )
            contrib_m_inv2 = current_monthly_contribution - contrib_m_inv1
            balance_inv1 += contrib_m_inv1
            cost_basis_inv1 += contrib_m_inv1
            balance_inv2 += contrib_m_inv2
            cost_basis_inv2 += contrib_m_inv2

            work_lumps = sum(
                self._after_tax_lump_nominal(
                    detail["config"], master_cumulative_inflation
                )
                for detail in lump_details
                if (
                    detail["event_month"] == m_idx
                    and detail["event_month"] < working_months
                )
            )
            (
                balance_inv1,
                cost_basis_inv1,
                balance_inv2,
                cost_basis_inv2,
            ) = self._deposit_cash(
                work_lumps,
                balance_inv1,
                cost_basis_inv1,
                balance_inv2,
                cost_basis_inv2,
            )

            balance_inv1, cost_basis_inv1, balance_inv2, cost_basis_inv2 = (
                self._rebalance_portfolio(
                    balance_inv1, cost_basis_inv1, balance_inv2, cost_basis_inv2
                )
            )

            # Annual taxes follow absolute 12-month tax periods. Retirement does
            # not create an artificial tax boundary for a partial working year.
            if m_idx % MONTHS_PER_YEAR == 0:
                (
                    balance_inv1,
                    cost_basis_inv1,
                    balance_inv2,
                    cost_basis_inv2,
                    tax_failed,
                    loss_carryforward_inv1,
                    loss_carryforward_inv2,
                ) = self._apply_annual_gain_taxes(
                    balance_inv1,
                    cost_basis_inv1,
                    balance_inv2,
                    cost_basis_inv2,
                    gain_inv1_tax_year_acc,
                    gain_inv2_tax_year_acc,
                    loss_carryforward_inv1,
                    loss_carryforward_inv2,
                )
                if tax_failed:
                    pre_retirement_tax_failed = True
                total_balance = balance_inv1 + balance_inv2
                yearly_trajectory.append(total_balance)
                trajectory_price_levels.append(master_cumulative_inflation)

                gain_inv1_tax_year_acc = 0.0
                gain_inv2_tax_year_acc = 0.0

        balance_at_retirement_start = balance_inv1 + balance_inv2
        inflation_at_retirement = master_cumulative_inflation

        # Record price level at retirement start if not already (partial final year).
        num_working_years = (
            (working_months + MONTHS_PER_YEAR - 1) // MONTHS_PER_YEAR
            if working_months > 0
            else 0
        )
        if working_months > 0 and working_months % MONTHS_PER_YEAR != 0:
            # This is a distinct timestamp even when its balance happens to equal
            # the preceding full-year sample.
            yearly_trajectory.append(balance_at_retirement_start)
            trajectory_price_levels.append(inflation_at_retirement)

        # Convert stream age dates to retirement-month indices. This honors fractional
        # retirement ages and starts each stream on the first monthly payment date at
        # or after start_at_age. The term is anchored to start_at_age, so deferring
        # retirement shortens the paid window rather than extending it.
        # Lump sums are scheduled from T=0 (including the working phase) above.
        path_specific_other_income_streams_details: List[dict] = []
        for income_config in p.other_income_streams:
            window = stream_retirement_payment_window(
                p.current_age, working_months, income_config
            )
            if window is None:
                continue
            start_month, end_month = window
            path_specific_other_income_streams_details.append(
                {
                    "config": income_config,
                    "start_month": start_month,
                    "end_month": end_month,
                    "nominal_fixed_monthly_amount": None,
                }
            )

        first_year_gross_withdrawal = 0.0
        first_year_real_gross_withdrawal = 0.0
        # True iff every retirement year funded spending (portfolio and/or other income).
        # A $0 portfolio is allowed when net other income covers expenses.
        path_succeeded = not pre_retirement_tax_failed
        if pre_retirement_tax_failed:
            years_to_ruin = 0.0

        # --- DECUMULATION (RETIREMENT) PHASE ---
        for year_num in range(p.retirement_years):
            if pre_retirement_tax_failed:
                break
            total_gross_withdraw_inv1_this_year = 0.0
            total_gross_withdraw_inv2_this_year = 0.0
            total_real_gross_withdraw_this_year = 0.0
            year_funding_failed = False

            for month_in_ret_year_idx in range(MONTHS_PER_YEAR):
                retirement_month_index = (
                    year_num * MONTHS_PER_YEAR + month_in_ret_year_idx
                )
                price_level_at_month_start = master_cumulative_inflation
                nominal_monthly_expenses = (
                    p.monthly_expenses * price_level_at_month_start
                )

                net_other_monthly_income = 0.0
                for stream_detail in path_specific_other_income_streams_details:
                    start_month = stream_detail["start_month"]
                    end_month = stream_detail["end_month"]
                    is_active = retirement_month_index >= start_month and (
                        end_month is None or retirement_month_index < end_month
                    )
                    if not is_active:
                        continue

                    income_config = stream_detail["config"]
                    if income_config.inflation_indexed:
                        nominal_monthly_income = (
                            income_config.monthly_amount_today
                            * price_level_at_month_start
                        )
                    else:
                        if stream_detail["nominal_fixed_monthly_amount"] is None:
                            stream_detail["nominal_fixed_monthly_amount"] = (
                                income_config.monthly_amount_today
                                * price_level_at_month_start
                            )
                        nominal_monthly_income = stream_detail[
                            "nominal_fixed_monthly_amount"
                        ]
                    net_other_monthly_income += nominal_monthly_income * (
                        1.0 - income_config.tax_rate
                    )

                abs_month = working_months + retirement_month_index
                for detail in lump_details:
                    if (
                        detail["event_month"] >= working_months
                        and detail["event_month"] == abs_month
                    ):
                        net_other_monthly_income += self._after_tax_lump_nominal(
                            detail["config"], price_level_at_month_start
                        )

                monthly_withdrawal_needed = max(
                    0.0,
                    nominal_monthly_expenses - net_other_monthly_income,
                )
                surplus_to_invest = max(
                    0.0,
                    net_other_monthly_income - nominal_monthly_expenses,
                )

                # Start-of-month retirement cashflows: expenses are priced at
                # start-of-month inflation and funded BEFORE applying this month's
                # market return, avoiding a 1-month unearned return bonus on spent cash.
                net_capacity_inv1 = self._net_liquidation_value(
                    balance_inv1,
                    cost_basis_inv1,
                    p.inv1_use_realized_gains_tax_system,
                    p.inv1_realized_gains_tax_rate,
                )
                net_capacity_inv2 = self._net_liquidation_value(
                    balance_inv2,
                    cost_basis_inv2,
                    p.inv2_use_realized_gains_tax_system,
                    p.inv2_realized_gains_tax_rate,
                )
                total_net_capacity = net_capacity_inv1 + net_capacity_inv2

                if (
                    monthly_withdrawal_needed > SMALL_EPSILON
                    and total_net_capacity <= SMALL_EPSILON
                ):
                    year_funding_failed = True
                    years_to_ruin = (
                        retirement_month_index + 1
                    ) / MONTHS_PER_YEAR
                    break

                actual_monthly_withdrawal_target = max(
                    0.0,
                    min(monthly_withdrawal_needed, total_net_capacity),
                )
                if (
                    monthly_withdrawal_needed > SMALL_EPSILON
                    and actual_monthly_withdrawal_target
                    < monthly_withdrawal_needed - SMALL_EPSILON
                ):
                    year_funding_failed = True

                net_prop1 = (
                    net_capacity_inv1 / total_net_capacity
                    if total_net_capacity > SMALL_EPSILON
                    else p.allocation_inv1_pct
                )
                net_prop2 = 1.0 - net_prop1

                balance_inv1, cost_basis_inv1, gw1, nw1 = (
                    self._calculate_withdrawal_and_update(
                        balance_inv1,
                        cost_basis_inv1,
                        actual_monthly_withdrawal_target * net_prop1,
                        p.inv1_use_realized_gains_tax_system,
                        p.inv1_realized_gains_tax_rate,
                    )
                )
                total_gross_withdraw_inv1_this_year += gw1

                balance_inv2, cost_basis_inv2, gw2, nw2 = (
                    self._calculate_withdrawal_and_update(
                        balance_inv2,
                        cost_basis_inv2,
                        actual_monthly_withdrawal_target * net_prop2,
                        p.inv2_use_realized_gains_tax_system,
                        p.inv2_realized_gains_tax_rate,
                    )
                )
                total_gross_withdraw_inv2_this_year += gw2
                total_real_gross_withdraw_this_year += (
                    (gw1 + gw2)
                    * inflation_at_retirement
                    / max(price_level_at_month_start, SMALL_EPSILON)
                )

                net_cash_delivered = nw1 + nw2
                if (
                    monthly_withdrawal_needed > SMALL_EPSILON
                    and net_cash_delivered
                    < monthly_withdrawal_needed - SMALL_EPSILON
                ):
                    year_funding_failed = True

                if year_funding_failed:
                    years_to_ruin = (
                        retirement_month_index + 1
                    ) / MONTHS_PER_YEAR
                    break

                (
                    balance_inv1,
                    cost_basis_inv1,
                    balance_inv2,
                    cost_basis_inv2,
                ) = self._deposit_cash(
                    surplus_to_invest,
                    balance_inv1,
                    cost_basis_inv1,
                    balance_inv2,
                    cost_basis_inv2,
                )

                z_eq, z_inf, z_prem = shocks[min(shock_idx, len(shocks) - 1)]
                shock_idx += 1

                monthly_gross_inv1 = self._monthly_gross_from_shock(
                    self._inv1_mu_log, self._inv1_sigma_log, z_eq
                )
                monthly_gross_inf = self._monthly_gross_from_shock(
                    self._inf_mu_log, self._inf_sigma_log, z_inf
                )
                monthly_gross_prem = self._monthly_gross_from_shock(
                    self._inv2_prem_mu_log, self._inv2_prem_sigma_log, z_prem
                )
                monthly_gross_inv2 = monthly_gross_inf * monthly_gross_prem

                gain_inv1_tax_year_acc += balance_inv1 * (
                    monthly_gross_inv1 - 1.0
                )
                gain_inv2_tax_year_acc += balance_inv2 * (
                    monthly_gross_inv2 - 1.0
                )
                balance_inv1 *= monthly_gross_inv1
                balance_inv2 *= monthly_gross_inv2
                master_cumulative_inflation *= monthly_gross_inf

                balance_inv1, cost_basis_inv1, balance_inv2, cost_basis_inv2 = (
                    self._rebalance_portfolio(
                        balance_inv1, cost_basis_inv1, balance_inv2, cost_basis_inv2
                    )
                )

                absolute_month_number = (
                    working_months + retirement_month_index + 1
                )
                if absolute_month_number % MONTHS_PER_YEAR == 0:
                    (
                        balance_inv1,
                        cost_basis_inv1,
                        balance_inv2,
                        cost_basis_inv2,
                        tax_failed,
                        loss_carryforward_inv1,
                        loss_carryforward_inv2,
                    ) = self._apply_annual_gain_taxes(
                        balance_inv1,
                        cost_basis_inv1,
                        balance_inv2,
                        cost_basis_inv2,
                        gain_inv1_tax_year_acc,
                        gain_inv2_tax_year_acc,
                        loss_carryforward_inv1,
                        loss_carryforward_inv2,
                    )
                    gain_inv1_tax_year_acc = 0.0
                    gain_inv2_tax_year_acc = 0.0
                    if tax_failed:
                        year_funding_failed = True
                        years_to_ruin = (
                            retirement_month_index + 1
                        ) / MONTHS_PER_YEAR
                        break

            year_gross_withdrawal = (
                total_gross_withdraw_inv1_this_year + total_gross_withdraw_inv2_this_year
            )
            # Each monthly gross draw has already been deflated to retirement-date $.
            if balance_at_retirement_start > SMALL_EPSILON:
                year_wr_pct = (
                    total_real_gross_withdraw_this_year
                    / balance_at_retirement_start
                ) * 100.0
            else:
                year_wr_pct = 0.0

            if year_funding_failed:
                path_succeeded = False
                if math.isnan(years_to_ruin):
                    years_to_ruin = (
                        retirement_month_index + 1
                    ) / MONTHS_PER_YEAR
                yearly_trajectory.append(max(0.0, balance_inv1 + balance_inv2))
                trajectory_price_levels.append(master_cumulative_inflation)
                # A partial failure year is not comparable with full annual rates.
                withdrawal_rate_trajectory.append(float("nan"))
                if year_num == 0:
                    first_year_gross_withdrawal = float("nan")
                    first_year_real_gross_withdrawal = float("nan")
                break

            withdrawal_rate_trajectory.append(year_wr_pct)

            if year_num == 0:
                first_year_gross_withdrawal = year_gross_withdrawal
                first_year_real_gross_withdrawal = (
                    total_real_gross_withdraw_this_year
                )

            yearly_trajectory.append(balance_inv1 + balance_inv2)
            trajectory_price_levels.append(master_cumulative_inflation)

        # Close out a final partial tax period so reported terminal wealth is net of
        # accrued annual-tax liability. Regular tax dates remain absolute 12-month
        # boundaries and are not reset by retirement.
        total_simulation_months = (
            working_months + p.retirement_years * MONTHS_PER_YEAR
        )
        if (
            path_succeeded
            and total_simulation_months % MONTHS_PER_YEAR != 0
        ):
            (
                balance_inv1,
                cost_basis_inv1,
                balance_inv2,
                cost_basis_inv2,
                tax_failed,
                loss_carryforward_inv1,
                loss_carryforward_inv2,
            ) = self._apply_annual_gain_taxes(
                balance_inv1,
                cost_basis_inv1,
                balance_inv2,
                cost_basis_inv2,
                gain_inv1_tax_year_acc,
                gain_inv2_tax_year_acc,
                loss_carryforward_inv1,
                loss_carryforward_inv2,
            )
            if tax_failed:
                path_succeeded = False
                years_to_ruin = float(p.retirement_years)
                if withdrawal_rate_trajectory:
                    withdrawal_rate_trajectory[-1] = float("nan")
                if p.retirement_years == 1:
                    first_year_gross_withdrawal = float("nan")
                    first_year_real_gross_withdrawal = float("nan")
            if yearly_trajectory:
                yearly_trajectory[-1] = balance_inv1 + balance_inv2

        final_total_balance = balance_inv1 + balance_inv2

        expected_len = 1 + num_working_years + p.retirement_years
        current_len = len(yearly_trajectory)

        if current_len < expected_len:
            padding_value = (
                0.0
                if not path_succeeded
                else (yearly_trajectory[-1] if yearly_trajectory else 0.0)
            )
            pad_n = expected_len - current_len
            yearly_trajectory.extend([padding_value] * pad_n)
            last_px = (
                trajectory_price_levels[-1] if trajectory_price_levels else 1.0
            )
            trajectory_price_levels.extend([last_px] * pad_n)
        elif current_len > expected_len:
            yearly_trajectory = yearly_trajectory[:expected_len]
            trajectory_price_levels = trajectory_price_levels[:expected_len]

        # Align price-level series length with trajectory.
        while len(trajectory_price_levels) < len(yearly_trajectory):
            trajectory_price_levels.append(
                trajectory_price_levels[-1] if trajectory_price_levels else 1.0
            )
        trajectory_price_levels = trajectory_price_levels[: len(yearly_trajectory)]

        real_trajectory = [
            (nom / px if px > SMALL_EPSILON else 0.0)
            for nom, px in zip(yearly_trajectory, trajectory_price_levels)
        ]

        # Pad remaining retirement years as NaN (no observation after failure / early stop).
        while len(withdrawal_rate_trajectory) < p.retirement_years:
            withdrawal_rate_trajectory.append(float("nan"))
        if len(withdrawal_rate_trajectory) > p.retirement_years:
            withdrawal_rate_trajectory = withdrawal_rate_trajectory[: p.retirement_years]

        return {
            "Start Balance": balance_at_retirement_start,
            "Final Balance": max(0, final_total_balance),
            "Success": bool(path_succeeded),
            "YearsToRuin": years_to_ruin,
            "First Year Gross Withdrawal": first_year_gross_withdrawal,
            "First Year Real Gross Withdrawal": first_year_real_gross_withdrawal,
            "Trajectory": yearly_trajectory,
            "RealTrajectory": real_trajectory,
            "WithdrawalRateTrajectory": withdrawal_rate_trajectory,
            "Inflation At Retirement": inflation_at_retirement,
        }

    def run_monte_carlo_simulations(
        self, working_months: int, num_simulations: int
    ) -> Tuple[
        pd.DataFrame,
        Optional[pd.DataFrame],
        Optional[List[List[float]]],
        Optional[pd.DataFrame],
        Optional[pd.DataFrame],
        Optional[List[List[float]]],
        Optional[List[int]],
    ]:
        """
        Runs multiple simulation paths, either sequentially or in parallel.

        Uses common random numbers: path seeds are derived from the active seed
        stream and are identical across different working_months candidates.

        Returns summary_df, nominal trajectory percentiles, sample paths,
        withdrawal-rate percentiles, real trajectory percentiles, real sample paths,
        and the number of full-year withdrawal-rate observations at each year.
        """
        path_seeds = self._path_seeds(num_simulations)
        num_procs_to_use = (
            self.params_model.num_processes
            if self.params_model.num_processes is not None
            else 1
        )

        all_results_list: List[Dict[str, Union[float, List[float]]]]

        if num_procs_to_use <= 1:
            logger.debug(
                f"Running {num_simulations} simulations sequentially for "
                f"{working_months} working months."
            )
            all_results_list = [
                self._run_single_simulation_path(working_months, seed)
                for seed in path_seeds
            ]
        else:
            logger.debug(
                f"Running {num_simulations} simulations in parallel using "
                f"{num_procs_to_use} processes for {working_months} working months."
            )
            args_for_starmap = [(working_months, seed) for seed in path_seeds]
            # Batch tasks so per-path IPC does not dominate: a single path is only
            # a few milliseconds of work.
            chunksize = max(1, num_simulations // (4 * num_procs_to_use))
            try:
                pool = self._worker_pool(num_procs_to_use)
                all_results_list = pool.starmap(
                    _run_path_in_worker, args_for_starmap, chunksize=chunksize
                )
            except Exception as e:
                logger.exception(
                    f"Multiprocessing pool error: {e}. Falling back to sequential execution."
                )
                self.close()
                all_results_list = [
                    self._run_single_simulation_path(working_months, seed)
                    for seed in path_seeds
                ]

        summary_results_list = [
            {
                "Start Balance": r["Start Balance"],
                "Final Balance": r["Final Balance"],
                "Success": bool(r.get("Success", r["Final Balance"] > SMALL_EPSILON)),
                "YearsToRuin": r.get("YearsToRuin", float("nan")),
                "First Year Gross Withdrawal": r["First Year Gross Withdrawal"],
                "First Year Real Gross Withdrawal": r.get(
                    "First Year Real Gross Withdrawal",
                    r["First Year Gross Withdrawal"],
                ),
                "Inflation At Retirement": r.get("Inflation At Retirement", 1.0),
            }
            for r in all_results_list
        ]
        summary_df = pd.DataFrame(summary_results_list)

        trajectories_raw = [
            r["Trajectory"]
            for r in all_results_list
            if "Trajectory" in r and r["Trajectory"]
        ]
        real_trajectories_raw = [
            r["RealTrajectory"]
            for r in all_results_list
            if r.get("RealTrajectory")
        ]

        trajectory_percentiles_df: Optional[pd.DataFrame] = None
        real_trajectory_percentiles_df: Optional[pd.DataFrame] = None
        sample_trajectories_list: Optional[List[List[float]]] = None
        sample_real_trajectories_list: Optional[List[List[float]]] = None

        percentiles_to_calc = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

        real_df: Optional[pd.DataFrame] = None
        if real_trajectories_raw:
            try:
                real_df = pd.DataFrame(real_trajectories_raw).transpose()
                if not real_df.empty:
                    real_trajectory_percentiles_df = real_df.quantile(
                        percentiles_to_calc, axis=1
                    ).transpose()
            except Exception as e:
                logger.exception(f"Error processing real trajectories: {e}")

        if trajectories_raw:
            try:
                min_len = min(map(len, trajectories_raw))
                max_len = max(map(len, trajectories_raw))
                if min_len != max_len:
                    logger.warning(
                        f"Trajectory lengths are inconsistent: min={min_len}, max={max_len}."
                    )

                trajectory_df = pd.DataFrame(trajectories_raw).transpose()

                if not trajectory_df.empty:
                    trajectory_percentiles_df = trajectory_df.quantile(
                        percentiles_to_calc, axis=1
                    ).transpose()

                    num_sample_paths = min(trajectory_df.shape[1], 5)
                    if num_sample_paths > 0:
                        sample_rng = np.random.default_rng(self.main_seed)
                        chosen_idx = sample_rng.choice(
                            trajectory_df.shape[1],
                            size=num_sample_paths,
                            replace=False,
                        )
                        sample_trajectories_list = (
                            trajectory_df.iloc[:, chosen_idx].values.T.tolist()
                        )
                        if real_df is not None and not real_df.empty:
                            sample_real_trajectories_list = (
                                real_df.iloc[:, chosen_idx].values.T.tolist()
                            )
            except ValueError as ve:
                logger.exception(
                    f"Error processing trajectories, possibly due to inconsistent lengths: {ve}"
                )
            except Exception as e:
                logger.exception(f"Error processing trajectories: {e}")

        wr_percentiles_df: Optional[pd.DataFrame] = None
        wr_observation_counts: Optional[List[int]] = None
        wr_raw = [
            r["WithdrawalRateTrajectory"]
            for r in all_results_list
            if r.get("WithdrawalRateTrajectory")
        ]
        if wr_raw:
            try:
                wr_df = pd.DataFrame(wr_raw).transpose()
                if not wr_df.empty:
                    wr_percentiles_df = wr_df.quantile(
                        [0.05, 0.25, 0.50, 0.75, 0.95], axis=1
                    ).transpose()
                    wr_observation_counts = [
                        int(v) for v in wr_df.count(axis=1).tolist()
                    ]
            except Exception as e:
                logger.exception(
                    f"Error processing withdrawal-rate trajectories: {e}"
                )

        return (
            summary_df,
            trajectory_percentiles_df,
            sample_trajectories_list,
            wr_percentiles_df,
            real_trajectory_percentiles_df,
            sample_real_trajectories_list,
            wr_observation_counts,
        )

    def _success_probability(self, summary_df: pd.DataFrame) -> float:
        """Share of paths that funded all retirement spending (may end at $0)."""
        if summary_df.empty:
            return 0.0
        if "Success" in summary_df.columns:
            return float(summary_df["Success"].astype(bool).mean() * 100.0)
        return float((summary_df["Final Balance"] > SMALL_EPSILON).mean() * 100.0)

    def find_minimum_working_months(
        self,
        verbose: bool = True,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> Tuple[int, float, List[Dict[str, float]]]:
        """
        Estimates the minimum working months that achieve the target probability.

        Uses coarse bracketing and bisection, then densely verifies only a narrow
        band around the transition (local Monte Carlo dips). Distant early months
        that are already clear misses are not re-scanned. An earlier month is only
        accepted when it and every later month in the verified band cleared the
        target, so an isolated lucky probe cannot pull the estimate forward.

        The result remains a Monte Carlo estimate. The bracket itself is drawn from
        noisy probabilities, so an independent larger final run can still land
        slightly below target; raise ``num_simulations_search`` to shrink that gap.

        Uses the search seed stream with common random numbers across candidates.

        Returns (months, probability, search_curve) where search_curve is a list of
        {working_months, working_years, probability} probe points (may include
        duplicates if the same month is retested).
        """
        self.use_search_seeds()
        p = self.params_model
        starting_working_months = p.starting_working_months_search
        target_probability_pct = p.target_probability
        sim_count = p.num_simulations_search
        max_total_months = starting_working_months + 70 * MONTHS_PER_YEAR
        search_curve: List[Dict[str, float]] = []
        probability_cache: Dict[int, float] = {}

        if verbose:
            logger.info(
                f"Estimating working months to achieve "
                f"{target_probability_pct:.2f}% success for '{p.Nickname}'."
            )
            logger.info(
                f"Starting search from {starting_working_months} months. "
                f"Simulations per test: {sim_count}."
            )

        search_iteration = 0
        highest_prob_if_target_not_met = -1.0
        lo = starting_working_months
        hi: Optional[int] = None
        best_prob = -1.0

        def _test(months: int) -> float:
            nonlocal search_iteration, highest_prob_if_target_not_met
            if months in probability_cache:
                return probability_cache[months]
            search_iteration += 1
            if verbose:
                logger.info(
                    f"Search iter {search_iteration}: Testing {months} m "
                    f"({months / MONTHS_PER_YEAR:.1f} yrs) with {sim_count} sims."
                )
            summary_df, _, _, _, _, _, _ = self.run_monte_carlo_simulations(
                months, sim_count
            )
            prob = self._success_probability(summary_df)
            probability_cache[months] = prob
            if verbose:
                logger.info(
                    f"  Search iter {search_iteration}: Prob for {months} m: "
                    f"{prob:.2f}% (Target: {target_probability_pct:.2f}%)"
                )
            point = {
                "working_months": months,
                "working_years": round(months / MONTHS_PER_YEAR, 1),
                "probability": round(prob, 2),
            }
            search_curve.append(point)
            if progress_callback:
                progress_callback(
                    {
                        "type": "search_iter",
                        "iteration": search_iteration,
                        "working_months": months,
                        "working_years": round(months / MONTHS_PER_YEAR, 1),
                        "probability": round(prob, 2),
                        "target": target_probability_pct,
                        "sim_count": sim_count,
                        "lo": lo,
                        "hi": hi,
                    }
                )
            if prob > highest_prob_if_target_not_met:
                highest_prob_if_target_not_met = prob
            return prob

        # --- Phase 1: Bracket ---
        step = 12
        current = starting_working_months
        prob_at_lo = _test(current)

        if prob_at_lo >= target_probability_pct:
            if verbose:
                logger.info(f"  Target met at starting point {current} months.")
            return current, prob_at_lo, search_curve

        while current < max_total_months:
            # Grow step while far from target
            gap = target_probability_pct - prob_at_lo
            if gap > 20:
                step = max(step, 24)
            elif gap > 10:
                step = max(step, 12)
            else:
                step = max(step, 6)

            next_months = min(current + step, max_total_months)
            if next_months <= current:
                break
            prob = _test(next_months)
            if prob >= target_probability_pct:
                lo = current
                hi = next_months
                best_prob = prob
                if verbose:
                    logger.info(
                        f"  Bracketed: lo={lo} m (miss), hi={hi} m (hit). Bisecting…"
                    )
                if progress_callback:
                    progress_callback(
                        {
                            "type": "search_refining",
                            "working_months": hi,
                            "lo": lo,
                            "hi": hi,
                        }
                    )
                break
            lo = next_months
            prob_at_lo = prob
            current = next_months

        if hi is None:
            if verbose:
                logger.warning(
                    f"Search for '{p.Nickname}' reached max limit "
                    f"({max_total_months / MONTHS_PER_YEAR:.1f} yrs). Target NOT met."
                )
                logger.warning(
                    f"Highest probability achieved: {highest_prob_if_target_not_met:.2f}%."
                )
            return -1, highest_prob_if_target_not_met, search_curve

        # --- Phase 2: Bisect [lo, hi], track smallest month count that met target ---
        best = hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            prob = _test(mid)
            if prob >= target_probability_pct:
                best = mid
                best_prob = prob
                hi = mid
            else:
                lo = mid

        # --- Phase 3: Local verification around the bisection transition ---
        #
        # Use a Wilson score half-width around the target rate (accurate across
        # [0, 100]%, including extreme tail targets like 99.9%).
        local_dip_pad_months = 12
        confirm_months = 2
        uncertainty_margin_pct = wilson_half_width_pct(
            target_probability_pct, sim_count
        )

        # 3a. Forward confirmation: if `best` barely cleared the target (within
        # the Monte Carlo noise band), confirm the next `confirm_months` also
        # clear it so an isolated lucky bisection probe cannot pull the estimate
        # forward prematurely.
        if best_prob < target_probability_pct + uncertainty_margin_pct:
            candidate = best
            while candidate <= max_total_months:
                cand_prob = _test(candidate)
                if cand_prob < target_probability_pct:
                    candidate += 1
                    continue
                end_confirm = min(candidate + confirm_months, max_total_months)
                failed_at: Optional[int] = None
                for fwd in range(candidate + 1, end_confirm + 1):
                    if _test(fwd) < target_probability_pct:
                        failed_at = fwd
                        break
                if failed_at is None:
                    best = candidate
                    best_prob = cand_prob
                    break
                candidate = failed_at + 1

        # 3b. Backward local-dip check: if `best - 1` is only a *marginal* miss
        # (within the noise band), bisection may have bounced off a single-month
        # non-monotone dip. Walk backward with early stopping (halt on a clear
        # miss or two consecutive misses) and only move `best` earlier for a
        # sustained run of at least `confirm_months` consecutive passes.
        lo_month = best - 1
        lo_prob = probability_cache.get(lo_month)
        if (
            lo_month >= starting_working_months
            and lo_prob is not None
            and lo_prob >= target_probability_pct - uncertainty_margin_pct
        ):
            confident_misses = [
                month
                for month, probability in probability_cache.items()
                if (
                    starting_working_months <= month < best
                    and probability
                    < target_probability_pct - uncertainty_margin_pct
                )
            ]
            latest_confident_miss = (
                max(confident_misses) + 1
                if confident_misses
                else starting_working_months
            )
            verification_start = max(
                starting_working_months,
                lo_month - local_dip_pad_months,
                latest_confident_miss,
            )
            verification_start = min(verification_start, best)
            if verification_start < lo_month:
                if verbose:
                    logger.info(
                        f"  Checking backward from {lo_month - 1} down to {verification_start} "
                        f"(Wilson margin ±{uncertainty_margin_pct:.1f}pp) "
                        "for a sustained pass before a marginal dip."
                    )
                if progress_callback:
                    progress_callback(
                        {
                            "type": "search_refining",
                            "working_months": best,
                            "lo": verification_start,
                            "hi": best,
                        }
                    )
                miss_streak = 1  # lo_month already missed marginally
                pass_run = 0
                earliest_sustained = best
                for month in range(lo_month - 1, verification_start - 1, -1):
                    prob = _test(month)
                    if prob >= target_probability_pct:
                        pass_run += 1
                        miss_streak = 0
                        if pass_run >= confirm_months:
                            earliest_sustained = month
                    else:
                        pass_run = 0
                        miss_streak += 1
                        if (
                            prob < target_probability_pct - uncertainty_margin_pct
                            or miss_streak >= 2
                        ):
                            break
                best = earliest_sustained
                best_prob = probability_cache[best]

        if verbose:
            logger.info(
                f"  Search complete: estimated minimum {best} months "
                f"({best / MONTHS_PER_YEAR:.1f} yrs) with prob {best_prob:.2f}%."
            )
        return best, best_prob, search_curve
