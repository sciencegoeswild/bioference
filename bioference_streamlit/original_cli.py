#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""General single-scenario running-economy command-line tool.

The tool accepts an observed mean difference, SD of individual differences,
measurement-error SD, sample size, baseline speed, baseline VO2, and a reference
distance. Positive mean values represent a metabolic saving.

Reference-distance options:
- Marathon
- Half Marathon
- 10k
- 5k

It prints:
- sampling uncertainty and noise-only reference intervals;
- mean, SD, and joint noise-likeness;
- estimated percentage of repeated experiments yielding a significant benefit
  in a one-sided paired t-test at p<0.05;
- population benefit estimates at 1% and 4% of baseline VO2;
- population benefit estimates for <30 s, 30-60 s, 60-120 s, 120-300 s, and >300 s time-saving ranges;
- time-saving estimates for population targets of 50%, 67%, and 95%;
- concise plain-language statements, including sampling uncertainty.

No files are created.
Dependencies: numpy and scipy. Python 3.9+.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

try:
    import numpy as np
    from scipy.stats import chi2, nct, norm, t
except ImportError as exc:
    print("ERROR: numpy and scipy are required.", file=sys.stderr)
    print("Install with: pip install numpy scipy", file=sys.stderr)
    raise SystemExit(1) from exc


@dataclass(frozen=True)
class Config:
    draws: int = 50_000
    seed: int = 12_345
    distance_name: str = "Marathon"
    distance_km: float = 42.195
    benefit_max: float = 10.0
    benefit_step: float = 0.05
    metabolic_threshold_pcts: tuple[float, ...] = (1.0, 4.0)
    population_targets: tuple[float, ...] = (0.50, 0.67, 0.95)
    one_sided_alpha: float = 0.05

    # Kipp et al. cubic model; speed in m/s, output in ml·kg^-1·min^-1.
    kipp_a3: float = 0.02724
    kipp_a2: float = 1.5355
    kipp_a1: float = 1.5374
    kipp_a0: float = 15.661


@dataclass(frozen=True)
class Scenario:
    mean: float
    sd: float
    error_sd: float
    n: int
    baseline_speed_kmh: float
    baseline_vo2: float


TIME_RANGES: tuple[tuple[str, float, float], ...] = (
    ("<30 seconds", 0.0, 30.0),
    ("30-60 seconds", 30.0, 60.0),
    ("60-120 seconds", 60.0, 120.0),
    ("120-300 seconds", 120.0, 300.0),
    (">300 seconds", 300.0, math.inf),
)

DISTANCE_OPTIONS: dict[str, tuple[str, float]] = {
    "marathon": ("Marathon", 42.195),
    "half-marathon": ("Half Marathon", 21.0975),
    "10k": ("10k", 10.0),
    "5k": ("5k", 5.0),
}


def validate(s: Scenario, cfg: Config) -> None:
    if s.n < 3:
        raise ValueError("Sample size must be at least 3.")
    if s.sd <= 0 or s.error_sd <= 0:
        raise ValueError("Sample SD and error SD must be greater than 0.")
    if s.baseline_speed_kmh <= 0 or s.baseline_vo2 <= 0:
        raise ValueError("Baseline speed and baseline VO2 must be greater than 0.")
    if cfg.draws < 100:
        raise ValueError("Use at least 100 Monte Carlo draws.")
    if cfg.distance_km <= 0:
        raise ValueError("Distance must be greater than 0.")


def repeated_study_intervals(mean: float, sd: float, n: int) -> dict[str, float]:
    """Central intervals for repeated-study sample means and sample SDs."""
    df = n - 1
    out: dict[str, float] = {}
    for label, level in (("50", 0.50), ("95", 0.95)):
        alpha = 1.0 - level
        tcrit = t.ppf(1.0 - alpha / 2.0, df)
        out[f"mean_low_{label}"] = mean - tcrit * sd / math.sqrt(n)
        out[f"mean_high_{label}"] = mean + tcrit * sd / math.sqrt(n)
        out[f"sd_low_{label}"] = sd * math.sqrt(chi2.ppf(alpha / 2.0, df) / df)
        out[f"sd_high_{label}"] = sd * math.sqrt(
            chi2.ppf(1.0 - alpha / 2.0, df) / df
        )
    return out


def noise_reference_intervals(error_sd: float, n: int) -> dict[str, float]:
    """Central noise-only reference intervals for sample means and sample SDs."""
    df = n - 1
    out: dict[str, float] = {}
    for label, level in (("50", 0.50), ("95", 0.95)):
        alpha = 1.0 - level
        zcrit = norm.ppf(1.0 - alpha / 2.0)
        out[f"mean_low_{label}"] = -zcrit * error_sd / math.sqrt(n)
        out[f"mean_high_{label}"] = zcrit * error_sd / math.sqrt(n)
        out[f"sd_low_{label}"] = error_sd * math.sqrt(
            chi2.ppf(alpha / 2.0, df) / df
        )
        out[f"sd_high_{label}"] = error_sd * math.sqrt(
            chi2.ppf(1.0 - alpha / 2.0, df) / df
        )
    return out


def analytic_noise_likeness(
    mean: float,
    sd: float,
    error_sd: float,
    n: int,
) -> tuple[float, float, float]:
    """Mean, SD, and joint compatibility with noise-only Central 95% Intervals."""
    df = n - 1
    noise = noise_reference_intervals(error_sd, n)

    mean_scale = sd / math.sqrt(n)
    t_low = (noise["mean_low_95"] - mean) / mean_scale
    t_high = (noise["mean_high_95"] - mean) / mean_scale
    p_mean = float(t.cdf(t_high, df) - t.cdf(t_low, df))

    chi_low = df * (noise["sd_low_95"] / sd) ** 2
    chi_high = df * (noise["sd_high_95"] / sd) ** 2
    p_sd = float(chi2.cdf(chi_high, df) - chi2.cdf(chi_low, df))

    return p_mean, p_sd, p_mean * p_sd


def one_sided_ttest_significance_probability(
    mean: float,
    sd: float,
    n: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Estimated power for a one-sided paired t-test in the positive direction.

    The observed mean and SD are treated as the population parameters from which
    otherwise equivalent experiments of the same sample size are repeatedly drawn.
    """
    df = n - 1
    standardized_effect = mean / sd
    noncentrality = standardized_effect * math.sqrt(n)
    critical_t = float(t.ppf(1.0 - alpha, df))
    probability = float(1.0 - nct.cdf(critical_t, df, noncentrality))

    return {
        "alpha": alpha,
        "standardized_effect": standardized_effect,
        "noncentrality": noncentrality,
        "critical_t": critical_t,
        "probability": probability,
    }


def draw_population_parameters(
    mean: float,
    sd: float,
    n: int,
    draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Plausible population mean and SD values implied by the sample."""
    df = n - 1
    mean_draws = mean + rng.standard_t(df, size=draws) * sd / math.sqrt(n)
    sd_draws = sd * np.sqrt(df / rng.chisquare(df, size=draws))
    return mean_draws, np.clip(sd_draws, 1e-12, None)


def draw_noise_statistics(
    error_sd: float,
    n: int,
    draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Noise-only repeated-study sample means and sample SDs."""
    df = n - 1
    mean_draws = rng.normal(0.0, error_sd / math.sqrt(n), size=draws)
    sd_draws = error_sd * np.sqrt(rng.chisquare(df, size=draws) / df)
    return mean_draws, np.clip(sd_draws, 1e-12, None)


def population_survival(
    mean_draws: np.ndarray,
    sd_draws: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Population fraction expected to exceed each benefit threshold."""
    z = (thresholds[None, :] - mean_draws[:, None]) / sd_draws[:, None]
    return 1.0 - norm.cdf(z)


def point_survival(mean: float, sd: float, thresholds: np.ndarray) -> np.ndarray:
    return 1.0 - norm.cdf((thresholds - mean) / sd)


def summarize_vector(values: np.ndarray) -> dict[str, float]:
    q = np.nanquantile(values, [0.025, 0.25, 0.50, 0.75, 0.975])
    return {
        "central95_low": float(q[0]),
        "central50_low": float(q[1]),
        "median": float(q[2]),
        "central50_high": float(q[3]),
        "central95_high": float(q[4]),
    }


def summarize_columns(values: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "central95_low": np.quantile(values, 0.025, axis=0),
        "central50_low": np.quantile(values, 0.25, axis=0),
        "median": np.quantile(values, 0.50, axis=0),
        "central50_high": np.quantile(values, 0.75, axis=0),
        "central95_high": np.quantile(values, 0.975, axis=0),
    }


def kipp_vo2(speed_ms: np.ndarray | float, cfg: Config) -> np.ndarray:
    v = np.asarray(speed_ms, dtype=float)
    return cfg.kipp_a3 * v**3 + cfg.kipp_a2 * v**2 + cfg.kipp_a1 * v + cfg.kipp_a0


def inverse_kipp(vo2: np.ndarray | float, cfg: Config) -> np.ndarray:
    """Numerically invert the monotonic cubic model for non-negative speeds."""
    target = np.asarray(vo2, dtype=float)
    valid = np.isfinite(target) & (target >= cfg.kipp_a0)
    speed = np.maximum((target - cfg.kipp_a0) / max(cfg.kipp_a1, 1e-12), 0.0)
    speed = np.where(valid, speed, np.nan)

    for _ in range(40):
        f = kipp_vo2(speed, cfg) - target
        derivative = 3.0 * cfg.kipp_a3 * speed**2 + 2.0 * cfg.kipp_a2 * speed + cfg.kipp_a1
        speed = np.where(valid, np.maximum(speed - f / derivative, 0.0), np.nan)

    return speed


def time_saving_from_benefit(
    benefit: np.ndarray | float,
    baseline_speed_kmh: float,
    cfg: Config,
) -> np.ndarray:
    """Translate metabolic saving into time saving over the configured distance."""
    baseline_speed_ms = baseline_speed_kmh / 3.6
    baseline_model_vo2 = float(kipp_vo2(baseline_speed_ms, cfg))
    improved_speed_ms = inverse_kipp(baseline_model_vo2 + np.asarray(benefit), cfg)

    distance_m = cfg.distance_km * 1000.0
    baseline_time = distance_m / baseline_speed_ms
    improved_time = distance_m / improved_speed_ms
    return np.asarray(baseline_time - improved_time, dtype=float)


def metabolic_threshold_results(
    s: Scenario,
    cfg: Config,
    effect_mean: np.ndarray,
    effect_sd: np.ndarray,
    noise_mean: np.ndarray,
    noise_sd: np.ndarray,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for pct in cfg.metabolic_threshold_pcts:
        threshold = s.baseline_vo2 * pct / 100.0
        threshold_array = np.asarray([threshold], dtype=float)
        effect_values = population_survival(effect_mean, effect_sd, threshold_array)[:, 0]
        noise_values = population_survival(noise_mean, noise_sd, threshold_array)[:, 0]
        effect_summary = summarize_vector(effect_values)
        noise_summary = summarize_vector(noise_values)
        rows.append(
            {
                "threshold_pct": pct,
                "threshold_absolute": threshold,
                "point_pct": 100.0 * float(point_survival(s.mean, s.sd, threshold_array)[0]),
                "median_pct": 100.0 * effect_summary["median"],
                "central50_low_pct": 100.0 * effect_summary["central50_low"],
                "central50_high_pct": 100.0 * effect_summary["central50_high"],
                "central95_low_pct": 100.0 * effect_summary["central95_low"],
                "central95_high_pct": 100.0 * effect_summary["central95_high"],
                "noise_median_pct": 100.0 * noise_summary["median"],
                "noise_central95_low_pct": 100.0 * noise_summary["central95_low"],
                "noise_central95_high_pct": 100.0 * noise_summary["central95_high"],
            }
        )
    return rows


def time_range_results(
    s: Scenario,
    cfg: Config,
    effect_mean: np.ndarray,
    effect_sd: np.ndarray,
) -> list[dict[str, float | str]]:
    thresholds = np.round(
        np.arange(0.0, cfg.benefit_max + cfg.benefit_step / 2.0, cfg.benefit_step),
        10,
    )
    curves = population_survival(effect_mean, effect_sd, thresholds)
    summaries = summarize_columns(curves)
    point = point_survival(s.mean, s.sd, thresholds)
    time_savings = time_saving_from_benefit(thresholds, s.baseline_speed_kmh, cfg)

    rows: list[dict[str, float | str]] = []
    for label, low, high in TIME_RANGES:
        mask = (time_savings >= low) & (time_savings < high)
        if not np.any(mask):
            rows.append(
                {
                    "label": label,
                    "low_seconds": low,
                    "high_seconds": high,
                    "median_pct": math.nan,
                    "central50_low_pct": math.nan,
                    "central50_high_pct": math.nan,
                    "central95_low_pct": math.nan,
                    "central95_high_pct": math.nan,
                }
            )
            continue

        rows.append(
            {
                "label": label,
                "low_seconds": low,
                "high_seconds": high,
                "median_pct": 100.0 * float(np.median(point[mask])),
                "central50_low_pct": 100.0 * float(np.min(summaries["central50_low"][mask])),
                "central50_high_pct": 100.0 * float(np.max(summaries["central50_high"][mask])),
                "central95_low_pct": 100.0 * float(np.min(summaries["central95_low"][mask])),
                "central95_high_pct": 100.0 * float(np.max(summaries["central95_high"][mask])),
            }
        )
    return rows


def inverse_target_results(
    s: Scenario,
    cfg: Config,
    effect_mean: np.ndarray,
    effect_sd: np.ndarray,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for target in cfg.population_targets:
        threshold_draws = effect_mean + effect_sd * norm.ppf(1.0 - target)
        time_draws = time_saving_from_benefit(
            threshold_draws, s.baseline_speed_kmh, cfg
        )
        time_summary = summarize_vector(time_draws)
        point_threshold = s.mean + s.sd * norm.ppf(1.0 - target)
        point_time = float(time_saving_from_benefit(point_threshold, s.baseline_speed_kmh, cfg))

        rows.append(
            {
                "target_pct": 100.0 * target,
                "point_seconds": point_time,
                "median_seconds": time_summary["median"],
                "central50_low_seconds": time_summary["central50_low"],
                "central50_high_seconds": time_summary["central50_high"],
                "central95_low_seconds": time_summary["central95_low"],
                "central95_high_seconds": time_summary["central95_high"],
            }
        )
    return rows



def time_saving_equivalents(
    seconds: float,
    s: Scenario,
    cfg: Config,
) -> tuple[float, float]:
    """Return time saving as % baseline speed and % baseline VO2 equivalent.

    The speed percentage is the relative increase in average speed required to
    cover the selected distance in ``baseline_time - seconds``.

    The VO2 equivalent is the Kipp-model oxygen-demand difference between the
    baseline and required speeds, expressed relative to the baseline VO2 entered
    by the user.
    """
    if not math.isfinite(seconds):
        return math.nan, math.nan

    baseline_speed_ms = s.baseline_speed_kmh / 3.6
    distance_m = cfg.distance_km * 1000.0
    baseline_time = distance_m / baseline_speed_ms
    improved_time = baseline_time - seconds

    if improved_time <= 0:
        return math.nan, math.nan

    improved_speed_ms = distance_m / improved_time
    speed_pct = 100.0 * (improved_speed_ms / baseline_speed_ms - 1.0)

    vo2_difference = float(
        kipp_vo2(improved_speed_ms, cfg) - kipp_vo2(baseline_speed_ms, cfg)
    )
    vo2_pct = 100.0 * vo2_difference / s.baseline_vo2
    return speed_pct, vo2_pct


def format_percent_value(value: float, digits: int = 2) -> str:
    if not math.isfinite(value):
        return "not available"
    return f"{value:.{digits}f}%"


def format_time_with_equivalents(
    seconds: float,
    s: Scenario,
    cfg: Config,
    seconds_digits: int = 0,
) -> str:
    """Format one time saving with its baseline-relative equivalents."""
    if not math.isfinite(seconds):
        return "not available"

    speed_pct, vo2_pct = time_saving_equivalents(seconds, s, cfg)
    return (
        f"{seconds:.{seconds_digits}f} seconds "
        f"[{format_percent_value(speed_pct)} baseline speed; "
        f"{format_percent_value(vo2_pct)} baseline VO2]"
    )


def format_time_range_with_equivalents(
    low_seconds: float,
    high_seconds: float,
    s: Scenario,
    cfg: Config,
) -> str:
    """Format a time-saving range and its baseline-relative equivalents."""
    low_speed, low_vo2 = time_saving_equivalents(low_seconds, s, cfg)

    if low_seconds == 0.0 and math.isfinite(high_seconds):
        high_speed, high_vo2 = time_saving_equivalents(high_seconds, s, cfg)
        return (
            f"<{high_seconds:.0f} seconds "
            f"[<{format_percent_value(high_speed)} baseline speed; "
            f"<{format_percent_value(high_vo2)} baseline VO2]"
        )

    if math.isfinite(high_seconds):
        high_speed, high_vo2 = time_saving_equivalents(high_seconds, s, cfg)
        return (
            f"{low_seconds:.0f}-{high_seconds:.0f} seconds "
            f"[{format_percent_value(low_speed)}-{format_percent_value(high_speed)} "
            f"baseline speed; {format_percent_value(low_vo2)}-"
            f"{format_percent_value(high_vo2)} baseline VO2]"
        )

    return (
        f">{low_seconds:.0f} seconds "
        f"[>{format_percent_value(low_speed)} baseline speed; "
        f">{format_percent_value(low_vo2)} baseline VO2]"
    )

def format_number(value: float, digits: int = 1) -> str:
    if not math.isfinite(value):
        return "not available"
    return f"{value:.{digits}f}"


def format_seconds(value: float) -> str:
    if not math.isfinite(value):
        return "not available"
    return f"{value:.0f} seconds"


def format_probability(probability: float) -> str:
    pct = 100.0 * probability
    if 0.0 < pct < 0.1:
        return "<0.1%"
    return f"{pct:.1f}%"


def noise_frequency_phrase(probability: float) -> str:
    per_100 = 100.0 * probability
    if 0.0 < per_100 < 1.0:
        return "fewer than 1 out of 100"
    return f"approximately {per_100:.0f} out of 100"



def sampling_uncertainty_statement(
    s: Scenario,
    repeated: dict[str, float],
) -> str:
    """Short practical interpretation of uncertainty in the mean and SD."""
    mean_low = repeated["mean_low_95"]
    mean_high = repeated["mean_high_95"]
    sd_low = repeated["sd_low_95"]
    sd_high = repeated["sd_high_95"]

    if mean_low > 0:
        conclusion = "This supports a consistently positive average benefit."
    elif mean_high < 0:
        conclusion = "This supports a consistently negative average difference."
    else:
        conclusion = "The average benefit is not clearly separated from zero."

    return (
        f"Repeated studies could show an average difference from {mean_low:.3f} to "
        f"{mean_high:.3f} ml·kg^-1·min^-1 (Central 95% Interval). {conclusion} "
        f"The variation between individuals could range from {sd_low:.3f} to "
        f"{sd_high:.3f} ml·kg^-1·min^-1 (Central 95% Interval)."
    )

def target_statement(row: dict[str, float], s: Scenario, cfg: Config) -> str:
    target = row["target_pct"]
    median = row["median_seconds"]
    low = row["central95_low_seconds"]
    high = row["central95_high_seconds"]

    low_text = format_time_with_equivalents(low, s, cfg)
    median_text = format_time_with_equivalents(median, s, cfg)
    high_text = format_time_with_equivalents(high, s, cfg)

    if low > 0:
        return (
            f"For {target:.0f}% of the population, at least {low_text} of time saving "
            f"is expected. The median estimate is {median_text} "
            f"(Central 95% Interval {low_text} to {high_text})."
        )
    if median > 0:
        return (
            f"For {target:.0f}% of the population, the expected time saving is "
            f"{median_text} (Central 95% Interval {low_text} to {high_text})."
        )
    if high > 0:
        return (
            f"For {target:.0f}% of the population, a positive median time saving is not "
            f"supported; at best, a time saving of {high_text} is expected within "
            f"the Central 95% Interval."
        )
    return (
        f"For {target:.0f}% of the population, no positive time saving is supported "
        f"within the Central 95% Interval ({low_text} to {high_text})."
    )


def print_report(
    s: Scenario,
    cfg: Config,
    repeated: dict[str, float],
    noise: dict[str, float],
    noise_likeness: tuple[float, float, float],
    significance: dict[str, float],
    metabolic_rows: list[dict[str, float]],
    range_rows: list[dict[str, float | str]],
    inverse_rows: list[dict[str, float]],
) -> None:
    p_mean, p_sd, p_joint = noise_likeness
    significant_pct = 100.0 * significance["probability"]
    model_vo2 = float(kipp_vo2(s.baseline_speed_kmh / 3.6, cfg))

    print("\nSingle-scenario running-economy analysis")
    print("=" * 52)
    print(f"Observed mean difference (positive values only): {s.mean:.3f} ml·kg^-1·min^-1")
    print(f"Observed SD of individual differences: {s.sd:.3f} ml·kg^-1·min^-1")
    print(f"Measurement-error SD: {s.error_sd:.3f} ml·kg^-1·min^-1")
    print(f"Sample size: n={s.n}")
    print(f"Baseline speed: {s.baseline_speed_kmh:.2f} km/h")
    print(f"Reference distance: {cfg.distance_name} ({cfg.distance_km:.4f} km)")
    print(f"Baseline VO2 from Control Condition: {s.baseline_vo2:.2f} ml·kg^-1·min^-1")
    print(f"Model-derived oxygen demand at baseline speed: {model_vo2:.2f} ml·kg^-1·min^-1")

    print("\nSampling uncertainty")
    print("-" * 52)
    print(
        f"Sample mean Central 50% Interval: {repeated['mean_low_50']:.3f} to "
        f"{repeated['mean_high_50']:.3f}"
    )
    print(
        f"Sample mean Central 95% Interval: {repeated['mean_low_95']:.3f} to "
        f"{repeated['mean_high_95']:.3f}"
    )
    print(
        f"Sample SD Central 50% Interval: {repeated['sd_low_50']:.3f} to "
        f"{repeated['sd_high_50']:.3f}"
    )
    print(
        f"Sample SD Central 95% Interval: {repeated['sd_low_95']:.3f} to "
        f"{repeated['sd_high_95']:.3f}"
    )

    print("\nNoise-only reference")
    print("-" * 52)
    print(
        f"Sample mean Central 95% Interval: {noise['mean_low_95']:.3f} to "
        f"{noise['mean_high_95']:.3f}"
    )
    print(
        f"Sample SD Central 95% Interval: {noise['sd_low_95']:.3f} to "
        f"{noise['sd_high_95']:.3f}"
    )

    print("\nNoise-likeness")
    print("-" * 52)
    print(f"Mean component: {format_probability(p_mean)}")
    print(f"SD component: {format_probability(p_sd)}")
    print(f"Joint noise-likeness: {format_probability(p_joint)}")

    print("\nOne-sided paired t-test resampling estimate")
    print("-" * 52)
    print(
        f"Estimated experiments with a significant positive benefit "
        f"(one-sided p<{significance['alpha']:.2f}): {significant_pct:.1f}%"
    )
    print(
        f"Standardized paired effect: {significance['standardized_effect']:.3f}; "
        f"noncentrality parameter: {significance['noncentrality']:.3f}"
    )
    print(
        "Interpretation: the observed mean and SD are treated as the underlying "
        "population values, and otherwise equivalent experiments use the same sample size."
    )

    print("\nPopulation benefiting at metabolic thresholds")
    print("-" * 52)
    for row in metabolic_rows:
        print(
            f"{row['threshold_pct']:.0f}% of baseline VO2 "
            f"({row['threshold_absolute']:.3f} ml·kg^-1·min^-1): "
            f"median {row['median_pct']:.1f}%; "
            f"Central 50% Interval {row['central50_low_pct']:.1f}% to "
            f"{row['central50_high_pct']:.1f}%; Central 95% Interval "
            f"{row['central95_low_pct']:.1f}% to {row['central95_high_pct']:.1f}%"
        )

    print("\nPopulation benefiting across time-saving ranges")
    print("-" * 52)
    for row in range_rows:
        range_text = format_time_range_with_equivalents(
            float(row["low_seconds"]),
            float(row["high_seconds"]),
            s,
            cfg,
        )
        print(
            f"{range_text}: median {format_number(float(row['median_pct']))}%; "
            f"Central 50% Interval {format_number(float(row['central50_low_pct']))}% to "
            f"{format_number(float(row['central50_high_pct']))}%; Central 95% Interval "
            f"{format_number(float(row['central95_low_pct']))}% to "
            f"{format_number(float(row['central95_high_pct']))}%"
        )

    print("\nTime saving by population target")
    print("-" * 52)
    for row in inverse_rows:
        print(
            f"{row['target_pct']:.0f}% target: median "
            f"{format_time_with_equivalents(row['median_seconds'], s, cfg)}; "
            f"Central 50% Interval "
            f"{format_time_with_equivalents(row['central50_low_seconds'], s, cfg)} to "
            f"{format_time_with_equivalents(row['central50_high_seconds'], s, cfg)}; "
            f"Central 95% Interval "
            f"{format_time_with_equivalents(row['central95_low_seconds'], s, cfg)} to "
            f"{format_time_with_equivalents(row['central95_high_seconds'], s, cfg)}"
        )

    metabolic_by_pct = {row["threshold_pct"]: row for row in metabolic_rows}
    ranges_by_label = {str(row["label"]): row for row in range_rows}
    inverse_by_target = {row["target_pct"]: row for row in inverse_rows}

    row_1 = metabolic_by_pct[1.0]
    row_4 = metabolic_by_pct[4.0]
    row_lt30 = ranges_by_label["<30 seconds"]
    row_30_60 = ranges_by_label["30-60 seconds"]
    row_60_120 = ranges_by_label["60-120 seconds"]
    row_120_300 = ranges_by_label["120-300 seconds"]
    row_300 = ranges_by_label[">300 seconds"]
    row_50 = inverse_by_target[50.0]

    print("\nExample statements")
    print("=" * 52)
    print(
        "A) Sampling uncertainty: "
        + sampling_uncertainty_statement(s, repeated)
    )
    print(
        "B) Noise-likeness: "
        f"The observed mean-SD constellation has a joint noise-likeness of "
        f"{format_probability(p_joint)}. This means that {noise_frequency_phrase(p_joint)} "
        f"repeated studies implied by the observed "
        "result would be expected to place both the sample mean and sample SD within "
        "their noise-only Central 95% Intervals."
    )
    print(
        "C) Conventional significance: "
        f"A one-sided paired t-test would identify a statistically significant positive "
        f"benefit in approximately {significant_pct:.1f}% of otherwise equivalent "
        f"experiments, based on a standardized paired effect of "
        f"{significance['standardized_effect']:.3f}, a sample size of {s.n}, and "
        f"a one-sided significance level of {significance['alpha']:.2f}."
    )
    print(
        "D) Metabolic thresholds: "
        f"At a metabolic-benefit threshold of 1% of baseline VO2, an estimated "
        f"{row_1['median_pct']:.1f}% of the population would benefit "
        f"(Central 95% Interval {row_1['central95_low_pct']:.1f}% to "
        f"{row_1['central95_high_pct']:.1f}%). At a threshold of 4%, the estimate is "
        f"{row_4['median_pct']:.1f}% (Central 95% Interval "
        f"{row_4['central95_low_pct']:.1f}% to {row_4['central95_high_pct']:.1f}%)."
    )
    print(
        "E) Time-saving ranges: "
        f"For the selected {cfg.distance_name} distance, the estimated population "
        f"benefiting across metabolic thresholds corresponding to "
        f"{format_time_range_with_equivalents(0.0, 30.0, s, cfg)} is "
        f"{format_number(float(row_lt30['median_pct']))}% "
        f"(Central 95% Interval {format_number(float(row_lt30['central95_low_pct']))}% "
        f"to {format_number(float(row_lt30['central95_high_pct']))}%). The corresponding "
        f"estimates are {format_number(float(row_30_60['median_pct']))}% for "
        f"{format_time_range_with_equivalents(30.0, 60.0, s, cfg)} "
        f"(Central 95% Interval {format_number(float(row_30_60['central95_low_pct']))}% "
        f"to {format_number(float(row_30_60['central95_high_pct']))}%), "
        f"{format_number(float(row_60_120['median_pct']))}% for "
        f"{format_time_range_with_equivalents(60.0, 120.0, s, cfg)} "
        f"(Central 95% Interval {format_number(float(row_60_120['central95_low_pct']))}% "
        f"to {format_number(float(row_60_120['central95_high_pct']))}%), "
        f"{format_number(float(row_120_300['median_pct']))}% for "
        f"{format_time_range_with_equivalents(120.0, 300.0, s, cfg)} "
        f"(Central 95% Interval {format_number(float(row_120_300['central95_low_pct']))}% "
        f"to {format_number(float(row_120_300['central95_high_pct']))}%), and "
        f"{format_number(float(row_300['median_pct']))}% for "
        f"{format_time_range_with_equivalents(300.0, math.inf, s, cfg)} "
        f"(Central 95% Interval {format_number(float(row_300['central95_low_pct']))}% "
        f"to {format_number(float(row_300['central95_high_pct']))}%)."
    )
    print("F) Population time-saving targets: " + target_statement(row_50, s, cfg))
    for target in (67.0, 95.0):
        print("   " + target_statement(inverse_by_target[target], s, cfg))


def prompt_float(label: str, positive: bool = False) -> float:
    while True:
        raw = input(f"{label}: ").strip().replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            print("Enter a numeric value.")
            continue
        if positive and value <= 0:
            print("Enter a value greater than 0.")
            continue
        return value


def prompt_int(label: str, minimum: int = 3) -> int:
    while True:
        raw = input(f"{label}: ").strip()
        try:
            value = int(raw)
        except ValueError:
            print("Enter a whole number.")
            continue
        if value < minimum:
            print(f"Enter a value of at least {minimum}.")
            continue
        return value



def prompt_distance() -> str:
    """Prompt for one of the supported reference distances."""
    options = list(DISTANCE_OPTIONS.items())
    print("Reference distance options:")
    for index, (_, (label, distance_km)) in enumerate(options, start=1):
        print(f"  {index}. {label} ({distance_km:g} km)")

    while True:
        raw = input("Reference distance [1-4]: ").strip().lower()
        if raw.isdigit():
            index = int(raw)
            if 1 <= index <= len(options):
                return options[index - 1][0]

        normalized = raw.replace("_", "-").replace(" ", "-")
        aliases = {
            "halfmarathon": "half-marathon",
            "half-marathon": "half-marathon",
            "half": "half-marathon",
            "21.1k": "half-marathon",
            "marathon": "marathon",
            "42.2k": "marathon",
            "10km": "10k",
            "10-km": "10k",
            "10k": "10k",
            "5km": "5k",
            "5-km": "5k",
            "5k": "5k",
        }
        key = aliases.get(normalized, normalized)
        if key in DISTANCE_OPTIONS:
            return key
        print("Choose Marathon, Half Marathon, 10k, or 5k.")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyse one observed running-economy scenario.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mean",
        type=float,
        help="Observed sample mean difference; positive means metabolic saving, ml/kg/min.",
    )
    parser.add_argument(
        "--sd",
        type=float,
        help="Observed sample SD of individual differences, ml/kg/min.",
    )
    parser.add_argument(
        "--error-sd",
        "--noise-sd",
        dest="error_sd",
        type=float,
        help="Measurement-error or test-retest SD, ml/kg/min.",
    )
    parser.add_argument("--n", type=int, help="Sample size.")
    parser.add_argument("--baseline-speed", type=float, help="Baseline speed, km/h.")
    parser.add_argument(
        "--baseline-vo2",
        type=float,
        help="Baseline VO2 used for percentage thresholds, ml/kg/min.",
    )
    parser.add_argument(
        "--distance",
        choices=tuple(DISTANCE_OPTIONS.keys()),
        default=None,
        help="Reference distance for time-saving translation. Defaults to marathon in non-interactive use.",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=50_000,
        help="Number of Monte Carlo draws.",
    )
    parser.add_argument("--seed", type=int, default=12_345, help="Random seed.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    interactive = any(
        value is None
        for value in (
            args.mean,
            args.sd,
            args.error_sd,
            args.n,
            args.baseline_speed,
            args.baseline_vo2,
        )
    )
    if interactive:
        print("Enter the observed scenario. Positive mean values indicate benefit.\n")

    scenario = Scenario(
        mean=args.mean
        if args.mean is not None
        else prompt_float("Observed sample mean difference (ml/kg/min)"),
        sd=args.sd
        if args.sd is not None
        else prompt_float("Observed sample SD of individual differences (ml/kg/min)", True),
        error_sd=args.error_sd
        if args.error_sd is not None
        else prompt_float("Measurement-error SD (ml/kg/min)", True),
        n=args.n if args.n is not None else prompt_int("Sample size n"),
        baseline_speed_kmh=args.baseline_speed
        if args.baseline_speed is not None
        else prompt_float("Baseline speed (km/h)", True),
        baseline_vo2=args.baseline_vo2
        if args.baseline_vo2 is not None
        else prompt_float("Baseline VO2 from Control condition (ml/kg/min)", True),
    )
    distance_key = args.distance or (prompt_distance() if interactive else "marathon")
    distance_name, distance_km = DISTANCE_OPTIONS[distance_key]
    cfg = Config(
        draws=args.draws,
        seed=args.seed,
        distance_name=distance_name,
        distance_km=distance_km,
    )

    try:
        validate(scenario, cfg)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    effect_rng = np.random.default_rng(cfg.seed)
    noise_rng = np.random.default_rng(cfg.seed + 1)
    effect_mean, effect_sd = draw_population_parameters(
        scenario.mean, scenario.sd, scenario.n, cfg.draws, effect_rng
    )
    noise_mean, noise_sd = draw_noise_statistics(
        scenario.error_sd, scenario.n, cfg.draws, noise_rng
    )

    repeated = repeated_study_intervals(scenario.mean, scenario.sd, scenario.n)
    noise = noise_reference_intervals(scenario.error_sd, scenario.n)
    noise_likeness = analytic_noise_likeness(
        scenario.mean, scenario.sd, scenario.error_sd, scenario.n
    )
    significance = one_sided_ttest_significance_probability(
        scenario.mean,
        scenario.sd,
        scenario.n,
        cfg.one_sided_alpha,
    )
    metabolic_rows = metabolic_threshold_results(
        scenario, cfg, effect_mean, effect_sd, noise_mean, noise_sd
    )
    range_rows = time_range_results(scenario, cfg, effect_mean, effect_sd)
    inverse_rows = inverse_target_results(scenario, cfg, effect_mean, effect_sd)

    print_report(
        scenario,
        cfg,
        repeated,
        noise,
        noise_likeness,
        significance,
        metabolic_rows,
        range_rows,
        inverse_rows,
    )


if __name__ == "__main__":
    main()
