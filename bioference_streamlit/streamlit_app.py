from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

from analysis_core import (
    Config,
    Scenario,
    DISTANCE_OPTIONS,
    analytic_noise_likeness,
    draw_noise_statistics,
    draw_population_parameters,
    inverse_target_results,
    kipp_vo2,
    metabolic_threshold_results,
    noise_reference_intervals,
    one_sided_ttest_significance_probability,
    point_survival,
    population_survival,
    repeated_study_intervals,
    summarize_columns,
    time_range_results,
    time_saving_from_benefit,
    validate,
)

st.set_page_config(page_title="Bioference", page_icon="◉", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1450px;}
[data-testid="stMetric"] {background: rgba(127,127,127,.06); border: 1px solid rgba(127,127,127,.16); padding: 14px; border-radius: 14px;}
.small-note {opacity: .72; font-size: .88rem;}
.hero {padding: 1.1rem 0 .5rem 0;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>Bioference</h1><p>Translate observed physiological effects into sampling uncertainty, noise compatibility, population benefit, and performance implications.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Observed scenario")
    mean = st.number_input("Observed mean benefit", value=1.00, step=0.05, help="Positive values indicate benefit.")
    sd = st.number_input("SD of individual differences", min_value=0.01, value=2.00, step=0.05)
    error_sd = st.number_input("Measurement-error SD", min_value=0.01, value=0.70, step=0.05)
    n = st.number_input("Sample size", min_value=3, max_value=1000, value=25, step=1)
    st.divider()
    st.header("Performance translation")
    distance_key = st.selectbox("Reference distance", list(DISTANCE_OPTIONS), format_func=lambda x: DISTANCE_OPTIONS[x][0])
    baseline_speed = st.number_input("Baseline speed (km/h)", min_value=1.0, value=21.10, step=0.1)
    baseline_vo2 = st.number_input("Baseline physiological value", min_value=0.01, value=70.00, step=0.5, help="Used to express meaningful thresholds as percentages.")
    threshold_pcts = st.multiselect("Meaningful thresholds (% baseline)", [0.5, 1.0, 2.0, 3.0, 4.0, 5.0], default=[1.0, 4.0])
    draws = st.select_slider("Monte Carlo draws", options=[5000, 10000, 25000, 50000, 100000], value=50000)
    seed = st.number_input("Random seed", min_value=1, value=12345, step=1)

name, km = DISTANCE_OPTIONS[distance_key]
cfg = Config(draws=int(draws), seed=int(seed), distance_name=name, distance_km=km, metabolic_threshold_pcts=tuple(threshold_pcts or [1.0]))
s = Scenario(float(mean), float(sd), float(error_sd), int(n), float(baseline_speed), float(baseline_vo2))

try:
    validate(s, cfg)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

@st.cache_data(show_spinner=False)
def calculate(s: Scenario, cfg: Config):
    effect_rng = np.random.default_rng(cfg.seed)
    noise_rng = np.random.default_rng(cfg.seed + 1)
    effect_mean, effect_sd = draw_population_parameters(s.mean, s.sd, s.n, cfg.draws, effect_rng)
    noise_mean, noise_sd = draw_noise_statistics(s.error_sd, s.n, cfg.draws, noise_rng)
    repeated = repeated_study_intervals(s.mean, s.sd, s.n)
    noise = noise_reference_intervals(s.error_sd, s.n)
    likeness = analytic_noise_likeness(s.mean, s.sd, s.error_sd, s.n)
    significance = one_sided_ttest_significance_probability(s.mean, s.sd, s.n, cfg.one_sided_alpha)
    metabolic = metabolic_threshold_results(s, cfg, effect_mean, effect_sd, noise_mean, noise_sd)
    ranges = time_range_results(s, cfg, effect_mean, effect_sd)
    inverse = inverse_target_results(s, cfg, effect_mean, effect_sd)
    return effect_mean, effect_sd, noise_mean, noise_sd, repeated, noise, likeness, significance, metabolic, ranges, inverse

with st.spinner("Calculating uncertainty…"):
    effect_mean, effect_sd, noise_mean, noise_sd, repeated, noise, likeness, significance, metabolic, ranges, inverse = calculate(s, cfg)

p_mean, p_sd, p_joint = likeness
metric_cols = st.columns(4)
metric_cols[0].metric("Observed mean", f"{s.mean:.2f}")
metric_cols[1].metric("Joint noise-likeness", f"{100*p_joint:.1f}%")
metric_cols[2].metric("Significant replications", f"{100*significance['probability']:.1f}%")
metric_cols[3].metric("Standardized effect", f"{significance['standardized_effect']:.2f}")

st.caption("Noise-likeness describes compatibility with a noise-only reference; it is not the probability that the effect is false.")

tab1, tab2, tab3, tab4 = st.tabs(["Evidence", "Population benefit", "Performance translation", "Methods & export"])

with tab1:
    left, right = st.columns([1.35, 1])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Box(x=effect_mean, name="Plausible population mean", boxpoints=False, orientation="h"))
        fig.add_vrect(x0=noise["mean_low_95"], x1=noise["mean_high_95"], opacity=.15, line_width=0, annotation_text="Noise-only central 95%")
        fig.add_vline(x=s.mean, line_dash="dash", annotation_text="Observed")
        fig.update_layout(title="Sampling uncertainty in the mean", xaxis_title="Benefit in original measurement units", height=390, margin=dict(l=20,r=20,t=60,b=20), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        likelihood_df = pd.DataFrame({"Component":["Mean", "SD", "Joint"], "Probability (%)":[100*p_mean,100*p_sd,100*p_joint]})
        fig = go.Figure(go.Bar(x=likelihood_df["Probability (%)"], y=likelihood_df["Component"], orientation="h", text=likelihood_df["Probability (%)"].map(lambda x:f"{x:.1f}%"), textposition="auto"))
        fig.update_layout(title="Compatibility with noise-only intervals", xaxis_title="Probability (%)", xaxis_range=[0,100], height=390, margin=dict(l=20,r=20,t=60,b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Central uncertainty intervals")
    interval_df = pd.DataFrame([
        ["Mean", "Effect", repeated["mean_low_50"], repeated["mean_high_50"], repeated["mean_low_95"], repeated["mean_high_95"]],
        ["SD", "Effect", repeated["sd_low_50"], repeated["sd_high_50"], repeated["sd_low_95"], repeated["sd_high_95"]],
        ["Mean", "Noise only", noise["mean_low_50"], noise["mean_high_50"], noise["mean_low_95"], noise["mean_high_95"]],
        ["SD", "Noise only", noise["sd_low_50"], noise["sd_high_50"], noise["sd_low_95"], noise["sd_high_95"]],
    ], columns=["Statistic","Reference","50% low","50% high","95% low","95% high"])
    st.dataframe(interval_df.style.format({c:"{:.3f}" for c in interval_df.columns[2:]}), use_container_width=True, hide_index=True)

with tab2:
    max_threshold = max(10.0, s.mean + 4*s.sd, s.baseline_vo2*0.08)
    thresholds = np.linspace(0, max_threshold, 151)
    curves = population_survival(effect_mean, effect_sd, thresholds)
    summary = summarize_columns(curves)
    point = point_survival(s.mean, s.sd, thresholds)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thresholds, y=100*summary["central95_high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=thresholds, y=100*summary["central95_low"], mode="lines", fill="tonexty", line=dict(width=0), name="Central 95% interval"))
    fig.add_trace(go.Scatter(x=thresholds, y=100*summary["central50_high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=thresholds, y=100*summary["central50_low"], mode="lines", fill="tonexty", line=dict(width=0), name="Central 50% interval"))
    fig.add_trace(go.Scatter(x=thresholds, y=100*point, mode="lines", name="Point estimate", line=dict(width=3)))
    for pct in cfg.metabolic_threshold_pcts:
        fig.add_vline(x=s.baseline_vo2*pct/100, line_dash="dot", annotation_text=f"{pct:g}% baseline")
    fig.update_layout(title="Estimated population exceeding each benefit threshold", xaxis_title="Benefit threshold", yaxis_title="Population benefiting (%)", yaxis_range=[0,100], height=500, hovermode="x unified", margin=dict(l=20,r=20,t=60,b=20))
    st.plotly_chart(fig, use_container_width=True)

    metabolic_df = pd.DataFrame(metabolic).rename(columns={"threshold_pct":"Threshold (% baseline)","threshold_absolute":"Absolute threshold","median_pct":"Median benefiting (%)","central95_low_pct":"95% low (%)","central95_high_pct":"95% high (%)"})
    st.dataframe(metabolic_df[["Threshold (% baseline)","Absolute threshold","Median benefiting (%)","95% low (%)","95% high (%)"]].style.format("{:.1f}"), use_container_width=True, hide_index=True)

with tab3:
    inv_df = pd.DataFrame(inverse)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=inv_df["target_pct"].astype(str)+"%", y=inv_df["median_seconds"], name="Median"))
    fig.add_trace(go.Scatter(x=inv_df["target_pct"].astype(str)+"%", y=inv_df["central95_low_seconds"], mode="markers", name="95% low"))
    fig.add_trace(go.Scatter(x=inv_df["target_pct"].astype(str)+"%", y=inv_df["central95_high_seconds"], mode="markers", name="95% high"))
    fig.add_hline(y=0, line_width=1)
    fig.update_layout(title=f"Time saving achieved by a target share of the population — {cfg.distance_name}", xaxis_title="Population target", yaxis_title="Time saving (seconds)", height=460, margin=dict(l=20,r=20,t=60,b=20))
    st.plotly_chart(fig, use_container_width=True)

    range_df = pd.DataFrame(ranges).rename(columns={"label":"Time-saving range","median_pct":"Median population (%)","central95_low_pct":"95% low (%)","central95_high_pct":"95% high (%)"})
    st.dataframe(range_df[["Time-saving range","Median population (%)","95% low (%)","95% high (%)"]].style.format({"Median population (%)":"{:.1f}","95% low (%)":"{:.1f}","95% high (%)":"{:.1f}"}), use_container_width=True, hide_index=True)
    st.info(f"Translation uses the Kipp cubic speed–oxygen-demand model at {s.baseline_speed_kmh:.1f} km/h over {cfg.distance_name.lower()} distance. The entered baseline value is used for percentage thresholds.")

with tab4:
    st.subheader("Scenario summary")
    export = {
        "mean": s.mean, "sd": s.sd, "error_sd": s.error_sd, "n": s.n,
        "baseline_speed_kmh": s.baseline_speed_kmh, "baseline_value": s.baseline_vo2,
        "distance": cfg.distance_name, "joint_noise_likeness": p_joint,
        "significant_replication_probability": significance["probability"],
        "mean_95_low": repeated["mean_low_95"], "mean_95_high": repeated["mean_high_95"],
        "sd_95_low": repeated["sd_low_95"], "sd_95_high": repeated["sd_high_95"],
    }
    export_df = pd.DataFrame([export])
    st.dataframe(export_df, use_container_width=True, hide_index=True)
    st.download_button("Download scenario summary (CSV)", export_df.to_csv(index=False).encode(), "bioference_scenario.csv", "text/csv")
    st.subheader("Interpretation guardrails")
    st.markdown("""
- Positive mean values are treated as beneficial.
- The observed mean and SD are used to define plausible repeated-study and population distributions.
- Joint noise-likeness combines the mean and SD components under the model assumptions.
- Statistical significance and practical population benefit answer different questions.
- Performance translation is model-dependent and should be presented with its assumptions.
""")
    with st.expander("Model-derived baseline oxygen demand"):
        st.write(f"{float(kipp_vo2(s.baseline_speed_kmh/3.6, cfg)):.2f} ml·kg⁻¹·min⁻¹")

st.markdown('<p class="small-note">Research tool for transparent interpretation of physiological intervention effects. Validate assumptions and input definitions before scientific or practical use.</p>', unsafe_allow_html=True)
