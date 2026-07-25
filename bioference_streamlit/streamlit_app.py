from __future__ import annotations

import math
from dataclasses import replace
from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from analysis_core import (
    Config,
    DISTANCE_OPTIONS,
    Scenario,
    analytic_noise_likeness,
    draw_noise_statistics,
    draw_population_parameters,
    inverse_target_results,
    kipp_vo2,
    metabolic_threshold_results,
    noise_reference_intervals,
    one_sided_ttest_significance_probability,
    population_survival,
    repeated_study_intervals,
    summarize_columns,
    summarize_vector,
    time_range_results,
    validate,
)


# -----------------------------------------------------------------------------
# Page configuration and visual system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Bioference",
    page_icon="🔵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAVY = "#0B1533"
MUTED = "#53627B"
BORDER = "#DDE5F0"
PANEL = "#FFFFFF"
PAGE = "#F5F8FC"
BLUE = "#125BDB"
BLUE_50 = "rgba(35, 111, 225, 0.28)"
BLUE_95 = "rgba(35, 111, 225, 0.12)"
PINK = "#E83C82"
PINK_50 = "rgba(232, 60, 130, 0.28)"
PINK_95 = "rgba(232, 60, 130, 0.12)"
GREEN = "#067A42"
GREEN_2 = "#24A568"
ORANGE = "#F26A21"
RED = "#F04438"
GRID = "#E6EBF3"

st.html(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto+Condensed:wght@400;500;600;700&display=swap');

:root {{
  --navy: {NAVY};
  --muted: {MUTED};
  --border: {BORDER};
  --panel: {PANEL};
  --page: {PAGE};
  --blue: {BLUE};
  --pink: {PINK};
  --green: {GREEN};
  --orange: {ORANGE};
  --red: {RED};
}}

html, body, [class*="css"], [data-testid="stAppViewContainer"] {{
  font-family: "Arial Narrow", "Roboto Condensed", "Aptos Narrow", Arial, sans-serif !important;
  color: var(--navy);
}}

html, body {{ min-width: 1240px; }}
[data-testid="stAppViewContainer"] {{ background: var(--page); }}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="stDecoration"], footer {{ display: none !important; }}
.block-container {{
  max-width: 1760px;
  padding: 0.35rem 0.45rem 0.8rem 0.45rem;
}}
[data-testid="stHorizontalBlock"] {{ gap: 0.48rem; }}
[data-testid="stVerticalBlock"] {{ gap: 0.45rem; }}

/* Streamlit bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {{
  border: 1px solid var(--border) !important;
  border-radius: 11px !important;
  background: var(--panel) !important;
  box-shadow: 0 1px 2px rgba(11, 21, 51, 0.025);
}}
[data-testid="stVerticalBlockBorderWrapper"] > div {{ padding: 0.65rem 0.72rem; }}

/* Compact form controls */
[data-testid="stWidgetLabel"] p {{
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em;
  color: var(--navy) !important;
}}
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stTextInput"] input {{
  min-height: 2.05rem !important;
  height: 2.05rem !important;
  border-color: var(--border) !important;
  background: #FBFCFE !important;
  color: var(--navy) !important;
  font-size: 0.82rem !important;
}}
[data-testid="stNumberInput"] button {{
  min-height: 2.05rem !important;
  height: 2.05rem !important;
  width: 2.05rem !important;
  border-color: var(--border) !important;
}}
[data-testid="stSlider"] {{ padding-top: 0.05rem; }}
[data-testid="stSlider"] [role="slider"] {{ background: var(--blue) !important; }}
[data-baseweb="tag"] {{ background: #E8F0FF !important; color: var(--blue) !important; }}

/* Segmented control */
[data-testid="stSegmentedControl"] button {{
  font-family: inherit !important;
  font-size: 0.72rem !important;
  min-height: 2rem !important;
}}

.app-header {{
  height: 64px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border: 1px solid var(--border);
  border-radius: 11px;
  background: #FFFFFF;
  padding: 0 1.25rem;
  margin-bottom: 0.1rem;
}}
.brand-wrap {{ display:flex; align-items:center; gap:0.85rem; }}
.dot-logo {{ width:36px; height:36px; display:grid; grid-template-columns:repeat(4,5px); gap:3px; align-content:center; justify-content:center; }}
.dot-logo span {{ width:5px; height:5px; border-radius:50%; background:var(--blue); }}
.dot-logo span:nth-child(3n) {{ opacity:.45; }}
.brand {{ font-size:2rem; font-weight:700; letter-spacing:0.025em; color:var(--navy); }}
.tagline {{ font-size:0.95rem; color:var(--navy); letter-spacing:.012em; }}
.logo-tail {{ display:flex; gap:4px; opacity:.65; }}
.logo-tail i {{ width:5px; height:5px; border-radius:50%; background:var(--blue); display:block; }}

.left-title, .section-title {{
  margin:0 0 .45rem 0;
  color:var(--navy);
  font-weight:700;
  letter-spacing:.025em;
  text-transform:uppercase;
}}
.left-title {{ font-size:0.88rem; display:flex; justify-content:space-between; align-items:center; }}
.section-title {{ font-size:0.84rem; }}
.chevron {{ font-size:1.05rem; line-height:1; }}
.left-divider {{ border-top:1px solid #E8EDF4; margin:.7rem 0 .65rem; }}
.helper {{ font-size:.66rem; line-height:1.35; color:var(--muted); margin-top:.18rem; }}
.result-line {{ font-size:.69rem; font-weight:600; color:var(--navy); margin:.18rem 0; }}
.or-line {{ text-align:center; color:var(--navy); font-weight:700; font-size:.68rem; margin:.15rem 0; }}

.metric-card {{
  height: 108px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: #FFFFFF;
  padding: .75rem .82rem;
  display:flex;
  flex-direction:column;
  justify-content:space-between;
  position:relative;
  overflow:hidden;
}}
.metric-card.accent-red::before,
.metric-card.accent-blue::before {{
  content:""; position:absolute; left:0; top:0; bottom:0; width:6px; border-radius:10px 0 0 10px;
}}
.metric-card.accent-red::before {{ background:var(--red); }}
.metric-card.accent-blue::before {{ background:var(--blue); }}
.metric-title {{ font-size:.72rem; font-weight:700; letter-spacing:.025em; text-transform:uppercase; color:var(--navy); padding-right:2.4rem; }}
.metric-value {{ font-size:2rem; font-weight:700; line-height:1; letter-spacing:-.02em; }}
.metric-sub {{ font-size:.72rem; color:var(--navy); }}
.metric-sub.muted {{ color:var(--muted); }}
.metric-icon {{ position:absolute; right:.9rem; top:2.2rem; width:44px; height:44px; display:flex; align-items:center; justify-content:center; }}
.metric-icon svg {{ width:42px; height:42px; }}
.dot-grid {{ position:absolute; right:.85rem; top:2.25rem; width:58px; display:grid; grid-template-columns:repeat(5,8px); gap:5px; }}
.dot-grid i {{ width:8px; height:8px; border-radius:50%; background:#CCD4E0; display:block; }}
.dot-grid i.on {{ background:var(--green); }}

.card-heading {{
  font-size:.86rem;
  font-weight:700;
  letter-spacing:.025em;
  text-transform:uppercase;
  margin:0 0 .12rem 0;
  color:var(--navy);
}}
.card-subtitle {{ font-size:.69rem; color:var(--muted); margin-bottom:.25rem; }}

.noise-list {{ margin-top:.2rem; }}
.noise-row {{ display:grid; grid-template-columns:42px 1fr 44px; gap:.55rem; align-items:center; margin:.5rem 0; }}
.noise-icon {{ width:38px; height:38px; border:1.6px solid var(--blue); color:var(--blue); border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1rem; }}
.noise-name {{ font-size:.76rem; font-weight:600; color:var(--navy); }}
.noise-label {{ font-size:.68rem; color:var(--blue); font-weight:600; }}
.noise-value {{ text-align:right; font-size:.84rem; font-weight:700; }}
.progress {{ height:5px; border-radius:8px; background:#DDE4EE; overflow:hidden; margin:.2rem 0 .12rem; }}
.progress > span {{ height:100%; display:block; background:var(--blue); border-radius:8px; }}

.outcome-row {{
  border:1px solid #E2E8F1;
  border-radius:9px;
  padding:.52rem .62rem;
  display:grid;
  grid-template-columns:68px 1.2fr .85fr;
  align-items:center;
  gap:.55rem;
  margin:.42rem 0;
  background:#FFFFFF;
}}
.outcome-row.warm {{ background:#FFF9F6; border-color:#F9DED2; }}
.ring {{
  --pct:50; --ring:#067A42;
  width:54px; height:54px; border-radius:50%;
  background:conic-gradient(var(--ring) calc(var(--pct) * 1%), #DCE3EC 0);
  display:grid; place-items:center; position:relative;
}}
.ring::after {{ content:""; width:42px; height:42px; border-radius:50%; background:white; position:absolute; }}
.ring b {{ z-index:1; font-size:.86rem; color:var(--navy); }}
.people-line {{ display:flex; gap:5px; align-items:flex-end; height:19px; margin-bottom:.28rem; }}
.person-dot {{ width:8px; height:10px; background:#C7D0DC; border-radius:4px 4px 2px 2px; position:relative; display:inline-block; }}
.person-dot::before {{ content:""; width:5px; height:5px; border-radius:50%; background:inherit; position:absolute; left:1.5px; top:-5px; }}
.person-dot.on {{ background:var(--person-color, var(--blue)); }}
.outcome-value {{ font-size:1.55rem; font-weight:700; line-height:1; color:var(--row-color, var(--blue)); }}
.outcome-caption {{ font-size:.67rem; color:var(--navy); margin-top:.18rem; }}
.range-label {{ font-size:.64rem; font-weight:600; color:var(--navy); }}
.range-value {{ font-size:.78rem; font-weight:700; margin:.1rem 0 .32rem; }}
.range-track {{ height:4px; background:#DCE4EF; border-radius:6px; position:relative; }}
.range-track .fill {{ position:absolute; left:10%; right:14%; top:0; bottom:0; background:var(--row-color, var(--blue)); border-radius:6px; opacity:.78; }}
.range-track .knob {{ position:absolute; left:52%; top:50%; transform:translate(-50%,-50%); width:10px; height:10px; background:#fff; border:2px solid var(--row-color, var(--blue)); border-radius:50%; }}

.time-range-row {{ display:grid; grid-template-columns:18px 85px 1fr 40px; gap:.5rem; align-items:center; margin:.58rem 0; font-size:.73rem; }}
.range-dot {{ width:8px; height:8px; border-radius:50%; display:block; }}
.range-bar {{ height:7px; background:#EFF3F7; border-radius:8px; overflow:hidden; }}
.range-bar span {{ display:block; height:100%; border-radius:8px; }}
.range-pct {{ text-align:right; font-weight:600; }}

[data-testid="stPlotlyChart"] {{ margin-top:-.15rem; }}
.js-plotly-plot .plotly .modebar {{ display:none !important; }}

/* Stable desktop proportions */
.st-key-left-panel {{ min-height:1000px; }}
.st-key-sampling-card, .st-key-population-card {{ min-height:704px; }}
.st-key-outcomes-card {{ min-height:516px; }}
.st-key-ranges-card {{ min-height:235px; }}

@media (max-width: 1240px) {{
  .block-container {{ min-width:1240px; }}
}}
</style>
"""
)


# -----------------------------------------------------------------------------
# Small presentation helpers
# -----------------------------------------------------------------------------
def fmt(value: float, digits: int = 1) -> str:
    if not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def interval_text(low: float, high: float, digits: int = 2) -> str:
    return f"{fmt(low, digits)} – {fmt(high, digits)}"


def likelihood_label(value: float) -> str:
    pct = 100.0 * value
    if pct < 33.0:
        return "Low"
    if pct < 67.0:
        return "Moderate"
    return "High"


def replication_label(value: float) -> str:
    pct = 100.0 * value
    if pct >= 70.0:
        return "High likelihood"
    if pct >= 40.0:
        return "Moderate likelihood"
    return "Low likelihood"


def dot_grid(probability: float, cells: int = 15) -> str:
    active = int(round(np.clip(probability, 0.0, 1.0) * cells))
    return '<div class="dot-grid">' + "".join(
        f'<i class="{"on" if i < active else ""}"></i>' for i in range(cells)
    ) + "</div>"


def shield_svg() -> str:
    return f"""
<svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
  <path d="M24 3.5 41 9v13.4c0 10.1-6.8 18.1-17 22.1-10.2-4-17-12-17-22.1V9L24 3.5Z" stroke="{BLUE}" stroke-width="1.8"/>
  <path d="M12 25h5l2.2-6.5 3.1 13 3.2-18 2.5 12 2-5.5 2 5h4" stroke="{BLUE}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


def people_svg(color: str = GREEN) -> str:
    return f"""
<svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
  <circle cx="24" cy="15" r="6" fill="{color}"/>
  <circle cx="11.5" cy="19" r="4.5" fill="{color}" opacity=".75"/>
  <circle cx="36.5" cy="19" r="4.5" fill="{color}" opacity=".75"/>
  <path d="M14.5 38V31c0-5.1 4.2-9.3 9.5-9.3s9.5 4.2 9.5 9.3v7" fill="{color}"/>
  <path d="M4 38v-6c0-4 3.2-7.2 7.2-7.2 2 0 3.8.8 5.1 2.1-1.1 1.9-1.8 4-1.8 6.3V38H4Z" fill="{color}" opacity=".72"/>
  <path d="M44 38v-6c0-4-3.2-7.2-7.2-7.2-2 0-3.8.8-5.1 2.1 1.1 1.9 1.8 4 1.8 6.3V38H44Z" fill="{color}" opacity=".72"/>
</svg>"""


def clock_svg(color: str) -> str:
    return f"""
<svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
  <circle cx="24" cy="24" r="18" stroke="{color}" stroke-width="1.8"/>
  <path d="M24 12v13l8 5" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


def metric_card(
    title: str,
    value: str,
    subtitle: str,
    color: str,
    icon_html: str = "",
    accent: str | None = None,
) -> str:
    accent_class = f" accent-{accent}" if accent else ""
    return f"""
<div class="metric-card{accent_class}">
  <div class="metric-title">{escape(title)} &nbsp;ⓘ</div>
  <div class="metric-value" style="color:{color}">{escape(value)}</div>
  <div class="metric-sub">{escape(subtitle)}</div>
  {icon_html}
</div>
"""


def noise_rows_html(p_mean: float, p_sd: float, p_joint: float) -> str:
    rows = [
        ("⌁", "Mean Noise-Likeness", p_mean),
        ("⌂", "SD Noise-Likeness", p_sd),
        ("⌬", "Joint Noise-Likeness", p_joint),
    ]
    output = ['<div class="noise-list">']
    for symbol, name, value in rows:
        pct = max(0.0, min(100.0, 100.0 * value))
        output.append(
            f"""
<div class="noise-row">
  <div class="noise-icon">{symbol}</div>
  <div>
    <div class="noise-name">{name}</div>
    <div class="progress"><span style="width:{pct:.1f}%"></span></div>
    <div class="noise-label">{likelihood_label(value)}</div>
  </div>
  <div class="noise-value">{pct:.0f}%</div>
</div>"""
        )
    output.append("</div>")
    return "".join(output)


def person_strip(target_pct: float, color: str) -> str:
    total = 8
    active = int(round(target_pct / 100.0 * total))
    dots = "".join(
        f'<span class="person-dot {"on" if i < active else ""}" style="--person-color:{color}"></span>'
        for i in range(total)
    )
    return f'<div class="people-line">{dots}</div>'


def outcome_row_html(row: dict[str, float], color: str, warm: bool = False) -> str:
    target = row["target_pct"]
    median = row["median_seconds"]
    low = row["central95_low_seconds"]
    high = row["central95_high_seconds"]
    warm_class = " warm" if warm else ""
    return f"""
<div class="outcome-row{warm_class}" style="--row-color:{color}">
  <div class="ring" style="--pct:{target:.0f};--ring:{color}"><b>{target:.0f}%</b></div>
  <div>
    {person_strip(target, color)}
    <div class="outcome-value">{fmt(median, 1)} <span style="font-size:.7rem">s</span></div>
    <div class="outcome-caption">Median time savings</div>
  </div>
  <div>
    <div class="range-label">95% Range</div>
    <div class="range-value">{interval_text(low, high, 1)} s</div>
    <div class="range-track"><span class="fill"></span><span class="knob"></span></div>
  </div>
</div>"""


def time_ranges_html(rows: list[dict[str, float | str]]) -> str:
    colors = [GREEN, "#48B17A", "#F4A51C", ORANGE, RED]
    output: list[str] = []
    max_value = max(
        [float(r["median_pct"]) for r in rows if math.isfinite(float(r["median_pct"]))] or [1.0]
    )
    for row, color in zip(rows, colors):
        pct = float(row["median_pct"])
        pct = pct if math.isfinite(pct) else 0.0
        width = 0.0 if max_value <= 0 else 100.0 * pct / max_value
        label = str(row["label"]).replace(" seconds", " s")
        output.append(
            f"""
<div class="time-range-row">
  <span class="range-dot" style="background:{color}"></span>
  <span>{escape(label)}</span>
  <div class="range-bar"><span style="width:{width:.1f}%;background:{color}"></span></div>
  <span class="range-pct">{pct:.0f}%</span>
</div>"""
        )
    return "".join(output)


# -----------------------------------------------------------------------------
# Plot builders
# -----------------------------------------------------------------------------
def _finite_bounds(*values: float) -> tuple[float, float]:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return -1.0, 1.0
    low, high = min(finite), max(finite)
    span = max(high - low, 0.5)
    return low - 0.10 * span, high + 0.10 * span


def interval_figure(
    effect50: tuple[float, float],
    effect95: tuple[float, float],
    noise50: tuple[float, float],
    noise95: tuple[float, float],
    effect_point: float,
    noise_point: float,
    x_title: str,
    include_zero: bool,
) -> go.Figure:
    xmin, xmax = _finite_bounds(*effect95, *noise95, effect_point, noise_point)
    if include_zero:
        xmin, xmax = min(xmin, 0.0), max(xmax, 0.0)
    fig = go.Figure()

    # Exactly two shades per distribution: outer 95%, inner 50%.
    shapes = [
        dict(type="rect", x0=effect95[0], x1=effect95[1], y0=0.62, y1=1.02, fillcolor=BLUE_95, line_width=0),
        dict(type="rect", x0=effect50[0], x1=effect50[1], y0=0.62, y1=1.02, fillcolor=BLUE_50, line_width=0),
        dict(type="rect", x0=noise95[0], x1=noise95[1], y0=-0.02, y1=0.38, fillcolor=PINK_95, line_width=0),
        dict(type="rect", x0=noise50[0], x1=noise50[1], y0=-0.02, y1=0.38, fillcolor=PINK_50, line_width=0),
    ]
    if include_zero:
        shapes.append(dict(type="line", x0=0, x1=0, y0=-0.14, y1=1.12, line=dict(color="#98A6B9", width=1, dash="dot")))
    fig.update_layout(shapes=shapes)
    fig.add_trace(go.Scatter(x=[effect_point], y=[0.82], mode="markers", marker=dict(size=8, color=BLUE, line=dict(width=1, color="#FFFFFF")), hovertemplate=f"Effect: %{{x:.3f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[noise_point], y=[0.18], mode="markers", marker=dict(size=8, color=PINK, line=dict(width=1, color="#FFFFFF")), hovertemplate=f"Noise-only: %{{x:.3f}}<extra></extra>"))

    fig.add_annotation(x=xmin, y=0.82, text="<b>Effect</b><br><span style='font-size:10px'>(includes noise)</span>", showarrow=False, xanchor="left", font=dict(color=BLUE, size=11))
    fig.add_annotation(x=xmin, y=0.18, text="<b>Noise-only</b>", showarrow=False, xanchor="left", font=dict(color=PINK, size=11))
    fig.add_annotation(
        x=1.02, y=0.82, xref="paper", yref="y", xanchor="left", showarrow=False, align="left",
        text=f"<b>50%</b>: {effect50[0]:.2f} – {effect50[1]:.2f}<br><b>95%</b>: {effect95[0]:.2f} – {effect95[1]:.2f}",
        font=dict(color=BLUE, size=10),
    )
    fig.add_annotation(
        x=1.02, y=0.18, xref="paper", yref="y", xanchor="left", showarrow=False, align="left",
        text=f"<b>50%</b>: {noise50[0]:.2f} – {noise50[1]:.2f}<br><b>95%</b>: {noise95[0]:.2f} – {noise95[1]:.2f}",
        font=dict(color=PINK, size=10),
    )

    fig.update_layout(
        height=198,
        margin=dict(l=8, r=128, t=5, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hovermode="closest",
        font=dict(family="Arial Narrow, Roboto Condensed, Arial", color=NAVY, size=11),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=12)),
            range=[xmin, xmax],
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="#AAB5C5",
            ticks="outside",
            tickcolor="#AAB5C5",
        ),
        yaxis=dict(range=[-0.18, 1.16], visible=False, fixedrange=True),
    )
    return fig


def add_band(
    fig: go.Figure,
    x: np.ndarray,
    summary: dict[str, np.ndarray],
    line_color: str,
    fill50: str,
    fill95: str,
    prefix: str,
    show_legend: bool,
) -> None:
    fig.add_trace(go.Scatter(x=x, y=100 * summary["central95_high"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=prefix))
    fig.add_trace(go.Scatter(x=x, y=100 * summary["central95_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor=fill95, name=f"{prefix} 95% CI", hoverinfo="skip", showlegend=show_legend, legendgroup=prefix, legendrank=3 if prefix == "Effect" else 6))
    fig.add_trace(go.Scatter(x=x, y=100 * summary["central50_high"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=prefix))
    fig.add_trace(go.Scatter(x=x, y=100 * summary["central50_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor=fill50, name=f"{prefix} 50% CI", hoverinfo="skip", showlegend=show_legend, legendgroup=prefix, legendrank=2 if prefix == "Effect" else 5))
    fig.add_trace(go.Scatter(x=x, y=100 * summary["median"], mode="lines", line=dict(color=line_color, width=1.7), name=f"{prefix} median", hovertemplate="%{y:.1f}%<extra></extra>", showlegend=show_legend, legendgroup=prefix, legendrank=1 if prefix == "Effect" else 4))


def population_figure(
    effect_mean: np.ndarray,
    effect_sd: np.ndarray,
    noise_mean: np.ndarray,
    noise_sd: np.ndarray,
    baseline_vo2: float,
    marker_pcts: tuple[float, ...],
    relative: bool,
    show_legend: bool,
) -> go.Figure:
    display_x = np.geomspace(0.125, 5.0, 150)
    if relative:
        thresholds = baseline_vo2 * display_x / 100.0
        thresholds[0] = 0.0
        marker_x = list(marker_pcts)
        x_title = "Metabolic Saving (%)"
    else:
        thresholds = display_x.copy()
        thresholds[0] = 0.0
        marker_x = [baseline_vo2 * pct / 100.0 for pct in marker_pcts]
        x_title = "Metabolic Saving (ml/kg/min)"

    effect_summary = summarize_columns(population_survival(effect_mean, effect_sd, thresholds))
    noise_summary = summarize_columns(population_survival(noise_mean, noise_sd, thresholds))

    fig = go.Figure()
    # 95% bands first, then 50%, then lines. This keeps the inner bands readable.
    add_band(fig, display_x, effect_summary, BLUE, BLUE_50, BLUE_95, "Effect", show_legend)
    add_band(fig, display_x, noise_summary, PINK, PINK_50, PINK_95, "Noise-only", show_legend)

    for pct, x in zip(marker_pcts, marker_x):
        if 0.125 <= x <= 5.0:
            fig.add_vline(x=x, line=dict(color="#AAB5C5", width=1, dash="dot"))
            fig.add_annotation(x=x, y=103, text=f"<b>{pct:g}%</b>", showarrow=False, font=dict(color=GREEN, size=10), yanchor="bottom")

    fig.update_layout(
        height=300 if not show_legend else 330,
        margin=dict(l=50, r=12, t=25, b=78 if show_legend else 42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(family="Arial Narrow, Roboto Condensed, Arial", color=NAVY, size=11),
        xaxis=dict(
            type="log",
            range=[math.log10(0.125), math.log10(5.0)],
            tickmode="array",
            tickvals=[0.125, 0.25, 0.5, 1, 2, 4, 5],
            ticktext=["0.125", "0.25", "0.5", "1", "2", "4", "5"],
            title=dict(text=x_title, font=dict(size=12)),
            showgrid=False,
            showline=True,
            linecolor="#AAB5C5",
            ticks="outside",
            tickcolor="#AAB5C5",
        ),
        yaxis=dict(
            range=[0, 105],
            tickvals=[0, 25, 50, 75, 100],
            title=dict(text="Population benefiting (%)", font=dict(size=12)),
            gridcolor=GRID,
            zeroline=False,
            showline=True,
            linecolor="#AAB5C5",
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.26,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
            traceorder="grouped",
        ),
    )
    return fig


def benefit_from_time_saving(seconds: float, s: Scenario, cfg: Config) -> float:
    baseline_speed_ms = s.baseline_speed_kmh / 3.6
    distance_m = cfg.distance_km * 1000.0
    baseline_time = distance_m / baseline_speed_ms
    improved_time = baseline_time - seconds
    if improved_time <= 0:
        return math.nan
    improved_speed_ms = distance_m / improved_time
    return float(kipp_vo2(improved_speed_ms, cfg) - kipp_vo2(baseline_speed_ms, cfg))


# -----------------------------------------------------------------------------
# Input panel
# -----------------------------------------------------------------------------
left_col, workspace = st.columns([0.165, 0.835], gap="small")

with left_col:
    with st.container(border=True, key="left-panel"):
        st.html('<div class="left-title">Observed scenario <span class="chevron">⌃</span></div>')
        mean = st.number_input(
            "Mean of individual differences (ml/kg/min)",
            value=0.40,
            step=0.05,
            format="%.2f",
            help="Positive values represent a physiological benefit.",
        )
        sd = st.number_input(
            "SD of individual differences (ml/kg/min)",
            min_value=0.01,
            value=0.80,
            step=0.05,
            format="%.2f",
        )
        error_sd = st.number_input(
            "Measurement-error SD (ml/kg/min)",
            min_value=0.01,
            value=0.70,
            step=0.05,
            format="%.2f",
        )
        n = st.number_input("Sample size", min_value=3, max_value=1000, value=12, step=1)

        st.html('<div class="left-divider"></div><div class="left-title">Performance translation <span class="chevron">⌃</span></div>')
        distance_key = st.selectbox(
            "Distance",
            list(DISTANCE_OPTIONS),
            format_func=lambda key: DISTANCE_OPTIONS[key][0],
        )
        baseline_speed = st.number_input(
            "Baseline speed (km/h)", min_value=1.0, value=21.10, step=0.10, format="%.2f"
        )
        baseline_vo2 = st.number_input(
            "Baseline Oxygen Uptake (ml/kg/min)",
            min_value=0.01,
            value=70.00,
            step=0.50,
            format="%.2f",
        )
        marker_pcts = st.multiselect(
            "Set Benefit Markers",
            options=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
            default=[1.0, 2.0],
            max_selections=2,
            format_func=lambda value: f"{value:.1f}%",
        )
        if len(marker_pcts) < 2:
            st.caption("Select two benefit markers for the two summary tiles.")

        st.html('<div class="left-divider"></div><div class="left-title">Target setting <span class="chevron">⌃</span></div>')
        mode = st.segmented_control(
            "Select mode",
            options=["Certainty mode", "Time-saving target"],
            default="Certainty mode",
            width="stretch",
        )
        certainty = st.slider(
            "Result: from 5% to 95% certainty",
            min_value=5,
            max_value=95,
            value=80,
            step=1,
        )
        st.html('<div class="or-line">OR</div>')
        target_seconds = st.number_input(
            "Target median time saving (s)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            format="%.2f",
            disabled=mode != "Time-saving target",
        )
        st.html('<div class="helper">95% CI around the target is computed automatically.</div>')


# -----------------------------------------------------------------------------
# Analysis
# -----------------------------------------------------------------------------
distance_name, distance_km = DISTANCE_OPTIONS[distance_key]
markers = tuple(sorted(float(v) for v in marker_pcts))
if not markers:
    markers = (1.0, 2.0)
elif len(markers) == 1:
    markers = (markers[0], 2.0 if markers[0] != 2.0 else 1.0)

cfg = Config(
    draws=50_000,
    seed=12_345,
    distance_name=distance_name,
    distance_km=distance_km,
    metabolic_threshold_pcts=markers,
    population_targets=(0.50, 0.67, 0.80, 0.95),
)
scenario = Scenario(
    mean=float(mean),
    sd=float(sd),
    error_sd=float(error_sd),
    n=int(n),
    baseline_speed_kmh=float(baseline_speed),
    baseline_vo2=float(baseline_vo2),
)

try:
    validate(scenario, cfg)
except ValueError as exc:
    st.error(str(exc))
    st.stop()


@st.cache_data(show_spinner=False)
def calculate(s: Scenario, c: Config):
    effect_rng = np.random.default_rng(c.seed)
    noise_rng = np.random.default_rng(c.seed + 1)
    effect_mean_draws, effect_sd_draws = draw_population_parameters(
        s.mean, s.sd, s.n, c.draws, effect_rng
    )
    noise_mean_draws, noise_sd_draws = draw_noise_statistics(
        s.error_sd, s.n, c.draws, noise_rng
    )
    repeated = repeated_study_intervals(s.mean, s.sd, s.n)
    noise = noise_reference_intervals(s.error_sd, s.n)
    likeness = analytic_noise_likeness(s.mean, s.sd, s.error_sd, s.n)
    significance = one_sided_ttest_significance_probability(
        s.mean, s.sd, s.n, c.one_sided_alpha
    )
    metabolic = metabolic_threshold_results(
        s, c, effect_mean_draws, effect_sd_draws, noise_mean_draws, noise_sd_draws
    )
    inverse = inverse_target_results(s, c, effect_mean_draws, effect_sd_draws)
    ranges = time_range_results(s, c, effect_mean_draws, effect_sd_draws)
    return (
        effect_mean_draws,
        effect_sd_draws,
        noise_mean_draws,
        noise_sd_draws,
        repeated,
        noise,
        likeness,
        significance,
        metabolic,
        inverse,
        ranges,
    )


(
    effect_mean_draws,
    effect_sd_draws,
    noise_mean_draws,
    noise_sd_draws,
    repeated,
    noise,
    likeness,
    significance,
    metabolic_rows,
    inverse_rows,
    range_rows,
) = calculate(scenario, cfg)

p_mean, p_sd, p_joint = likeness
replication_probability = float(significance["probability"])
metabolic_by_threshold = {float(row["threshold_pct"]): row for row in metabolic_rows}

# Target-mode outputs for the two top-right summary cards.
if mode == "Time-saving target":
    benefit_target = benefit_from_time_saving(float(target_seconds), scenario, cfg)
    if math.isfinite(benefit_target):
        probability_draws = population_survival(
            effect_mean_draws,
            effect_sd_draws,
            np.asarray([benefit_target]),
        )[:, 0]
        target_summary = summarize_vector(probability_draws)
        conservative_value = 100.0 * target_summary["central95_low"]
        optimistic_value = 100.0 * target_summary["central95_high"]
    else:
        conservative_value = optimistic_value = math.nan
    outcome_unit = "%"
    conservative_sub = "Lower 95% population bound"
    optimistic_sub = "Upper 95% population bound"
else:
    target_cfg = replace(cfg, population_targets=(float(certainty) / 100.0,))
    target_row = inverse_target_results(
        scenario, target_cfg, effect_mean_draws, effect_sd_draws
    )[0]
    conservative_value = target_row["central95_low_seconds"]
    optimistic_value = target_row["central95_high_seconds"]
    outcome_unit = "s"
    conservative_sub = "Lower 95% bound"
    optimistic_sub = "Upper 95% bound"


# -----------------------------------------------------------------------------
# Desktop dashboard
# -----------------------------------------------------------------------------
with workspace:
    st.html(
        """
<div class="app-header">
  <div class="brand-wrap">
    <div class="dot-logo">"""
        + "".join("<span></span>" for _ in range(16))
        + """</div>
    <div class="brand">BIOFERENCE</div>
    <div class="tagline">Population-Level Performance Intelligence</div>
  </div>
  <div class="logo-tail">"""
        + "".join("<i></i>" for _ in range(12))
        + """</div>
</div>"""
    )

    top_group_1, top_group_2, top_group_3 = st.columns(
        [1.06, 1.16, 1.02], gap="small", vertical_alignment="top"
    )

    with top_group_1:
        t11, t12 = st.columns(2, gap="small")
        with t11:
            st.html(
                metric_card(
                    "Joint Noise Attribution",
                    f"{100*p_joint:.0f}%",
                    f"{likelihood_label(p_joint)} noise attribution",
                    BLUE,
                    f'<div class="metric-icon">{shield_svg()}</div>',
                )
            )
        with t12:
            st.html(
                metric_card(
                    "Expected Replications",
                    f"{100*replication_probability:.0f}%",
                    replication_label(replication_probability),
                    GREEN,
                    dot_grid(replication_probability),
                )
            )

    with top_group_2:
        t21, t22 = st.columns(2, gap="small")
        for col, marker in zip((t21, t22), markers[:2]):
            row = metabolic_by_threshold.get(marker)
            if row is None:
                value = low = high = math.nan
            else:
                value = float(row["median_pct"])
                low = float(row["central95_low_pct"])
                high = float(row["central95_high_pct"])
            with col:
                st.html(
                    metric_card(
                        f"Population Benefiting (≥{marker:g}%)",
                        f"{fmt(value, 0)}%",
                        f"Central 95%: {fmt(low, 0)}% – {fmt(high, 0)}%",
                        GREEN,
                        f'<div class="metric-icon">{people_svg(GREEN)}</div>',
                    )
                )

    with top_group_3:
        t31, t32 = st.columns(2, gap="small")
        with t31:
            st.html(
                metric_card(
                    "Conservative Outcome",
                    f"{fmt(conservative_value, 1)} {outcome_unit}",
                    conservative_sub,
                    RED,
                    f'<div class="metric-icon">{clock_svg(RED)}</div>',
                    accent="red",
                )
            )
        with t32:
            st.html(
                metric_card(
                    "Optimistic Outcome",
                    f"{fmt(optimistic_value, 1)} {outcome_unit}",
                    optimistic_sub,
                    BLUE,
                    f'<div class="metric-icon">{clock_svg(BLUE)}</div>',
                    accent="blue",
                )
            )

    main_1, main_2, main_3 = st.columns(
        [1.06, 1.16, 1.02], gap="small", vertical_alignment="top"
    )

    with main_1:
        with st.container(border=True, key="sampling-card"):
            st.html('<div class="card-heading">Sampling Uncertainty &amp; Noise Likeness &nbsp;ⓘ</div>')
            st.html('<div class="section-title" style="text-transform:none;margin-top:.35rem">Observed Mean</div>')
            mean_fig = interval_figure(
                effect50=(repeated["mean_low_50"], repeated["mean_high_50"]),
                effect95=(repeated["mean_low_95"], repeated["mean_high_95"]),
                noise50=(noise["mean_low_50"], noise["mean_high_50"]),
                noise95=(noise["mean_low_95"], noise["mean_high_95"]),
                effect_point=scenario.mean,
                noise_point=0.0,
                x_title="Mean of individual differences (ml/kg/min)",
                include_zero=True,
            )
            st.plotly_chart(mean_fig, width="stretch", theme=None, config={"displayModeBar": False})

            st.html('<div class="section-title" style="text-transform:none;margin-top:-.2rem">Observed SD</div>')
            sd_fig = interval_figure(
                effect50=(repeated["sd_low_50"], repeated["sd_high_50"]),
                effect95=(repeated["sd_low_95"], repeated["sd_high_95"]),
                noise50=(noise["sd_low_50"], noise["sd_high_50"]),
                noise95=(noise["sd_low_95"], noise["sd_high_95"]),
                effect_point=scenario.sd,
                noise_point=scenario.error_sd,
                x_title="SD of individual differences (ml/kg/min)",
                include_zero=False,
            )
            st.plotly_chart(sd_fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.html(noise_rows_html(p_mean, p_sd, p_joint))

    with main_2:
        with st.container(border=True, key="population-card"):
            st.html('<div class="card-heading">% Population Benefiting From Metabolic Saving &nbsp;ⓘ</div>')
            absolute_fig = population_figure(
                effect_mean_draws,
                effect_sd_draws,
                noise_mean_draws,
                noise_sd_draws,
                scenario.baseline_vo2,
                markers,
                relative=False,
                show_legend=False,
            )
            st.plotly_chart(absolute_fig, width="stretch", theme=None, config={"displayModeBar": False})
            relative_fig = population_figure(
                effect_mean_draws,
                effect_sd_draws,
                noise_mean_draws,
                noise_sd_draws,
                scenario.baseline_vo2,
                markers,
                relative=True,
                show_legend=True,
            )
            st.plotly_chart(relative_fig, width="stretch", theme=None, config={"displayModeBar": False})

    with main_3:
        with st.container(border=True, key="outcomes-card"):
            st.html('<div class="card-heading">Expected Performance Outcomes &nbsp;ⓘ</div>')
            st.html('<div class="card-subtitle">Estimated time savings for different population targets</div>')
            outcome_colors = [GREEN, BLUE, BLUE, ORANGE]
            for row, color in zip(inverse_rows, outcome_colors):
                st.html(outcome_row_html(row, color, warm=row["target_pct"] >= 95.0))

        with st.container(border=True, key="ranges-card"):
            st.html('<div class="card-heading">Time-Saving Ranges &nbsp;ⓘ</div>')
            st.html('<div class="card-subtitle">Estimated Population for different time saving targets</div>')
            st.html(time_ranges_html(range_rows))

