"""Toronto air-quality outlook: forecasts, the chance of a poor-air day, and the evidence."""

import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from airquality.aqi import category
from airquality.dashboard_data import (
    ROOT,
    MODEL_LABELS,
    load_bundle,
    freshness,
    observed_series,
    toronto_time,
)

MIN_LIVE_PAIRS = 30
RELEASE = json.loads((ROOT / "reports/model/run.json").read_text())
PRIMARY = RELEASE["selected_config"]["name"]
CHALLENGER = "boosting_forecast_cams"
DECISIONS = json.loads((ROOT / "reports/decisions/summary.json").read_text())
CUTOFFS = DECISIONS["alert_cutoffs"]
MODEL_LABELS = {**MODEL_LABELS, PRIMARY: "Primary model"}


def advice(row):
    """Plain-language guidance from the two exceedance probabilities."""
    if row.get("p_unhealthy_sensitive", 0) >= CUTOFFS["unhealthy_sensitive"]:
        return "Unhealthy-air alert: sensitive groups should plan to stay indoors"
    if row.get("p_moderate", 0) >= CUTOFFS["moderate"]:
        return "Heads-up: air may be Moderate; sensitive people take it easier"
    return "No elevated-AQI flag; check official updates"


st.set_page_config(
    page_title="Toronto AQI Observatory",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(
    """<style>
.block-container{max-width:1440px;padding-top:2rem;padding-bottom:2rem}
h1{font-size:2.7rem!important;letter-spacing:-.055em;font-weight:750!important}
h2{letter-spacing:-.025em} h3{letter-spacing:-.02em}
[data-testid="stMetric"]{background:white;border:1px solid #e1e9ec;border-radius:14px;padding:20px}
[data-testid="stMetricLabel"]{color:#52707a}
[data-testid="stMetricValue"]{font-size:2rem}
[data-testid="stSidebar"]{border-right:1px solid #e1e9ec}
.eyebrow{color:#167466;font-size:.76rem;font-weight:750;letter-spacing:.14em;margin-bottom:12px}
.subhead{color:#58707a;font-size:1.04rem;max-width:760px;line-height:1.6}
.footnote{font-size:.78rem;color:#667f89;line-height:1.6}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300, show_spinner=False)
def reports(published):
    return load_bundle(published)


@st.cache_data(show_spinner=False)
def historical_snapshot():
    return pd.read_csv(
        ROOT / "data/processed/daily_aqi_latest.csv", parse_dates=["Date"]
    )


def style_chart(fig, height=390):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=20, t=20, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font=dict(family="Arial", color="#26434e"),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.13, x=0),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#edf1f3", zeroline=False),
        hoverlabel=dict(bgcolor="white"),
    )
    return fig


def forecast_chart(primary, challenger, observed, intervals, compare):
    fig = go.Figure()
    context = observed.loc[
        observed.Date >= primary.origin.iloc[0] - pd.Timedelta(days=21)
    ]
    fig.add_trace(
        go.Scatter(
            x=context.Date,
            y=context.AQI,
            name="Observed AQI",
            mode="lines",
            line=dict(color="#81959e", width=2),
            connectgaps=False,
        )
    )
    if (
        intervals
        and {"lower_AQI", "upper_AQI"} <= set(primary)
        and primary.lower_AQI.notna().all()
    ):
        fig.add_trace(
            go.Scatter(
                x=primary.Date,
                y=primary.upper_AQI,
                mode="lines",  # no default-coloured markers on the band edges
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=primary.Date,
                y=primary.lower_AQI,
                fill="tonexty",
                fillcolor="rgba(22,116,102,.13)",
                mode="lines",
                line=dict(width=0),
                name="Likely range (90%)",
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=primary.Date,
            y=primary.predicted_AQI,
            name="Forecast",
            mode="lines+markers",
            line=dict(color="#167466", width=3),
            marker=dict(size=8),
            hovertemplate="%{y:.1f} AQI<extra></extra>",
        )
    )
    if compare and not challenger.empty:
        fig.add_trace(
            go.Scatter(
                x=challenger.Date,
                y=challenger.predicted_AQI,
                name="Weather-aware challenger",
                mode="lines+markers",
                line=dict(color="#ca8a33", width=2, dash="dot"),
            )
        )
    fig.add_hline(
        y=50,
        line_color="#b5c9c3",
        line_dash="dot",
        annotation_text="Good / Moderate",
        annotation_position="top left",
    )
    fig.add_vline(
        x=primary.origin.iloc[0].timestamp() * 1000,
        line_dash="dash",
        line_color="#c1cdd2",
    )
    fig.update_yaxes(title="AQI points", rangemode="tozero")
    return style_chart(fig)


with st.sidebar:
    st.markdown("### 🌿 Toronto AQI")
    st.caption("OBSERVATORY · TORONTO WEST")
    offline = os.environ.get("AQI_DASHBOARD_OFFLINE") == "1"
    source = st.radio(
        "Report source",
        ["Latest published reports", "Bundled snapshot"],
        index=1 if offline else 0,
    )
    if st.button("Refresh reports", width="stretch"):
        reports.clear()
        st.rerun()
    st.caption(
        "Refreshes displayed reports. Forecasts are generated automatically twice daily."
    )
    st.divider()
    horizon = st.slider("Days to display", min_value=1, max_value=7, value=7)
    show_interval = st.toggle("Show uncertainty band", value=True)
    show_challenger = st.toggle("Compare smoke-aware challenger", value=False)
    st.divider()
    st.caption(
        "Toronto West · 125 Resources Road\n\nEPA 2024 · four-pollutant reconstruction\n\nPrimary model · gradient boosting with weather forecasts"
    )
    st.link_button(
        "Source code & methodology",
        "https://github.com/AhmedOT22/Air-Quality-Forecasting",
        width="stretch",
    )

try:
    with st.spinner("Reading forecast reports…"):
        bundle = reports(source == "Latest published reports")
except (OSError, ValueError, KeyError) as error:
    st.error(f"Forecast reports cannot be loaded: {error}")
    st.stop()

st.markdown(
    '<div class="eyebrow">ENVIRONMENTAL INTELLIGENCE / TORONTO WEST</div>',
    unsafe_allow_html=True,
)
st.title("Toronto air quality outlook")
st.markdown(
    '<p class="subhead">Seven-day forecasts for Toronto West, with uncertainty estimates and performance tracked against observations.</p>',
    unsafe_allow_html=True,
)
state, reason = freshness(bundle)
status = bundle["status"]
if state != "Current forecast":
    st.warning(
        f"{state} · {reason} The figures and downloads below are from an archived "
        "forecast issuance, not a current outlook."
    )
else:
    st.caption(
        f"● {state}  ·  Updated {toronto_time(status['attempted_at'])}  ·  {bundle['source']}"
    )
for warning in bundle["warnings"]:
    st.warning(warning)

forecast = bundle["forecast"]
primary_name = PRIMARY
if not forecast.model.eq(PRIMARY).any():
    # A ledger published before the current model release: show what it holds.
    primary_name = forecast.model.loc[~forecast.model.eq(CHALLENGER)].iloc[0]
    st.warning(
        "The published forecast predates the current model release; "
        "showing the earlier model until the next refresh."
    )
primary = (
    forecast.loc[forecast.model.eq(primary_name)].sort_values("horizon").head(horizon)
)
challenger = (
    forecast.loc[forecast.model.eq(CHALLENGER)].sort_values("horizon").head(horizon)
)
has_chance = "p_moderate" in primary and primary.p_moderate.notna().all()
if primary.empty:
    st.error("The primary forecast is unavailable.")
    st.stop()
history = historical_snapshot()
observed = observed_series(bundle, history)
next_row = primary.iloc[0]
peak = primary.loc[primary.predicted_AQI.idxmax()]
metrics = bundle.get("metrics", pd.DataFrame())
scored = int(status.get("prospective_scores", 0))
a, b, c, d = st.columns(4)
is_current = state == "Current forecast"
a.metric(
    f"{'Forecast' if is_current else 'Archived forecast'} · {next_row.Date:%b %d}",
    f"{next_row.predicted_AQI:.0f}",
    category(int(np.floor(next_row.predicted_AQI + 0.5))),
    delta_color="off",
)
b.metric(
    "Highest this week" if is_current else "Highest in archived outlook",
    f"{peak.predicted_AQI:.0f}",
    f"{peak.Date:%a, %b %d}",
    delta_color="off",
)
if has_chance:
    flagged = (primary.p_moderate >= CUTOFFS["moderate"]) | (
        primary.p_unhealthy_sensitive >= CUTOFFS["unhealthy_sensitive"]
    )
    c.metric(
        f"{'Chance' if is_current else 'Archived chance'} above 50 · {next_row.Date:%b %d}",
        f"{next_row.p_moderate:.0%}",
        "Moderate or worse",
        delta_color="off",
    )
    d.metric(
        "Days flagged" if is_current else "Archived days flagged",
        f"{int(flagged.sum())} of {len(primary)}",
        "Heads-up or alert",
        delta_color="off",
    )
else:
    c.metric(
        "Forecast made after",
        f"{next_row.origin:%b %d}",
        f"{next_row.origin:%Y} · last complete day",
        delta_color="off",
    )
    d.metric("Forecasts scored so far", f"{scored:,}", "Live record", delta_color="off")

outlook, observations, performance, method = st.tabs(
    ["Outlook", "Observed history", "How reliable is it?", "About the model"]
)
with outlook:
    st.subheader(
        "The upcoming outlook"
        if state == "Current forecast"
        else "Published forecast snapshot"
    )
    st.caption(
        f"Green line: forecast made after {next_row.origin:%b %d}. Shading: the range the real value should fall in 9 days out of 10. Dashed line: last complete day of data."
    )
    st.plotly_chart(
        forecast_chart(primary, challenger, observed, show_interval, show_challenger),
        width="stretch",
        config={"displayModeBar": False},
    )
    left = st.container()
    with left:
        table = primary[["Date", "predicted_AQI"]].copy()
        table["Category"] = table.predicted_AQI.map(
            lambda v: category(int(np.floor(v + 0.5)))
        )
        if {"lower_AQI", "upper_AQI"} <= set(primary):
            table["Likely range"] = [
                f"{low:.0f}–{high:.0f}"
                for low, high in zip(primary.lower_AQI, primary.upper_AQI)
            ]
        if has_chance:
            table["Chance above 50"] = primary.p_moderate.to_numpy() * 100
            table["Chance above 100"] = primary.p_unhealthy_sensitive.to_numpy() * 100
            table["What to do"] = primary.apply(advice, axis=1).to_numpy()
        table = table.rename(columns={"Date": "Day", "predicted_AQI": "Forecast AQI"})
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Forecast AQI": st.column_config.NumberColumn(format="%.0f"),
                "Chance above 50": st.column_config.ProgressColumn(
                    format="%.0f%%", min_value=0, max_value=100
                ),
                "Chance above 100": st.column_config.NumberColumn(format="%.0f%%"),
                "Day": st.column_config.DateColumn(format="ddd, MMM D"),
            },
        )
        coverage = pd.read_csv(ROOT / "reports/uncertainty/calibration.csv")
        st.caption(
            f"A day is flagged when the chance of AQI above 50 reaches {CUTOFFS['moderate']:.0%}, "
            f"or above 100 reaches {CUTOFFS['unhealthy_sensitive']:.0%}. In 2026 back-testing the "
            f"likely range held {coverage.observed_coverage.min():.0%}–{coverage.observed_coverage.max():.0%} "
            "of outcomes. Sudden wildfire smoke can arrive with little warning."
        )
    st.caption(
        "AQI scale: 0–50 Good · 51–100 Moderate · 101–150 Unhealthy for sensitive groups · "
        "151–200 Unhealthy · 201–300 Very unhealthy · 301+ Hazardous"
    )
    st.caption(
        "The first day is issued the same morning, so it is left out of the live track record. The smoke-aware challenger is experimental and never replaces the main forecast automatically."
    )
    st.download_button(
        "Download displayed forecasts" if is_current else "Download archived forecasts",
        primary.to_csv(index=False),
        "toronto-aqi-forecast.csv",
        "text/csv",
    )
    if show_challenger and challenger.empty:
        st.warning(
            "The experimental challenger is unavailable for this issuance. The primary forecast is retained."
        )
with observations:
    st.subheader("How air quality has changed")
    st.caption(
        "Historical context combines the frozen daily dataset with subsequently recorded observations. Gaps remain visible; values are not interpolated."
    )
    window = st.selectbox(
        "History window", ["Last 90 days", "Last year", "All data since 2020"]
    )
    stop = observed.Date.max()
    start = (
        stop - pd.Timedelta(days=90 if window == "Last 90 days" else 365)
        if window != "All data since 2020"
        else observed.Date.min()
    )
    view = (
        observed.loc[observed.Date >= start]
        .set_index("Date")
        .reindex(pd.date_range(start.normalize(), stop, freq="D"))
    )
    fig = go.Figure(
        go.Scatter(
            x=view.index,
            y=view.AQI,
            name="Observed AQI",
            mode="lines",
            connectgaps=False,
            line=dict(color="#167466", width=1.8),
        )
    )
    fig.update_yaxes(title="AQI points")
    st.plotly_chart(style_chart(fig), width="stretch", config={"displayModeBar": False})
    st.caption(
        f"Latest available daily observation: {stop:%b %d, %Y}. Daily AQI is delayed because ozone windows include next-morning readings."
    )
    component = st.selectbox(
        "Pollutant detail", ["PM2.5", "Ozone", "Nitrogen dioxide", "Sulphur dioxide"]
    )
    column = {
        "PM2.5": "PM25_AQI",
        "Ozone": "O3_AQI",
        "Nitrogen dioxide": "NO2_AQI",
        "Sulphur dioxide": "SO2_AQI",
    }[component]
    detail = history.loc[history.Date >= start, ["Date", column]].set_index("Date")
    st.line_chart(
        detail.rename(columns={column: f"{component} sub-index"}),
        color="#527c91",
        height=230,
    )
    st.caption(
        f"Component detail uses the frozen snapshot through {history.Date.max():%b %d, %Y}; it is an AQI sub-index, not pollutant concentration."
    )
with performance:
    st.subheader("How reliable is the outlook?")
    st.markdown("**Live track record**")
    if metrics.empty:
        st.info(
            "Waiting for observed outcomes. Predictions are recorded now; genuine prospective scores appear only after their target AQI becomes available. No live accuracy is claimed yet."
        )
    else:
        # Accuracy from a handful of overlapping forecasts is noise, not evidence.
        mature = metrics.loc[metrics.n >= MIN_LIVE_PAIRS]
        if mature.empty:
            st.info(
                f"{int(metrics.n.max())} of {MIN_LIVE_PAIRS} scored forecasts collected for the "
                "best-covered horizon. Live accuracy is shown once a horizon reaches "
                f"{MIN_LIVE_PAIRS} matured forecast/observation pairs."
            )
        else:
            st.caption(
                "First-issued forecasts scored after the actual observation matures. "
                "The numbers above each bar show the sample size."
            )
            fig = go.Figure()
            for name, color in [
                (PRIMARY, "#167466"),
                (CHALLENGER, "#ca8a33"),
            ]:
                values = mature.loc[mature.model.eq(name)].sort_values("horizon")
                if values.empty:
                    continue
                fig.add_trace(
                    go.Bar(
                        x=values.horizon,
                        y=values.MAE,
                        name=MODEL_LABELS.get(name, name),
                        marker_color=color,
                        text=[f"n={n}" for n in values.n],
                        textposition="outside",
                        hovertemplate="Horizon %{x} days<br>MAE %{y:.1f} AQI points<extra>%{fullData.name}</extra>",
                    )
                )
            fig.update_layout(
                barmode="group", legend=dict(orientation="h", y=1.15), bargap=0.3
            )
            fig.update_xaxes(title="Forecast horizon (days)", dtick=1)
            fig.update_yaxes(
                title="Mean absolute error · AQI points", rangemode="tozero"
            )
            st.plotly_chart(
                style_chart(fig, 350), width="stretch", config={"displayModeBar": False}
            )
            st.caption(
                "Lower error is better. Comparisons are descriptive, not evidence of "
                "statistical superiority; sample sizes differ across horizons."
            )
            with st.expander("Detailed prospective scores and baseline comparisons"):
                st.dataframe(
                    mature.rename(
                        columns={"MAE": "MAE · AQI points", "RMSE": "RMSE · AQI points"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
        pending = metrics.loc[metrics.n < MIN_LIVE_PAIRS]
        if not mature.empty and not pending.empty:
            st.caption(
                f"{len(pending)} model/horizon rows have fewer than {MIN_LIVE_PAIRS} "
                "scored pairs and are not shown yet."
            )
        rolling = bundle.get("rolling", pd.DataFrame())
        if not rolling.empty and not mature.empty:
            with st.expander("Latest 30 scored dates per model and horizon"):
                st.dataframe(rolling, hide_index=True, width="stretch")
    alerts = bundle.get("alerts", {}).get("alerts", [])
    for alert in alerts:
        st.warning(
            f"{MODEL_LABELS.get(alert['model'], alert['model'])} · horizon {alert['horizon']}: {alert['reason'].replace('_', ' ')}"
        )
    st.divider()
    st.markdown(f"**Retrospective evaluation on {RELEASE['test_year']}**")
    st.caption(
        "Model selection used 2024–2025, with all candidates scored on matching "
        f"{RELEASE['test_year']} dates. Earlier design experiments inspected the test "
        "year, so this is not a perfectly blind holdout."
    )
    backtest = pd.read_csv(ROOT / "reports/model/test_metrics.csv")
    fig = go.Figure()
    for model, label, color, dash in [
        (PRIMARY, "This model", "#167466", "solid"),
        ("ridge_history", "Previous model", "#81959e", "solid"),
        ("persistence", "Naive: same as latest day", "#ca8a33", "solid"),
        (CHALLENGER, "With CAMS smoke forecast (upper bound)", "#167466", "dot"),
    ]:
        group = backtest.loc[backtest.model.eq(model)]
        fig.add_trace(
            go.Scatter(
                x=group.horizon,
                y=group.MAE,
                name=label,
                mode="lines+markers",
                line=dict(color=color, dash=dash, width=3 if model == PRIMARY else 2),
                hovertemplate="%{y:.1f} AQI points<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(legend=dict(orientation="h"))
    fig.update_xaxes(title="Days ahead", dtick=1)
    fig.update_yaxes(title="Average error · AQI points", rangemode="tozero")
    st.plotly_chart(
        style_chart(fig, 340), width="stretch", config={"displayModeBar": False}
    )
    st.markdown("**How good are the flags?**")
    alert_scores = pd.read_csv(ROOT / "reports/decisions/alerts.csv")
    chosen = alert_scores.loc[
        alert_scores.chosen & alert_scores.year.eq(DECISIONS["evaluation_year"])
    ]
    moderate = chosen.loc[chosen.event.eq("moderate")]
    spikes = chosen.loc[chosen.event.eq("unhealthy_sensitive")]
    left, right = st.columns(2)
    left.metric(
        "Moderate-or-worse days flagged in advance",
        f"{moderate.hits.sum() / moderate.event_days.sum():.0%}",
        f"{moderate.hits.sum() / moderate.alerts.sum():.0%} of flags were right",
        delta_color="off",
    )
    day_one = spikes.loc[spikes.horizon.eq(1)].iloc[0]
    right.metric(
        "Days above 100 flagged one day ahead",
        f"{day_one.hits} of {day_one.event_days}",
        f"{int(spikes.loc[spikes.horizon.gt(1), 'hits'].sum())} flagged two or more days ahead",
        delta_color="off",
    )
    st.caption(
        f"{DECISIONS['evaluation_year']} back-test, all horizons pooled for the first figure. "
        "Flags catch most Moderate days at the cost of false alarms; days above 100 are "
        "rare and are only caught the day before, because smoke arrives suddenly."
    )
    with st.expander("Scores by days ahead"):
        st.dataframe(
            moderate[
                [
                    "horizon",
                    "event_days",
                    "hits",
                    "misses",
                    "false_alarms",
                    "recall",
                    "precision",
                ]
            ].rename(
                columns={
                    "horizon": "Days ahead",
                    "event_days": "Days above 50",
                    "hits": "Flagged",
                    "misses": "Missed",
                    "false_alarms": "False alarms",
                    "recall": "Share caught",
                    "precision": "Share of flags right",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Share caught": st.column_config.NumberColumn(format="percent"),
                "Share of flags right": st.column_config.NumberColumn(format="percent"),
            },
        )
        st.dataframe(
            pd.read_csv(ROOT / "reports/uncertainty/calibration.csv"),
            hide_index=True,
            width="stretch",
        )
with method:
    st.subheader("From observations to an upcoming forecast")
    st.markdown(
        "**01 · Observe**  NAPS Toronto West history from 2020, extended with Ontario observations and ECCC Pearson weather.\n\n**02 · Prepare**  Fixed-EST hourly alignment, strict coverage, all four pollutants required, no imputed AQI targets.\n\n**03 · Forecast**  Gradient boosting, one model per day ahead. Inputs: the latest pollutant readings, AQI history, time of year and the weather forecast for the day being predicted. Each forecast carries a likely range and the chance of exceeding AQI 50 and 100.\n\n**04 · Verify**  First-issued forecasts are preserved and later compared with observed AQI. Stale or incomplete refreshes block new issuance."
    )
    st.markdown("**What drives the forecast**")
    drivers = pd.read_csv(ROOT / "reports/explain/importance.csv")
    lead = st.select_slider(
        "Forecast horizon (days ahead)", options=list(range(1, 8)), value=1
    )
    view = drivers.loc[drivers.horizon.eq(lead)].assign(
        MAE_increase=lambda d: d.MAE_increase.clip(lower=0)
    )
    view = view.sort_values("MAE_increase")
    fig = go.Figure(
        go.Bar(
            x=view.MAE_increase,
            y=view.label,
            orientation="h",
            marker_color="#167466",
            text=[f"+{v:.2f}" if v >= 0.05 else "" for v in view.MAE_increase],
            textposition="outside",
            hovertemplate="%{y}<br>Error increase when shuffled: +%{x:.2f} AQI points<extra></extra>",
        )
    )
    fig.update_xaxes(
        title="Increase in mean absolute error when the input is shuffled · AQI points",
        rangemode="tozero",
    )
    st.plotly_chart(
        style_chart(fig, 380), width="stretch", config={"displayModeBar": False}
    )
    st.caption(
        f"Measured on {RELEASE['test_year']} for a model fitted on earlier years (baseline error {view.baseline_MAE.iloc[0]:.1f} AQI points). "
        "Longer bars mean the forecast leans harder on that input. This shows reliance, not cause."
    )
    with st.expander("Importance by horizon · table"):
        st.dataframe(
            drivers.pivot(index="label", columns="horizon", values="MAE_increase")
            .round(2)
            .rename_axis(index="Input", columns="Horizon (days)"),
            width="stretch",
        )
    st.warning(
        "This is a four-pollutant station reconstruction, not an official Toronto city AQI, Canadian AQHI, or health advisory. Recent observations are provisional."
    )
    st.markdown(
        "Forecast publication runs twice daily at **11:17 and 17:17 UTC**. Scheduled runs can be delayed. The dashboard refresh button reads published reports and does not retrain models."
    )
    st.caption(f"Report source: {bundle['source']} · Revision: {bundle['revision']}")
    with st.expander("Data provenance and refresh status"):
        st.json(status)
        st.json(bundle["manifest"])
    st.link_button(
        "Full methods and limitations",
        "https://github.com/AhmedOT22/Air-Quality-Forecasting/blob/main/docs/operations.md",
    )
st.divider()
st.markdown(
    '<div class="footnote">Ahmed Ouazzani · Toronto AQI Observatory<br>Station-level experimental forecasts. NAPS / ECCC / Government of Ontario. Weather forecasts: Open-Meteo.com, CC BY 4.0.</div>',
    unsafe_allow_html=True,
)
