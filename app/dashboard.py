"""BuyerPulse — Premium Customer Intelligence Dashboard.

Launch:
    python -m streamlit run app/dashboard.py

Read-only analytics application using validated research artifacts.
No model fitting, held-out test predictions, or customer-level exports.
"""

from pathlib import Path
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures" / "eda"

PURPLE = "#A18AFF"
VIOLET = "#765DE0"
CYAN = "#65D3E5"
GREEN = "#67D5AD"
ORANGE = "#F3AD77"
MUTED = "#8C9BB5"

PALETTE = [PURPLE, CYAN, GREEN, ORANGE, "#7D99EA"]

st.set_page_config(
    page_title="BuyerPulse — Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_csv(filename):
    path = TABLES / filename
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def gallery_files():
    if not FIGURES.exists():
        return []
    return sorted(p.name for p in FIGURES.glob("*.png"))


def section(title, subtitle=None):
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)


def header(eyebrow, title, subtitle):
    """Render a reliable, consistently spaced page heading."""
    st.markdown(
        "<div style='height:32px'></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f":violet[**{html.escape(eyebrow.upper())}**]"
    )

    st.markdown(
        f"""
        <div class="bp-page-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )



def kpis(items):
    cols = st.columns(len(items), gap="small")

    for col, (label, value, note) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="bp-kpi">
                    <div class="bp-kpi-label">
                        {html.escape(str(label))}
                    </div>
                    <div class="bp-kpi-value">
                        {html.escape(str(value))}
                    </div>
                    <div class="bp-kpi-note">
                        {html.escape(str(note))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def note(message):
    st.info(message, icon="ℹ️")


def require(filename):
    data = load_csv(filename)
    if data.empty:
        st.warning(f"Missing or empty report: {filename}")
    return data


def plot(fig, height=350, horizontal_legend=False):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial, sans-serif",
            color="#B6C2D8",
            size=12,
        ),
        height=height,
        margin=dict(l=12, r=14, t=22, b=20),
        hoverlabel=dict(
            bgcolor="#243149",
            font_color="#FFFFFF",
            bordercolor="#384864",
        ),
        colorway=PALETTE,
    )

    if horizontal_legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
            )
        )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="rgba(155,170,205,.15)",
    )
    fig.update_yaxes(
        gridcolor="rgba(155,170,205,.09)",
        zeroline=False,
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displaylogo": False,
            "scrollZoom": False,
            "responsive": True,
        },
    )


def report_table(data, label="Full research data"):
    with st.expander(label):
        st.dataframe(
            data,
            width="stretch",
            hide_index=True,
        )


def picture(filename):
    path = FIGURES / filename
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.caption(f"Figure unavailable: {filename}")


def panel_title(title, description=None):
    st.markdown(
        f'<div class="bp-panel-heading">'
        f'<strong>{html.escape(title)}</strong>'
        + (
            f'<span>{html.escape(description)}</span>'
            if description else ""
        )
        + '</div>',
        unsafe_allow_html=True,
    )


def model_chart(data, metric="average_precision", limit=7):
    ranked = (
        data.sort_values(metric, ascending=False)
        .head(limit)
        .sort_values(metric)
    )

    colors = [
        PURPLE if "Stacking" in str(model) else "#6279AB"
        for model in ranked["model"]
    ]

    fig = go.Figure(
        go.Bar(
            x=ranked[metric],
            y=ranked["model"],
            orientation="h",
            marker=dict(color=colors, cornerradius=5),
            text=ranked[metric].map(lambda x: f"{x:.4f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{y}<br>"
                + metric.replace("_", " ").title()
                + ": %{x:.4f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        showlegend=False,
        xaxis=dict(range=[0, max(.75, ranked[metric].max()*1.12)]),
        yaxis=dict(title=None, automargin=True),
    )
    return fig


# ------------------------------------------------------------
# 1. OVERVIEW
# ------------------------------------------------------------

def overview():
    header(
        "ANALYTICS / OVERVIEW",
        "Customer intelligence, simplified.",
        "A clear view of repeat-purchase prediction and BuyerPulse's research.",
    )

    kpis([
        ("Validation AP", "0.6671", "Frozen Stacking · ranking"),
        ("Precision", "74.24%", "Frozen threshold · 0.50"),
        ("Recall", "37.90%", "Frozen threshold · 0.50"),
        ("Customer snapshots", "77,165", "Historical dataset"),
    ])

    st.write("")
    left, right = st.columns([1.65, 1], gap="medium")
    with left:
        with st.container(border=True):
            panel_title("Model performance", "Validation · Average Precision")
            data = require("unified_model_leaderboard.csv")
            if not data.empty:
                plot(model_chart(data), height=365)

    with right:
        with st.container(border=True):
            panel_title("Classification outcomes", "Frozen Stacking · Validation")
            fig = go.Figure(go.Pie(
                labels=["TN", "FP", "FN", "TP"],
                values=[6466, 357, 1686, 1029],
                hole=.72,
                sort=False,
                marker=dict(
                    colors=["#52698E", ORANGE, "#D98491", GREEN],
                    line=dict(color="#172235", width=3),
                ),
                textinfo="percent",
                hovertemplate="%{label}: %{value:,} snapshots<extra></extra>",
            ))
            fig.update_layout(
                annotations=[dict(
                    text="<b>9,538</b><br><span style='font-size:12px'>validation</span>",
                    x=.5, y=.5,
                    font=dict(color="#EEF0FA", size=19),
                    showarrow=False,
                )],
                legend=dict(orientation="h", x=.5, xanchor="center", y=-.08),
            )
            plot(fig, height=365)

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        with st.container(border=True):
            panel_title("Research pipeline", "Five steps · one reproducible workflow")
            stages = [
                ("01", "Data cleaning", "Validated transactions"),
                ("02", "Historical features", "Leakage-safe snapshots"),
                ("03", "Model comparison", "Ten supervised algorithms"),
                ("04", "Chronological Stacking", "Frozen final selection"),
                ("05", "Diagnostics", "Error analysis and explainability"),
            ]
            for number, name, detail in stages:
                st.markdown(
                    f'<div class="bp-pipeline-item">'
                    f'<div class="bp-step">{number}</div>'
                    f'<div><strong>{html.escape(name)}</strong>'
                    f'<small>{html.escape(detail)}</small></div></div>',
                    unsafe_allow_html=True,
                )
    with right:
        with st.container(border=True):
            panel_title("Research snapshot", "Study configuration")
            st.markdown(
                """<div class="bp-research-grid">
                  <div class="bp-research-card"><small>Prediction horizon</small><strong>60 days</strong><span>Repeat purchase</span></div>
                  <div class="bp-research-card"><small>Frozen features</small><strong>7</strong><span>Historical signals</span></div>
                  <div class="bp-research-card"><small>Stacking folds</small><strong>7</strong><span>Forward chaining</span></div>
                  <div class="bp-research-card"><small>Decision threshold</small><strong>0.50</strong><span>Frozen setting</span></div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption(
                "Meta-model: Logistic Regression over Logistic Regression, "
                "Random Forest and XGBoost predictions."
            )

# ------------------------------------------------------------
# 2. DATASET EXPLORER
# ------------------------------------------------------------

def dataset_explorer():
    header(
        "DATA / EXPLORATION",
        "Understand the dataset.",
        "Explore quality checks, spending behavior and "
        "transaction activity behind the prediction task.",
    )

    frequency = require("customer_frequency_summary.csv")

    if not frequency.empty:
        row = frequency.iloc[0]
        kpis([
            ("Customers analyzed", f'{int(row["Customers"]):,}', "Historical customer IDs"),
            ("Median orders", f'{row["MedianFrequency"]:.0f}', "Per customer"),
            ("Historical repeat share", f'{row["RepeatPurchaseSharePct"]:.1f}%', "Observed purchase activity"),
        ])

    st.write("")
    a, b, c = st.tabs([
        "Data quality",
        "Customer behavior",
        "Activity & figures",
    ])

    with a:
        quality = require("data_quality_summary.csv")
        if not quality.empty:
            with st.container(border=True):
                panel_title("Data quality audit")
                st.dataframe(quality, hide_index=True, width="stretch")

        price = require("price_distribution_comparison.csv")
        if not price.empty:
            report_table(price, "Price comparison details")

    with b:
        left, right = st.columns(2, gap="medium")
        with left:
            with st.container(border=True):
                panel_title("Purchase frequency")
                picture("customer_purchase_frequency.png")
        with right:
            with st.container(border=True):
                panel_title("Customer concentration")
                picture("customer_purchase_concentration.png")

        with st.container(border=True):
            panel_title("Monetary distribution")
            picture("customer_monetary_distributions.png")

        data = require("customer_monetary_summary.csv")
        if not data.empty:
            report_table(data, "Monetary statistics")

    with c:
        activity = require("monthly_activity_comparison.csv")
        if not activity.empty:
            with st.container(border=True):
                panel_title("Monthly transaction activity")
                fig = px.line(
                    activity,
                    x="InvoiceDate",
                    y=["RawLines", "CorrectedLines", "RemovedLines"],
                    color_discrete_sequence=[PURPLE, CYAN, ORANGE],
                    labels={"value": "Transaction lines", "variable": "Series"},
                )
                plot(fig, 370, horizontal_legend=True)

        gallery = [
            name for name in gallery_files()
            if not name.startswith("stacking_")
            and not name.startswith("feature_distribution_")
        ]
        if gallery:
            selected = st.selectbox("Explore a data figure", gallery)
            with st.container(border=True):
                picture(selected)


# ------------------------------------------------------------
# 3. MODEL LEADERBOARD
# ------------------------------------------------------------

def model_leaderboard():
    header(
        "MODELS / COMPARISON",
        "Model leaderboard.",
        "Compare ten supervised algorithms on the chronological validation period.",
    )
    data = require("unified_model_leaderboard.csv")
    if data.empty:
        return

    kpis([
        ("Models compared", len(data), "Unified validation leaderboard"),
        ("Selection metric", "AP", "Ranking performance"),
        ("Frozen Stacking AP", "0.6671", "Original validation result"),
    ])
    st.write("")
    with st.container(border=True):
        left, right = st.columns([2, 1])
        with left:
            panel_title("Model performance", "Compare metrics, not just rankings")
        with right:
            metric = st.selectbox(
                "Compare metric",
                ["average_precision", "roc_auc", "f1"],
                format_func=lambda x: x.replace("_", " ").title(),
                label_visibility="collapsed",
            )
        plot(model_chart(data, metric, limit=len(data)), height=490)

    if metric == "f1":
        st.warning(
            "F1 is calculated at a particular decision threshold, whereas "
            "the frozen model was selected using validation Average Precision "
            "(a threshold-independent ranking summary). A model with higher "
            "F1 at 0.50 does not automatically replace that preselected model. "
            "Changing the selection criterion after viewing results would "
            "require a new, independently evaluated protocol."
        )
    else:
        st.caption(
            "The published final model was selected on Average Precision. "
            "F1 and ROC-AUC remain valuable complementary measures."
        )

    with st.expander("Full leaderboard · configurations and source reports"):
        st.dataframe(
            data.sort_values("rank"),
            width="stretch",
            hide_index=True,
        )
    with st.expander("Baseline tuning catalog"):
        tuning = require("model_tuning_catalog.csv")
        if not tuning.empty:
            st.dataframe(tuning, width="stretch", hide_index=True)
    with st.expander("Advanced model configurations"):
        advanced = require("advanced_model_catalog.csv")
        if not advanced.empty:
            st.dataframe(advanced, width="stretch", hide_index=True)

# ------------------------------------------------------------
# 4. FEATURE ANALYTICS
# ------------------------------------------------------------

def feature_analytics():
    header(
        "ANALYTICS / FEATURES",
        "The signals behind the model.",
        "Explore the seven original historical features "
        "and their training-validation distributions.",
    )

    data = require("feature_statistics.csv")
    if data.empty:
        return

    chosen = st.selectbox(
        "Choose a feature",
        sorted(data["feature"].unique()),
    )
    selected = data.loc[data["feature"].eq(chosen)]

    left, right = st.columns([1, 1.2], gap="medium")

    with left:
        with st.container(border=True):
            panel_title("Feature statistics")
            st.dataframe(
                selected,
                width="stretch",
                hide_index=True,
            )

            fig = px.bar(
                selected,
                x="partition",
                y="mean",
                color="partition",
                color_discrete_sequence=[PURPLE, CYAN],
            )
            fig.update_layout(showlegend=False)
            plot(fig, 285)

    with right:
        with st.container(border=True):
            panel_title("Feature distribution")
            picture(f"feature_distribution_{chosen}.png")

    report_table(data, "View all feature statistics")


# ------------------------------------------------------------
# 5. EXPLAINABILITY
# ------------------------------------------------------------

def explainability():
    header(
        "RESEARCH / EXPLAINABILITY",
        "Understand model behavior.",
        "Permutation importance and negative-control experiments "
        "help characterize the frozen model's behavior.",
    )

    data = require("stacking_permutation_importance.csv")

    if not data.empty:
        with st.container(border=True):
            panel_title(
                "Permutation importance",
                "Mean decrease in validation Average Precision",
            )

            ranked = data.sort_values("mean_ap_decrease")
            fig = px.bar(
                ranked,
                x="mean_ap_decrease",
                y="feature",
                orientation="h",
                color="mean_ap_decrease",
                color_continuous_scale=[
                    "#6557AC", PURPLE, CYAN
                ],
            )
            fig.update_layout(coloraxis_showscale=False)
            plot(fig, 405)
            report_table(data, "Importance statistics")

    noise = require("random_noise_control.csv")

    if not noise.empty:
        with st.container(border=True):
            panel_title("Random-noise negative control")
            fig = px.bar(
                noise,
                x="noise_seed",
                y="augmented_minus_baseline_ap",
                color_discrete_sequence=[PURPLE],
            )
            plot(fig, 320)
            report_table(noise, "Negative-control results")

    note(
        "Permutation importance is not causal explanation. "
        "Small improvements should be interpreted against "
        "the random-noise control."
    )


# ------------------------------------------------------------
# 6. ERROR INVESTIGATION
# ------------------------------------------------------------

def error_investigation():
    header(
        "RESEARCH / DIAGNOSTICS",
        "Where does Stacking struggle?",
        "Investigate missed purchasers and the "
        "precision–recall trade-off.",
    )

    kpis([
        ("False negatives", "1,686", "Frozen threshold 0.50"),
        ("True positives", "1,029", "Correct detections"),
        ("Precision", "74.24%", "Validation"),
        ("Recall", "37.90%", "Validation"),
    ])

    st.write("")
    a, b, c = st.tabs([
        "Missed predictions",
        "Behavioral profiles",
        "Threshold sensitivity",
    ])

    with a:
        with st.container(border=True):
            picture("stacking_false_negative_score_bands.png")
        data = require("stacking_validation_score_distribution.csv")
        if not data.empty:
            report_table(data, "Score-distribution table")

    with b:
        with st.container(border=True):
            picture("stacking_false_negative_profiles.png")
        data = require("stacking_false_negative_profiles.csv")
        if not data.empty:
            report_table(data, "Profile statistics")

    with c:
        data = require("stacking_validation_threshold_scenarios.csv")

        if not data.empty:
            with st.container(border=True):
                panel_title("Precision–recall sensitivity")
                frame = data.sort_values("threshold")
                fig = go.Figure()

                for column, color in [
                    ("precision", PURPLE),
                    ("recall", CYAN),
                ]:
                    fig.add_trace(go.Scatter(
                        x=frame["threshold"],
                        y=frame[column],
                        mode="lines+markers",
                        name=column.title(),
                        line=dict(color=color, width=3),
                    ))

                fig.add_vline(
                    x=.5, line_dash="dash", line_color=MUTED
                )
                plot(fig, 355, horizontal_legend=True)

            threshold = st.select_slider(
                "Explore a recorded threshold scenario",
                options=frame["threshold"].tolist(),
                value=.5,
            )
            row = frame.loc[
                (frame["threshold"] - threshold).abs() < 1e-8
            ].iloc[0]

            kpis([
                ("Precision", f'{row["precision"]:.1%}', "Validation"),
                ("Recall", f'{row["recall"]:.1%}', "Validation"),
                ("False negatives", int(row["fn"]), "Missed"),
                ("False positives", int(row["fp"]), "Incorrect positives"),
            ])

            report_table(data, "All threshold scenarios")

            note(
                "These are exploratory, previously recorded scenarios. "
                "The model's actual frozen threshold remains 0.50."
            )


# ------------------------------------------------------------
# 7. ML EXPERIMENTS
# ------------------------------------------------------------

def ml_experiments():
    header(
        "RESEARCH / EXPERIMENTS",
        "Explore feature experiments.",
        "Seven versus ten historical features, "
        "controlled comparisons and individual ablations.",
    )

    kpis([
        ("Frozen features", "7", "Original model"),
        ("Engineered features", "+3", "Exploratory"),
        ("Development snapshots", "42,411", "Train and validation"),
        ("Ablation configurations", "10", "Two model families"),
    ])

    st.write("")
    comparison = require("experimental_feature_comparison.csv")

    if not comparison.empty:
        with st.container(border=True):
            panel_title("Seven versus ten features")
            fig = px.bar(
                comparison,
                x="model",
                y="average_precision",
                color="feature_set",
                barmode="group",
                color_discrete_sequence=[PURPLE, CYAN],
                labels={"average_precision": "Validation AP"},
            )
            plot(fig, 355, horizontal_legend=True)
            report_table(comparison, "Comparison metrics")

    ablation = require("experimental_feature_ablation.csv")

    if not ablation.empty:
        with st.container(border=True):
            panel_title("Individual feature ablation")

            choice = st.segmented_control(
                "Model family",
                sorted(ablation["model"].unique()),
                default="Random Forest",
            )

            if choice is None:
                choice = "Random Forest"

            subset = ablation.loc[
                ablation["model"].eq(choice)
            ].sort_values("ap_delta_vs_original_7")

            fig = px.bar(
                subset,
                x="ap_delta_vs_original_7",
                y="feature_set",
                orientation="h",
                color="ap_delta_vs_original_7",
                color_continuous_scale=[
                    "#B26A85", VIOLET, GREEN
                ],
            )
            fig.update_layout(coloraxis_showscale=False)
            fig.add_vline(x=0, line_color=MUTED)
            plot(fig, 360)

            report_table(subset, "Ablation metrics")

    note(
        "All feature-engineering results are exploratory. "
        "They do not replace the frozen seven-feature "
        "Chronological Stacking model."
    )


# ------------------------------------------------------------
# 8. RESEARCH & METHODOLOGY
# ------------------------------------------------------------

def methodology():
    header(
        "RESEARCH / METHODOLOGY",
        "Transparent by design.",
        "Review BuyerPulse's chronological methodology, "
        "scientific limitations and reproducibility artifacts.",
    )

    with st.container(border=True):
        panel_title("Research framework")

        st.markdown(
            """
            **Objective:** Predict repeat purchases within 60 days.

            **Dataset:** UCI Online Retail II.

            **Features:** Seven frozen historical behavioral features.

            **Model:** Chronological Stacking of Logistic Regression,
            Random Forest and XGBoost.

            **Training:** Forward-chaining folds with
            a 60-day label-maturity gap.

            **Primary metric:** Average Precision.

            **Final model:** Frozen after its original evaluation.

            **Additional feature experiments:** Validation-only,
            post-selection exploratory research.
            """
        )

    with st.container(border=True):
        panel_title("Scientific limitations")

        st.markdown(
            """
            - Customer-month snapshots are not necessarily
              statistically independent customers.
            - Feature importance does not establish causality.
            - Repeated use of validation data creates
              model-selection uncertainty.
            - Improvements in Average Precision do not
              guarantee better fixed-threshold decisions.
            - The historical held-out test is not reused
              to select experimental features or models.
            """
        )

    section("Research artifacts", "Browse the underlying aggregate tables.")

    files = sorted(p.name for p in TABLES.glob("*.csv"))

    if files:
        selected = st.selectbox("Select an artifact", files)
        data = load_csv(selected)
        st.caption(
            f"{len(data):,} aggregate rows · "
            f"{len(data.columns)} columns"
        )
        st.dataframe(
            data,
            width="stretch",
            hide_index=True,
        )

    section("Visual evidence library")

    figures = gallery_files()
    if figures:
        selection = st.selectbox(
            "Select a research figure",
            figures,
        )
        with st.container(border=True):
            picture(selection)

    note(
        "BuyerPulse is a research dashboard, not a live "
        "customer-scoring service. The application reads "
        "aggregate results and does not train models."
    )


# ------------------------------------------------------------
# APP NAVIGATION
# ------------------------------------------------------------

def load_styles():
    css = (ROOT / "app" / "premium.css").read_text(
        encoding="utf-8"
    )
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )


load_styles()

st.logo(
    str(ROOT / "app" / "assets" / "buyerpulse_logo.svg"),
    size="large",
    icon_image=str(ROOT / "app" / "assets" / "buyerpulse_mark.svg"),
)


# Register the original eight pages with stable URLs.
workspace_pages = [
    st.Page(
        overview,
        title="Overview",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        dataset_explorer,
        title="Dataset Explorer",
        icon=":material/database:",
    ),
    st.Page(
        model_leaderboard,
        title="Model Leaderboard",
        icon=":material/leaderboard:",
    ),
    st.Page(
        feature_analytics,
        title="Feature Analytics",
        icon=":material/monitoring:",
    ),
]

research_pages = [
    st.Page(
        explainability,
        title="Explainability",
        icon=":material/psychology:",
    ),
    st.Page(
        error_investigation,
        title="Error Investigation",
        icon=":material/target:",
    ),
    st.Page(
        ml_experiments,
        title="ML Experiments",
        icon=":material/science:",
    ),
    st.Page(
        methodology,
        title="Research & Methodology",
        icon=":material/menu_book:",
    ),
]

# Hidden native menu allows the sidebar to be arranged freely.
page = st.navigation(
    workspace_pages + research_pages,
    position="hidden",
)

# Custom sidebar with navigation first and academic logos below.
with st.sidebar:
    st.markdown(
        '<div class="bp-nav-group-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    for target in workspace_pages:
        st.page_link(
            target,
            label=target.title,
            icon=target.icon,
            width="stretch",
        )

    st.markdown(
        '<div class="bp-nav-group-label">RESEARCH LAB</div>',
        unsafe_allow_html=True,
    )

    for target in research_pages:
        st.page_link(
            target,
            label=target.title,
            icon=target.icon,
            width="stretch",
        )

    st.divider()

    st.markdown(
        '<div class="bp-affiliation-label">'
        'ACADEMIC AFFILIATION'
        '</div>',
        unsafe_allow_html=True,
    )

    st.image(
        str(ROOT / "app" / "assets" / "uir_esin.svg"),
        width="stretch",
    )

    st.image(
        str(ROOT / "app" / "assets" / "uir_engineering.svg"),
        width="stretch",
    )

page.run()
