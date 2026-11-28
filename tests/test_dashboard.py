"""Automated smoke and research-integrity tests for BuyerPulse."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "app" / "dashboard.py"
TABLES = ROOT / "reports" / "tables"
ASSETS = ROOT / "app" / "assets"


def test_dashboard_overview_renders():
    """Overview should run without exceptions and show both charts."""
    app = AppTest.from_file(
        DASHBOARD,
        default_timeout=30,
    ).run(timeout=30)

    errors = [error.message for error in app.exception]

    assert not errors, errors
    assert len(app.get("plotly_chart")) == 2


def test_dashboard_has_eight_navigation_links():
    """All eight research pages must be registered."""
    app = AppTest.from_file(
        DASHBOARD,
        default_timeout=30,
    ).run(timeout=30)

    assert not app.exception

    names = [
        link.label
        for link in app.get("page_link")
    ]

    assert names == [
        "Overview",
        "Dataset Explorer",
        "Model Leaderboard",
        "Feature Analytics",
        "Explainability",
        "Error Investigation",
        "ML Experiments",
        "Research & Methodology",
    ]


def test_dashboard_research_assets_exist():
    """Required dashboard inputs and branding must be available."""
    required_tables = [
        "unified_model_leaderboard.csv",
        "feature_statistics.csv",
        "stacking_permutation_importance.csv",
        "random_noise_control.csv",
        "stacking_false_negative_profiles.csv",
        "stacking_validation_threshold_scenarios.csv",
        "experimental_feature_comparison.csv",
        "experimental_feature_ablation.csv",
    ]

    required_assets = [
        "buyerpulse_logo.svg",
        "buyerpulse_mark.svg",
        "uir_esin.svg",
        "uir_engineering.svg",
    ]

    required_files = (
        [TABLES / name for name in required_tables]
        + [ASSETS / name for name in required_assets]
        + [ROOT / "app" / "premium.css"]
    )

    missing = [
        str(path)
        for path in required_files
        if not path.is_file() or path.stat().st_size == 0
    ]

    assert not missing, f"Missing dashboard files: {missing}"


def test_frozen_validation_results_unchanged():
    """Dashboard must retain the documented frozen validation counts."""
    leaderboard = pd.read_csv(
        TABLES / "unified_model_leaderboard.csv"
    )

    assert len(leaderboard) == 10
    assert leaderboard["evaluation_partition"].eq(
        "validation"
    ).all()

    scenarios = pd.read_csv(
        TABLES / "stacking_validation_threshold_scenarios.csv"
    )

    frozen = scenarios.loc[
        (scenarios["threshold"] - 0.50).abs() < 1e-9
    ]

    assert len(frozen) == 1

    row = frozen.iloc[0]

    assert int(row["tp"]) == 1029
    assert int(row["fp"]) == 357
    assert int(row["tn"]) == 6466
    assert int(row["fn"]) == 1686
