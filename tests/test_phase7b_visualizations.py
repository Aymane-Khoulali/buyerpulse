"""Synthetic tests for Phase 7B aggregate visualizations."""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import pytest

from scripts.visualize_behavioral_errors import (
    _format_group_label,
    _group_lower_bound,
    plot_behavioral_feature,
)
from scripts.visualize_phase7b import (
    plot_monthly_average_precision,
)


def make_monthly_results():
    """Construct synthetic aggregate monthly metrics."""
    rows = []

    for model in (
        "logistic_regression",
        "decision_tree",
        "knn",
    ):
        for month, reference in (
            ("2011-04", 0.28),
            ("2011-05", 0.29),
        ):
            rows.append({
                "model": model,
                "month": month,
                "average_precision": 0.6,
                "random_ap_reference": reference,
            })

    return pd.DataFrame(rows)


def make_behavioral_results():
    """Construct aggregate behavioral error-rate data."""
    rows = []

    for model in (
        "logistic_regression",
        "decision_tree",
        "knn",
    ):
        for group, fnr, fpr in (
            ("(0.0, 10.0]", 0.2, 0.3),
            ("(10.0, 20.0]", 0.5, 0.1),
        ):
            rows.append({
                "model": model,
                "period": "combined",
                "feature": "recency_days",
                "group": group,
                "samples": 10,
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
            })

    return pd.DataFrame(rows)


def test_interval_label_rounding():
    assert _format_group_label(
        "(2.9490000000000003, 310.035]"
    ) == "3–310"

    assert _format_group_label(
        "(310.035, 731.06]"
    ) == "310–731"


def test_all_group_label():
    assert _format_group_label("all") == "All observations"


def test_interval_numeric_ordering():
    groups = [
        "(100.0, 200.0]",
        "(0.0, 50.0]",
        "(50.0, 100.0]",
    ]

    ordered = sorted(
        groups,
        key=_group_lower_bound,
    )

    assert ordered == [
        "(0.0, 50.0]",
        "(50.0, 100.0]",
        "(100.0, 200.0]",
    ]


def test_invalid_interval_rejected():
    with pytest.raises(ValueError):
        _format_group_label("invalid")


def test_monthly_plot_created(tmp_path):
    path = plot_monthly_average_precision(
        make_monthly_results(),
        tmp_path,
    )

    assert path.exists()
    assert path.suffix == ".png"
    assert path.stat().st_size > 0


def test_behavioral_plot_created(tmp_path):
    path = plot_behavioral_feature(
        make_behavioral_results(),
        "recency_days",
        tmp_path,
    )

    assert path.exists()
    assert path.suffix == ".png"
    assert path.stat().st_size > 0


def test_monthly_plot_rejects_missing_model(tmp_path):
    dataset = make_monthly_results()

    dataset = dataset.loc[
        ~(
            dataset["model"].eq("knn")
            & dataset["month"].eq("2011-05")
        )
    ]

    with pytest.raises(ValueError):
        plot_monthly_average_precision(
            dataset,
            tmp_path,
        )


def test_behavioral_plot_rejects_inconsistent_counts(tmp_path):
    dataset = make_behavioral_results()

    dataset.loc[
        dataset["model"].eq("knn")
        & dataset["group"].eq("(0.0, 10.0]"),
        "samples",
    ] = 11

    with pytest.raises(ValueError):
        plot_behavioral_feature(
            dataset,
            "recency_days",
            tmp_path,
        )


def test_behavioral_plot_rejects_invalid_rates(tmp_path):
    dataset = make_behavioral_results()

    dataset.loc[
        dataset["model"].eq("knn"),
        "false_negative_rate",
    ] = 1.5

    with pytest.raises(ValueError):
        plot_behavioral_feature(
            dataset,
            "recency_days",
            tmp_path,
        )
