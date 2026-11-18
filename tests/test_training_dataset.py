
"""Tests for BuyerPulse training-dataset assembly."""

import numpy as np
import pandas as pd
import pytest

from src.training_dataset import (
    FEATURE_COLUMNS,
    TRAINING_COLUMNS,
    assemble_training_dataset,
)


def make_valid_inputs():
    """Build three valid, intentionally unordered input tables."""
    customers = [1002, 1001, 1003, 1001]
    dates = pd.to_datetime([
        "2010-04-01",
        "2010-04-01",
        "2011-02-01",
        "2011-04-01",
    ])

    labels = pd.DataFrame({
        "Customer ID": customers,
        "ObservationDate": dates,
        "repeat_purchase_60d": [0, 1, 0, 1],
        "partition": [
            "train",
            "train",
            "embargo",
            "validation",
        ],
    })

    rfm = pd.DataFrame({
        "Customer ID": customers,
        "ObservationDate": dates,
        "recency_days": [12.0, 5.0, 45.0, 8.0],
        "frequency": [2, 3, 1, 5],
        "monetary": [80.0, 120.0, 15.0, 250.0],
        "average_order_value": [40.0, 40.0, 15.0, 50.0],
        "avg_days_between_orders": [10.0, 4.0, 0.0, 7.0],
        "purchase_frequency_30d": [1, 2, 0, 3],
    })

    products = pd.DataFrame({
        "Customer ID": customers,
        "ObservationDate": dates,
        "unique_products": [4, 6, 1, 9],
    })

    return labels, rfm, products


def assemble(labels=None, rfm=None, products=None):
    defaults = make_valid_inputs()

    return assemble_training_dataset(
        defaults[0] if labels is None else labels,
        defaults[1] if rfm is None else rfm,
        defaults[2] if products is None else products,
    )


def test_assembly_produces_expected_schema_and_values():
    result = assemble()

    assert len(result) == 4
    assert result.columns.tolist() == TRAINING_COLUMNS
    assert len(FEATURE_COLUMNS) == 7

    row = result.loc[
        (result["Customer ID"] == 1001)
        & (result["ObservationDate"] == pd.Timestamp("2010-04-01"))
    ].iloc[0]

    assert row["frequency"] == 3
    assert row["monetary"] == pytest.approx(120.0)
    assert row["unique_products"] == 6
    assert row["repeat_purchase_60d"] == 1
    assert row["partition"] == "train"


def test_assembly_preserves_embargo_and_validation():
    result = assemble()

    assert result["partition"].value_counts().to_dict() == {
        "train": 2,
        "embargo": 1,
        "validation": 1,
    }

    embargo = result.loc[result["partition"] == "embargo"]

    assert len(embargo) == 1
    assert embargo.iloc[0]["repeat_purchase_60d"] == 0


def test_assembly_joins_by_keys_not_row_position():
    labels, rfm, products = make_valid_inputs()

    result = assemble_training_dataset(
        labels.sample(frac=1, random_state=11),
        rfm.sample(frac=1, random_state=22),
        products.sample(frac=1, random_state=33),
    )

    baseline = assemble()

    pd.testing.assert_frame_equal(result, baseline)


def test_assembly_preserves_input_dataframes():
    labels, rfm, products = make_valid_inputs()

    originals = [
        frame.copy(deep=True)
        for frame in (labels, rfm, products)
    ]

    assemble_training_dataset(labels, rfm, products)

    for current, original in zip(
        (labels, rfm, products),
        originals,
    ):
        pd.testing.assert_frame_equal(current, original)


def test_assembly_rejects_missing_rfm_snapshot():
    labels, rfm, products = make_valid_inputs()
    rfm = rfm.iloc[:-1].copy()

    with pytest.raises(ValueError, match="unmatched snapshot keys"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_extra_product_snapshot():
    labels, rfm, products = make_valid_inputs()

    extra = products.iloc[[0]].copy()
    extra["Customer ID"] = 9999

    products = pd.concat(
        [products, extra],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="unmatched snapshot keys"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_duplicate_snapshot_keys():
    labels, rfm, products = make_valid_inputs()

    products = pd.concat(
        [products, products.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate customer-snapshot"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_incorrect_partition():
    labels, rfm, products = make_valid_inputs()

    labels.loc[0, "partition"] = "test"

    with pytest.raises(ValueError, match="Partition mismatch"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_unknown_partition():
    labels, rfm, products = make_valid_inputs()

    labels.loc[0, "partition"] = "unknown"

    with pytest.raises(ValueError, match="invalid partition"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_invalid_target():
    labels, rfm, products = make_valid_inputs()

    labels.loc[0, "repeat_purchase_60d"] = 2

    with pytest.raises(ValueError, match="binary"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_non_midnight_cutoffs():
    labels, rfm, products = make_valid_inputs()

    labels.loc[0, "ObservationDate"] = pd.Timestamp(
        "2010-04-01 12:00"
    )

    with pytest.raises(ValueError, match="midnight"):
        assemble_training_dataset(labels, rfm, products)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_assembly_rejects_nonfinite_features(invalid_value):
    labels, rfm, products = make_valid_inputs()

    rfm.loc[0, "monetary"] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_fractional_frequency():
    labels, rfm, products = make_valid_inputs()

    rfm["frequency"] = rfm["frequency"].astype(float)
    rfm.loc[0, "frequency"] = 2.5

    with pytest.raises(ValueError, match="integer counts"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_recent_frequency_above_total():
    labels, rfm, products = make_valid_inputs()

    rfm.loc[0, "purchase_frequency_30d"] = 100

    with pytest.raises(ValueError, match="exceeds historical frequency"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_rejects_invalid_single_order_interval():
    labels, rfm, products = make_valid_inputs()

    idx = rfm.index[rfm["frequency"] == 1][0]
    rfm.loc[idx, "avg_days_between_orders"] = 5.0

    with pytest.raises(ValueError, match="Single-purchase"):
        assemble_training_dataset(labels, rfm, products)


def test_assembly_handles_empty_inputs():
    labels, rfm, products = make_valid_inputs()

    result = assemble_training_dataset(
        labels.iloc[0:0],
        rfm.iloc[0:0],
        products.iloc[0:0],
    )

    assert result.empty
    assert result.columns.tolist() == TRAINING_COLUMNS
