import numpy as np
import pandas as pd
import pytest

from scripts.predict import predict_frame
from src.model import FEATURE_COLUMNS


class DummyModel:
    def predict_proba(self, X):
        scores = np.linspace(0.2, 0.8, len(X))

        return np.column_stack(
            [1 - scores, scores]
        )


def valid_frame():
    return pd.DataFrame({
        feature: [1.0, 2.0, 3.0]
        for feature in FEATURE_COLUMNS
    })


def test_prediction_output():
    result = predict_frame(
        DummyModel(),
        valid_frame(),
    )

    np.testing.assert_allclose(
        result["repeat_purchase_probability"],
        [0.2, 0.5, 0.8],
    )

    assert result[
        "repeat_purchase_prediction"
    ].tolist() == [0, 1, 1]


def test_missing_feature():
    frame = valid_frame().drop(
        columns=[FEATURE_COLUMNS[0]]
    )

    with pytest.raises(ValueError):
        predict_frame(DummyModel(), frame)


def test_missing_value():
    frame = valid_frame()

    frame.loc[0, FEATURE_COLUMNS[0]] = np.nan

    with pytest.raises(ValueError):
        predict_frame(DummyModel(), frame)


def test_infinite_value():
    frame = valid_frame()

    frame.loc[0, FEATURE_COLUMNS[0]] = np.inf

    with pytest.raises(ValueError):
        predict_frame(DummyModel(), frame)


def test_empty_input():
    with pytest.raises(ValueError):
        predict_frame(
            DummyModel(),
            valid_frame().iloc[:0],
        )


def test_non_numeric_input():
    frame = valid_frame()

    frame[FEATURE_COLUMNS[0]] = ["invalid", "1", "2"]

    with pytest.raises(ValueError):
        predict_frame(DummyModel(), frame)


def test_feature_order():
    frame = valid_frame()

    reversed_frame = frame[
        list(reversed(FEATURE_COLUMNS))
    ]

    first = predict_frame(DummyModel(), frame)

    second = predict_frame(
        DummyModel(), reversed_frame
    )

    np.testing.assert_allclose(
        first["repeat_purchase_probability"],
        second["repeat_purchase_probability"],
    )
