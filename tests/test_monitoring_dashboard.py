"""Offline smoke tests for the Streamlit monitoring entry point."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from meteorite.prediction_log import PredictionLogger
from meteorite.schemas import MeteoriteFeatures

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboards" / "streamlit_app.py"


def test_dashboard_has_an_empty_log_state() -> None:
    app = AppTest.from_file(str(DASHBOARD)).run(timeout=30)

    assert not app.exception
    assert not app.error
    assert any("No predictions yet" in message.value for message in app.info)


def test_dashboard_builds_a_report_from_logged_predictions(
    raw_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = tmp_path / "sample.csv"
    raw_frame.to_csv(sample, index=False)
    monkeypatch.setenv("DATA_PATH", str(sample))
    PredictionLogger.from_env().log(
        [
            MeteoriteFeatures(recclass="L6", year=1990, reclat=-80, reclong=20),
            MeteoriteFeatures(recclass="H5", year=2000, reclat=40, reclong=150),
        ],
        [10.0, 20.0],
        "1",
    )

    app = AppTest.from_file(str(DASHBOARD)).run(timeout=30)

    assert not app.exception
    assert not app.error
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Logged predictions"] == "2"
    assert 0 <= int(metrics["Drifted features"]) <= 6
