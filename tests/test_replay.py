import csv
import io
from pathlib import Path

import numpy as np
import pytest

from armhar import replay as lab
from armhar import routing


def test_activity_names_in_exports_and_confusion_matrix():
    expected = [
        "Level Walking",
        "Stair Ascent",
        "Stair Descent",
        "Seated Posture",
        "Standing Posture",
        "Recumbent Posture",
    ]
    ids = np.arange(7)
    arrays = {"subject": np.ones(7), "row": ids, "y": ids % 6, "entropy": np.zeros(7)}
    predicted = np.array([5, 4, 3, 2, 1, 0, -1])
    codes = np.where(predicted < 0, -1, 2)
    contents = lab.csv_file(arrays, np.full(7, 320), codes, predicted, ids)
    rows = list(csv.DictReader(io.StringIO(contents)))
    assert [r["actual"] for r in rows] == [*expected, expected[0]]
    assert [r["predicted"] for r in rows] == [*reversed(expected), "NO_FIT"]
    assert list(lab.PREDICTION_COLUMNS) == [*expected, "Rejected"]


def test_no_fit_and_recovery():
    q = {"global": np.ones(12)}
    p = routing.table((8,), q, 0, [100] * 12, "fixed")
    array = {
        "pred": np.zeros((12, 4), dtype=int),
        "bin": np.zeros(4, dtype=int),
        "row": np.arange(4),
    }
    codes, y = lab.evaluate(array, p, np.array([0, 223, 224, 320]))
    assert y.tolist() == [-1, -1, 0, 0]
    assert lab.describe(codes[0]) == ("No fit", "Rejected")
    assert sum(r["Reserved (B)"] for r in lab.regions(codes[2])) == 224
    assert lab.describe(codes[3]) == ("M-LOW", "Compact")


@pytest.mark.skipif(
    not Path("runs/comparison/17/joint/bank.json").exists(), reason="Requires a packaged replay"
)
def test_ui():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path("app/replay.py").resolve()), default_timeout=60).run()
    assert not app.exception and not app.error
    banner = next(m.value for m in app.markdown if 'class="cover"' in m.value)
    assert any(f"Recorded activity · {label}" in banner for label in lab.LABELS)
    assert any(f'class="activity">{label}<' in banner for label in lab.LABELS)
    app.radio[0].set_value("Manual").run()
    assert not app.exception
    app.number_input[0].set_value(0).run()
    assert any("NO_FIT" in w.value for w in app.warning)
    app.number_input[0].set_value(320).run()
    assert not app.warning and not app.exception
    app.slider[0].set_value(8).run()
    assert not app.exception
    app.selectbox[2].set_value("memory").run()
    assert not app.exception
