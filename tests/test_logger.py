import pytest

from armhar.logger import CAPACITY, LABEL, POOL, simulate


@pytest.mark.parametrize("pause", [0, 12, 19, 20])
def test_logger_conserves_records(pause):
    trace = simulate(501, pause, 1024)
    assert trace["mode"] == LABEL and trace["peak_records"] <= CAPACITY
    assert trace["arrived"] == trace["drained"] and trace["dropped"] == 0
    for i, row in enumerate(trace["rows"]):
        assert row["us"] == 60000000 + 1280000 * i
        assert row["pending"] == row["arrived"] - row["drained"]
        assert row["grant"] == POOL - 256 * ((row["pending"] + 15) // 16)
    if pause == 0:
        assert all(r["grant"] == 16128 for r in trace["rows"])
    if pause == 20:
        assert min(r["grant"] for r in trace["rows"][:128]) == 512
        assert next(r["step"] for r in trace["rows"] if r["grant"] == 256) == 135
        assert trace["bytes_moved"] > 0


def test_invalid_controls():
    with pytest.raises(ValueError):
        simulate(501, 25)
