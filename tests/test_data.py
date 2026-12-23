from pathlib import Path

import numpy as np
import pytest

from armhar import data


def sample(person):
    x = np.full((6, 128, 6), person, dtype=np.float32)
    return data.Windows(x, np.arange(6), np.full(6, person), np.arange(1, 7))


def test_participant_and_exact_window_separation():
    a, b = sample(1), sample(2)
    data.check_disjoint({"fit": a, "stop": b})
    with pytest.raises(ValueError, match="subject"):
        data.check_disjoint({"fit": a, "stop": a})
    b.x[2] = a.x[0]
    with pytest.raises(ValueError, match="Repeated window"):
        data.check_disjoint({"fit": a, "stop": b})


def test_normalization_uses_only_fit(tmp_path):
    parts = dict(zip(data.DEV, map(sample, [1, 2, 3]), strict=True))
    card = data.save_development(parts, tmp_path, "fixture")
    parts["stop"].x[:] *= 500
    again = data.save_development(parts, tmp_path, "fixture")
    assert card["mean"] == again["mean"] == [1.0] * 6
    assert card["scale"] == again["scale"] == [1e-6] * 6
    assert card["roles"]["fit"] == again["roles"]["fit"]
    assert np.all(data.load("fit", tmp_path).x == 0)
    assert np.all(data.load("stop", tmp_path, integer=True).x == 127)
    with pytest.raises(ValueError, match="development"):
        data.load("test", tmp_path)
    (tmp_path / "fit.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        data.load("fit", tmp_path)


def test_invalid_samples_and_bad_archive(tmp_path):
    for x in [np.zeros((3, 6, 128)), np.full((1, 128, 6), np.nan)]:
        with pytest.raises(ValueError):
            data.fit_transform(x)
    path = tmp_path / "bad.zip"
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        data.read_development(path)


def test_signed_rounding_and_input_clipping():
    assert data.round_away(np.array([-1.5, -0.5, 0, 0.5, 1.5])).tolist() == [-2, -1, 0, 1, 2]
    assert data.quantize_input(np.array([-8, 0, 8])).tolist() == [-127, 0, 127]


@pytest.mark.skipif(not Path("data/raw/uci240.zip").is_file(), reason="optional local dataset")
def test_official_release():
    splits = data.read_development(Path("data/raw/uci240.zip"))
    assert set(splits) == set(data.DEV)
    assert sum(len(w.x) for w in splits.values()) == 7352
    assert all(w.x.shape[1:] == (128, 6) for w in splits.values())
