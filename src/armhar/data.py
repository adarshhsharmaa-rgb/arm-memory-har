"""Prepare UCI HAR without putting the test participants in a training loader."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .artifacts import atomic_write, digest, read_json, write_json

SOURCE = (
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
)
ARCHIVE_SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
AXES = ("total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z")
LABELS = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING")
ROLES = {
    "fit": (1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22),
    "stop": (23, 25, 26),
    "route": (27, 28, 29, 30),
    "test": (2, 4, 9, 10, 12, 13, 18, 20, 24),
}
DEV = ("fit", "stop", "route")
DATA = Path("data/processed/uci")


@dataclass(frozen=True)
class Windows:
    x: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    row: np.ndarray

    def take(self, idx):
        return Windows(self.x[idx], self.y[idx], self.subject[idx], self.row[idx])


def round_away(x):
    """Round to nearest, with half steps going away from zero, including negatives."""
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def quantize_input(x):
    return round_away(np.clip(x.astype(np.float64), -6, 6) * (127 / 6)).astype(np.int8)


def fit_transform(x):
    if not len(x) or x.shape[1:] != (128, 6) or not np.isfinite(x).all():
        raise ValueError("Expected finite, nonempty 128 x 6 fit windows")
    return (x.mean((0, 1), dtype=np.float64), np.maximum(x.std((0, 1), dtype=np.float64), 1e-6))


def normalize(x, mean, scale):
    z = (x - mean) / scale
    clipped = (np.abs(z) > 6).mean((0, 1))
    return z.clip(-6, 6).astype(np.float32), clipped


def _part(z: ZipFile, part: str, count: int) -> Windows:
    def load(prefix, dtype):
        with z.open(f"UCI HAR Dataset/{part}/{prefix}_{part}.txt") as src:
            return np.loadtxt(src, dtype=dtype)

    x = np.stack([load(f"Inertial Signals/{a}", np.float32) for a in AXES], axis=-1)
    y = load("y", np.int64) - 1
    person = load("subject", np.int64)
    if x.shape != (count, 128, 6) or not np.isfinite(x).all():
        raise ValueError(f"Invalid inertial signals in {part}")
    if y.shape != (count,) or person.shape != (count,) or set(y) != set(range(6)):
        raise ValueError(f"Invalid labels or subject count in {part}")
    return Windows(x, y, person, np.arange(1, count + 1))


def check_disjoint(splits):
    seen_people, seen_signals = set(), set()
    for name, w in splits.items():
        people = set(w.subject)
        if not people or seen_people.intersection(people):
            raise ValueError(f"Overlapping or empty subject group: {name}")
        signals = {sha256(row.tobytes()).digest() for row in w.x}
        if seen_signals.intersection(signals):
            raise ValueError(f"Repeated window across groups: {name}")
        seen_people.update(people)
        seen_signals.update(signals)


def read_development(archive, config=None):
    if config:
        u = read_json(config)["uci"]
        expected = {k: list(v) for k, v in ROLES.items()}
        if (
            u["archive_sha256"] != ARCHIVE_SHA
            or u["subjects"] != expected
            or u["columns"] != list(AXES)
            or u["labels"] != list(LABELS)
            or (u["samples"], u["hz"], u["hop"], u["clip_z"]) != (128, 50, 64, 6)
        ):
            raise ValueError("Dataset settings differ from the supported UCI release")
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive SHA-256. Use the official outer UCI 240 ZIP.")
    with ZipFile(archive) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        labels = z.read("UCI HAR Dataset/activity_labels.txt").decode("ascii").splitlines()
        if [line.split() for line in labels] != [[str(i), v] for i, v in enumerate(LABELS, 1)]:
            raise ValueError("Activity labels differ from the expected order")
        train = _part(z, "train", 7352)
        test = _part(z, "test", 2947)
    parts = {r: train.take(np.isin(train.subject, ROLES[r])) for r in DEV}
    check_disjoint({**parts, "test": test})
    for name, w in {**parts, "test": test}.items():
        if set(w.subject) != set(ROLES[name]) or set(w.y) != set(range(6)):
            raise ValueError(f"Unexpected subjects or missing class in {name}")
    if sum(len(w.y) for w in parts.values()) != len(train.y):
        raise ValueError("Unassigned training rows")
    # Structural checks only. Deliberately discard all official test examples here.
    return parts


def save_development(parts, folder, source_hash):
    check_disjoint(parts)
    mean, sd = fit_transform(parts["fit"].x)
    card = {
        "version": 1,
        "source_sha256": source_hash,
        "mean": mean.tolist(),
        "scale": sd.tolist(),
        "labels": LABELS,
        "axes": AXES,
        "roles": {},
    }
    for role in DEV:
        w = parts[role]
        x, clipped = normalize(w.x, mean, sd)
        buf = BytesIO()
        np.savez(
            buf, x=x, q=quantize_input(x), y=w.y, original_y=w.y + 1, subject=w.subject, row=w.row
        )
        path = folder / f"{role}.npz"
        atomic_write(path, buf.getvalue())
        card["roles"][role] = {
            "rows": len(w.y),
            "subjects": np.unique(w.subject).tolist(),
            "counts": np.bincount(w.y, minlength=6).tolist(),
            "clipped": clipped.tolist(),
            "sha256": digest(path),
        }
    write_json(folder / "manifest.json", card)
    return card


def load(role, folder=DATA, *, integer=False):
    if role not in DEV:
        raise ValueError("Only fit, stop and route are available for development")
    path = folder / f"{role}.npz"
    info = read_json(folder / "manifest.json")["roles"][role]
    if digest(path) != info["sha256"]:
        raise ValueError(f"Changed {role} data. Re-run prepare.")
    with np.load(path, allow_pickle=False) as a:
        return Windows(a["q" if integer else "x"], a["y"], a["subject"], a["row"])
