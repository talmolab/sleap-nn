"""Seeded output hashes of every MOT tracker (guards output-identical perf work).

Perf refactors of the trackers must not change their output. Each case tracks
one fixed, seeded scene (random-walk animals that cross, leave and come back;
missing and single-node poses, duplicates, false positives, low scores,
appearance vectors, shuffled detection order) with one tracker, with linking
off, on (``link_tracklets``) and closed-set (``max_tracks``), and compares a
hash of every detection's track name and ``tracking_score`` with the value
recorded from the code before the refactor.

Names are hashed exactly; scores at 10 significant digits, so the hashes hold
on every CI platform (BLAS builds may differ in the last bits). Bit-for-bit
identity on one machine is checked separately, with ``repr`` scores, by the
before/after benchmarks of the perf change.

If a change is MEANT to change tracking output, re-record with
``python tests/tracking/mot/test_regression.py`` and say why in the PR.
"""

import hashlib

import numpy as np
import pytest

from conftest import build_tracker, make_scene, run_tracker
from sleap_nn.tracking.mot import MOT_TRACKER_NAMES

N_ANIMALS = 4
N_FRAMES = 60

# Linking modes: off, open-set linking, closed-set linking.
LINK_MODES = {
    "off": {},
    "link": {"link_tracklets": True},
    "closed": {"max_tracks": N_ANIMALS},
}


def _trajectories(seed: int = 7) -> np.ndarray:
    """``(T, N, 2)`` random walks in a 320 x 240 arena, with absences."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform([40, 40], [280, 200], (N_ANIMALS, 2))
    vel = rng.normal(0, 2.0, (N_ANIMALS, 2))
    traj = np.empty((N_FRAMES, N_ANIMALS, 2))
    for t in range(N_FRAMES):
        vel = 0.9 * vel + rng.normal(0, 1.2, (N_ANIMALS, 2))
        pos = np.clip(pos + vel, [20, 20], [300, 220])
        traj[t] = pos
    # Absences: short misses and one long gap (re-ID by linking).
    traj[10:13, 0] = np.nan
    traj[25:40, 1] = np.nan
    traj[rng.random((N_FRAMES, N_ANIMALS)) < 0.04] = np.nan
    return traj


def _scene(carrier: str):
    rng = np.random.default_rng(11)
    return make_scene(
        _trajectories(),
        carrier=carrier,
        scores=rng.uniform(0.3, 1.0, (N_FRAMES, N_ANIMALS)),
        heading=rng.uniform(-np.pi, np.pi, (N_FRAMES, N_ANIMALS)),
        nan_node_prob=0.35,
        min_visible=1,
        position_noise=1.5,
        embeddings=True,
        embedding_noise=0.3,
        duplicates=[(5, 2), (30, 0), (44, 3)],
        false_positives=[(8, (300.0, 30.0), 0.9), (50, (30.0, 220.0), 0.4)],
        shuffle=True,
        seed=3,
    )


def output_hash(name: str, carrier: str, link: str, exact: bool = False) -> str:
    """Hash of the track names and scores of one tracker run.

    ``exact=True`` hashes the scores' ``repr`` (bit for bit, one machine).
    """
    scene = _scene(carrier)
    tracker = build_tracker(name, carrier=carrier, **LINK_MODES[link])
    names = run_tracker(tracker, scene.frames)
    h = hashlib.sha256()
    for (fi, objs), row in zip(scene.frames, names):
        for j, (obj, track) in enumerate(zip(objs, row)):
            score = obj.tracking_score
            if score is not None:
                score = repr(score) if exact else f"{score:.10g}"
            h.update(f"{fi}|{j}|{track}|{score};".encode())
    return h.hexdigest()[:16]


# Recorded from the code before the MOT perf refactor (origin/main 20ed2efe).
EXPECTED = {
    ("sort", "pose", "off"): "cf617374292d7eab",
    ("sort", "pose", "link"): "8c5a5dbb2ce44011",
    ("sort", "pose", "closed"): "a6b63f02d438c1f9",
    ("sort", "mask", "off"): "fa36b9f4a6b32693",
    ("sort", "mask", "link"): "fa36b9f4a6b32693",
    ("sort", "mask", "closed"): "1b627a7bb82e6b7a",
    ("deepsort", "pose", "off"): "f988ea078c9a867f",
    ("deepsort", "pose", "link"): "e7d7af12e25bdbcc",
    ("deepsort", "pose", "closed"): "fa66a3a268b4a525",
    ("deepsort", "mask", "off"): "e6cf59a99f6ffe6f",
    ("deepsort", "mask", "link"): "e6cf59a99f6ffe6f",
    ("deepsort", "mask", "closed"): "7ed05d77f3a20aa5",
    ("strongsort", "pose", "off"): "ba63281f07eeba49",
    ("strongsort", "pose", "link"): "ba63281f07eeba49",
    ("strongsort", "pose", "closed"): "ff60a42b021f5ebe",
    ("strongsort", "mask", "off"): "375165ec481f5823",
    ("strongsort", "mask", "link"): "375165ec481f5823",
    ("strongsort", "mask", "closed"): "2ba69faa8f0cef91",
    ("bytetrack", "pose", "off"): "5f5f85c3e30c984b",
    ("bytetrack", "pose", "link"): "5f5f85c3e30c984b",
    ("bytetrack", "pose", "closed"): "e7a128d4df46c0fe",
    ("bytetrack", "mask", "off"): "03cf7854bafa14bc",
    ("bytetrack", "mask", "link"): "03cf7854bafa14bc",
    ("bytetrack", "mask", "closed"): "1c90c5b98eb11e98",
    ("botsort", "pose", "off"): "b946ba2083ed09f2",
    ("botsort", "pose", "link"): "b946ba2083ed09f2",
    ("botsort", "pose", "closed"): "66deffa33b4e857d",
    ("botsort", "mask", "off"): "d3842a44a2b1f574",
    ("botsort", "mask", "link"): "d3842a44a2b1f574",
    ("botsort", "mask", "closed"): "3c290ad1e4e70abe",
    ("ocsort", "pose", "off"): "7d9a5cd4385523fd",
    ("ocsort", "pose", "link"): "7d9a5cd4385523fd",
    ("ocsort", "pose", "closed"): "7d9a5cd4385523fd",
    ("ocsort", "mask", "off"): "1d4eb04cdb4cf178",
    ("ocsort", "mask", "link"): "1d4eb04cdb4cf178",
    ("ocsort", "mask", "closed"): "c52be20156e18b1e",
    ("deepocsort", "pose", "off"): "686dd6089b1a5d08",
    ("deepocsort", "pose", "link"): "686dd6089b1a5d08",
    ("deepocsort", "pose", "closed"): "686dd6089b1a5d08",
    ("deepocsort", "mask", "off"): "feee26cc9fed59ec",
    ("deepocsort", "mask", "link"): "feee26cc9fed59ec",
    ("deepocsort", "mask", "closed"): "707757ae5d407dcf",
}


@pytest.mark.parametrize("link", list(LINK_MODES))
@pytest.mark.parametrize("carrier", ["pose", "mask"])
@pytest.mark.parametrize("name", MOT_TRACKER_NAMES)
def test_output_hash(name, carrier, link):
    """Track names and scores are unchanged for every tracker and linking mode."""
    assert output_hash(name, carrier, link) == EXPECTED[(name, carrier, link)]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    for name in MOT_TRACKER_NAMES:
        for carrier in ("pose", "mask"):
            for link in LINK_MODES:
                key = (name, carrier, link)
                print(f"    {key!r}: {output_hash(*key)!r},")
