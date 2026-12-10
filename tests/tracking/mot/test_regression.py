"""Seeded output hashes of every MOT tracker (guards output-identical perf work).

Perf refactors of the trackers must not change their output. Each case tracks
one fixed, seeded scene (random-walk animals that cross, leave and come back;
missing and single-node poses, duplicates, false positives, low scores,
appearance vectors, shuffled detection order) with one tracker, with linking
off, on (``link_tracklets``) and closed-set (``max_tracks``). The track names
and the ``tracking_score`` values of every frame are hashed separately and
compared with the values in ``tests/assets/mot_regression_hashes.json``, so a
failure says which of the two changed and in which frames.

One animal is missing for longer than the track buffer, so each tracker starts
a new track for it and open-set linking has a gap to bridge: for every tracker
and carrier, linking changes the output (asserted).

Names are hashed exactly; scores at 10 significant digits, so the hashes hold
on every CI platform (BLAS builds may differ in the last bits). Hashing
``repr`` scores instead (``frame_digests(..., exact=True)``) checks bit-for-bit
identity on one machine.

If a change is MEANT to change tracking output, re-record with
``python tests/tracking/mot/test_regression.py`` and say why in the PR.
"""

import hashlib
import json
from pathlib import Path

import attrs
import numpy as np
import pytest
import sleap_io as sio

from conftest import build_tracker, make_scene, run_tracker
from sleap_nn.tracking.mot import MOT_TRACKER_NAMES, base, linking

N_ANIMALS = 4
N_FRAMES = 60
# Animal 1 is missing for 18 frames (22..39): longer than the track buffer, so
# the tracker cannot bridge the gap and re-identifying it is linking's job.
TRACK_BUFFER = 6

# Linking modes: off, open-set linking, closed-set linking.
LINK_MODES = {
    "off": {},
    "link": {"link_tracklets": True},
    "closed": {"max_tracks": N_ANIMALS},
}
CARRIERS = ("pose", "mask")

EXPECTED_PATH = Path(__file__).parents[2] / "assets" / "mot_regression_hashes.json"
# Hex digits kept per frame digest (enough to locate a changed frame).
FRAME_DIGEST_LEN = 4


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
    # Absences: short misses and one gap longer than the track buffer.
    traj[10:13, 0] = np.nan
    traj[22:40, 1] = np.nan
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


def _build(name: str, carrier: str, link: str, **overrides):
    params = {"track_buffer": TRACK_BUFFER, **LINK_MODES[link], **overrides}
    return build_tracker(name, carrier=carrier, **params)


def track_scene(name: str, carrier: str, link: str, exact: bool = False):
    """Track the scene; per frame: ``(frame_idx, names, scores)``.

    Scores are strings: ``.10g``, or ``repr`` when ``exact`` (bit for bit).
    """
    scene = _scene(carrier)
    names = run_tracker(_build(name, carrier, link), scene.frames)
    out = []
    for (fi, objs), row in zip(scene.frames, names):
        scores = []
        for obj in objs:
            s = obj.tracking_score
            scores.append(None if s is None else (repr(s) if exact else f"{s:.10g}"))
        out.append((int(fi), list(row), scores))
    return out


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def frame_digests(name: str, carrier: str, link: str, exact: bool = False) -> dict:
    """Whole-run and per-frame digests of the track names and scores."""
    frames = track_scene(name, carrier, link, exact=exact)
    out = {}
    for kind, col in (("names", 1), ("scores", 2)):
        per_frame = [_digest([f[0], f[col]]) for f in frames]
        out[kind] = _digest(per_frame)[:16]
        out[f"{kind}_frames"] = "".join(d[:FRAME_DIGEST_LEN] for d in per_frame)
    return out


def _key(name: str, carrier: str, link: str) -> str:
    return f"{name}/{carrier}/{link}"


def _load_expected() -> dict:
    return json.loads(EXPECTED_PATH.read_text())


CASES = [
    (name, carrier, link)
    for name in MOT_TRACKER_NAMES
    for carrier in CARRIERS
    for link in LINK_MODES
]


@pytest.mark.parametrize("name,carrier,link", CASES, ids=[_key(*c) for c in CASES])
def test_output_hash(name, carrier, link):
    """Track names and scores are unchanged for every tracker and linking mode."""
    want = _load_expected()[_key(name, carrier, link)]
    got = frame_digests(name, carrier, link)
    if all(got[k] == want[k] for k in ("names", "scores")):
        return
    frames = track_scene(name, carrier, link)
    n = FRAME_DIGEST_LEN
    problems = []
    for kind, col in (("names", 1), ("scores", 2)):
        if got[kind] == want[kind]:
            continue
        a, b = got[f"{kind}_frames"], want[f"{kind}_frames"]
        changed = [
            i
            for i in range(len(a) // n)
            if a[i * n : (i + 1) * n] != b[i * n : (i + 1) * n]
        ]
        if changed:
            fi, row = frames[changed[0]][0], frames[changed[0]][col]
            problems.append(
                f"track {kind} differ in {len(changed)} of {len(frames)} frames, "
                f"first at frame {fi} (got {row})"
            )
        else:
            problems.append(f"track {kind} differ (no single frame located)")
    pytest.fail(f"{_key(name, carrier, link)}: " + "; ".join(problems))


@pytest.mark.parametrize("carrier", CARRIERS)
@pytest.mark.parametrize("name", MOT_TRACKER_NAMES)
def test_linking_changes_output(name, carrier):
    """The scene exercises open-set linking: it relabels tracks for every tracker."""
    expected = _load_expected()
    off = expected[_key(name, carrier, "off")]["names"]
    assert expected[_key(name, carrier, "link")]["names"] != off
    assert expected[_key(name, carrier, "closed")]["names"] != off


def _link_run(name, carrier, monkeypatch, reuse, mixed_dims):
    """Track with closed-set linking; record the frames the linker extracts."""
    scene = _scene(carrier)
    if mixed_dims:
        # A frame whose FIRST vector has another dimension than the video's.
        scene.frames[20][1][0].identity_embedding = sio.Embedding(
            np.ones(8, dtype=np.float32)
        )
    tracker = _build(name, carrier, "closed")
    calls = []
    extract = linking.extract_detections
    link = base.link_tracklets

    def spy(objs, frame_idx, **kwargs):
        calls.append(frame_idx)
        return extract(objs, frame_idx, **kwargs)

    def check_given(frames, *, _detections=None, **kwargs):
        # Every handed-over extraction equals the linker's own, array for array,
        # and its arrays are read-only (an in-place write by a tracker raises).
        p = tracker.params
        pseudo = float(kwargs["calibration"].body_size)
        for (f, objs), given in zip(frames, _detections or [None] * len(frames)):
            if given is None:
                continue
            want = extract(
                objs,
                f,
                carrier=carrier,
                box_padding=p.box_padding,
                pseudo_box_size=pseudo,
                score_mode=p.score_mode,
            )
            for field in attrs.fields(type(want)):
                a, b = getattr(given, field.name), getattr(want, field.name)
                if field.name == "sources":
                    assert all(x is y for x, y in zip(a, b)) and len(a) == len(b)
                elif a is None or b is None:
                    assert a is b, field.name
                else:
                    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
                    assert np.asarray(a).shape == np.asarray(b).shape, field.name
                    if isinstance(a, np.ndarray):
                        assert not a.flags.writeable, field.name
        return link(frames, _detections=_detections, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(linking, "extract_detections", spy)
        m.setattr(base, "link_tracklets", check_given)
        if not reuse:
            m.setattr(type(tracker), "_keep_for_linking", lambda self, dets: False)
        names = run_tracker(tracker, scene.frames)
    scores = [repr(o.tracking_score) for o in scene.objects()]
    record = json.dumps(tracker.resolved["linking"], sort_keys=True)
    return (names, scores, record), calls


REUSE_CASES = [
    (name, carrier, False) for name in MOT_TRACKER_NAMES for carrier in CARRIERS
]
REUSE_CASES += [("sort", carrier, True) for carrier in CARRIERS]


@pytest.mark.parametrize(
    "name,carrier,mixed_dims",
    REUSE_CASES,
    ids=[f"{n}/{c}" + ("/mixed_dims" if m else "") for n, c, m in REUSE_CASES],
)
def test_linking_reuses_prepare_extraction(name, carrier, mixed_dims, monkeypatch):
    """Linking reuses prepare()'s extraction: same result as re-extracting.

    Only frames prepare() could not hand over are extracted again: those with
    a degenerate (single-node) pose, and one holding a vector of another
    dimension than the video's (prepare drops it, the linker would not).

    Every tracker: each handed-over frame equals a fresh extraction, array for
    array, and stays read-only (``check_given``). Sort also compares the whole
    output with a run that re-extracts every frame.
    """
    reused, calls = _link_run(name, carrier, monkeypatch, True, mixed_dims)
    if name == "sort":
        fresh, all_calls = _link_run(name, carrier, monkeypatch, False, mixed_dims)
        assert reused == fresh
        assert len(all_calls) == N_FRAMES
    assert len(calls) < N_FRAMES // 4
    assert (carrier == "pose") == bool(set(calls) - {20})  # degenerate poses
    assert (20 in calls) == mixed_dims


def test_detections_require_calibration():
    """``_detections`` is refused without the calibration it was made with."""
    scene = _scene("pose")
    run_tracker(_build("sort", "pose", "off"), scene.frames)
    with pytest.raises(ValueError, match="calibration"):
        linking.link_tracklets(scene.frames, _detections=[None] * N_FRAMES)


if __name__ == "__main__":
    from loguru import logger

    logger.remove()
    record = {_key(*case): frame_digests(*case) for case in CASES}
    EXPECTED_PATH.write_text(json.dumps(record, indent=1) + "\n", newline="\n")
    print(f"Wrote {len(record)} cases to {EXPECTED_PATH}")
