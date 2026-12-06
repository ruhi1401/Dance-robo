"""Tests for the pure-math parts (no pygame / librosa needed).  Run:  python -m pytest"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analysis as A  # noqa: E402
import moves as M  # noqa: E402


def test_key_detection_major_vs_minor():
    for k in (0, 3, 7):
        assert A.mode_score(np.roll(A._MAJOR, k)) > 0.2
        assert A.mode_score(np.roll(A._MINOR, k)) < -0.2


def test_skeleton_bones_and_floor_contact():
    for mv in M._ALL:
        p = M.skeleton_points(mv.pose)
        d = lambda a, b: math.dist(p[a], p[b])
        assert abs(d("hip", "neck") - M.TORSO) < 1e-6
        assert abs(d("l_knee", "l_foot") - M.SHIN) < 1e-6
        assert abs(max(p["l_foot"][1], p["r_foot"][1]) - mv.pose["dy"]) < 1e-6


def test_mirror_is_an_involution():
    for mv in M._ALL:
        assert M.mirror_pose(M.mirror_pose(mv.pose)) == mv.pose


def test_every_mood_has_gentle_moves():
    for mood in M.MOODS:
        assert any(m.level == 0 for m in M.MOVES_BY_MOOD[mood])


def test_mood_quadrants():
    assert M.mood_of(0.8, 0.9) == "happy"
    assert M.mood_of(0.8, 0.2) == "calm"
    assert M.mood_of(0.2, 0.2) == "sad"
    assert M.mood_of(0.2, 0.9) == "angry"


def _song(valence, arousal):
    n = len(valence)
    t = np.arange(n) * 0.5
    a = np.asarray(arousal, float)
    return M.choreograph(t, a, a, a, np.asarray(valence, float), a)


def test_choreographer_finds_all_four_moods():
    v = np.repeat([0.2, 0.8, 0.8, 0.2], 16)
    a = np.repeat([0.2, 0.2, 0.9, 0.9], 16)
    ch = _song(v, a)
    assert [ch.moods[1 + i] for i in range(0, 64, 16)] == ["sad", "calm", "happy", "angry"]


def test_animation_is_smooth_and_lands_on_beat():
    v = np.repeat([0.2, 0.8], 32)
    a = np.repeat([0.3, 0.9], 32)
    ch = _song(v, a)
    prev = None
    for t in np.arange(-0.5, ch.grid[-1], 1 / 60):
        pose, sx, name, i, phase = M.pose_at(float(t), ch)
        pts = M.skeleton_points(pose, (500, 455), 100, sx)
        cur = np.array([c for xy in pts.values() for c in xy])
        assert np.isfinite(cur).all() and 0 <= phase <= 1
        if prev is not None:
            assert np.abs(cur - prev).max() < 120      # no teleporting limbs
        prev = cur


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
