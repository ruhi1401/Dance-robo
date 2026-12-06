"""
moves.py - the robot's body, its dance moves, and the "choreographer".

No pygame / librosa in here, only math, so it is easy to test and tweak.

Coordinates: "units" where the torso is 1.0 long. dance_robot.py multiplies by
a pixel scale. Screen-style axes: x to the right, y DOWN.

Angles are in degrees:
  * arms / legs: 0 = pointing straight down, +90 = pointing screen-right,
    180 = straight up.  Forearms and shins are RELATIVE to their upper limb.
  * torso / head: 0 = upright, + = leaning to screen-right.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# Body dimensions (units)
# ----------------------------------------------------------------------------
TORSO = 1.0
SHOULDER_W = 0.32
HIP_W = 0.17
UPPER_ARM = 0.55
FOREARM = 0.50
THIGH = 0.65
SHIN = 0.65
HEAD_R = 0.27

NEUTRAL = dict(torso=0, head=0,
               l_arm=-14, l_fore=-8, r_arm=14, r_fore=8,
               l_leg=-8, l_shin=8, r_leg=8, r_shin=-8,
               dx=0.0, dy=0.0)


def make_pose(**kw) -> dict:
    p = dict(NEUTRAL)
    p.update(kw)
    return p


def mirror_pose(p: dict) -> dict:
    """Left <-> right flip of a pose."""
    return dict(
        torso=-p["torso"], head=-p["head"],
        l_arm=-p["r_arm"], l_fore=-p["r_fore"],
        r_arm=-p["l_arm"], r_fore=-p["l_fore"],
        l_leg=-p["r_leg"], l_shin=-p["r_shin"],
        r_leg=-p["l_leg"], r_shin=-p["l_shin"],
        dx=-p["dx"], dy=p["dy"],
    )


def lerp_pose(a: dict, b: dict, t: float) -> dict:
    return {k: a[k] + (b[k] - a[k]) * t for k in a}


# ----------------------------------------------------------------------------
# Moods
# ----------------------------------------------------------------------------
MOODS = ("sad", "calm", "happy", "angry")

# label: shown on screen      hue: robot / background colour
# dip:   how hard the knees bounce on the beat     sway: slow body sway (deg)
# hold:  beats each move lasts (sad/calm move slowly: 2 beats per move)
MOOD_STYLE = {
    "sad":   dict(label="SAD",     hue=0.62, dip=0.35, sway=3.0, hold=2, bg=0.07),
    "calm":  dict(label="CALM",    hue=0.46, dip=0.50, sway=5.0, hold=2, bg=0.09),
    "happy": dict(label="HAPPY",   hue=0.11, dip=1.00, sway=0.0, hold=1, bg=0.13),
    "angry": dict(label="INTENSE", hue=0.00, dip=1.30, sway=0.0, hold=1, bg=0.12),
}


def mood_of(valence: float, arousal: float) -> str:
    """valence: 0 = dark/minor ... 1 = bright/major.  arousal: 0 = relaxed ... 1 = energetic."""
    if valence >= 0.5:
        return "happy" if arousal >= 0.5 else "calm"
    return "angry" if arousal >= 0.5 else "sad"


def intensity_of(arousal: float) -> int:
    return 0 if arousal < 0.38 else (1 if arousal < 0.62 else 2)


# ----------------------------------------------------------------------------
# Moves
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Move:
    name: str
    mood: str
    level: int            # 0 = small / gentle, 1 = medium, 2 = big
    pose: dict = field(compare=False)
    spin: bool = False

    def mirrored(self) -> "Move":
        name = self.name[:-1] if self.name.endswith("~") else self.name + "~"
        return Move(name, self.mood, self.level, mirror_pose(self.pose), self.spin)


_ALL: list[Move] = []


def _both(name: str, mood: str, level: int, spin: bool = False, **kw):
    m = Move(name, mood, level, make_pose(**kw), spin)
    _ALL.append(m)
    _ALL.append(m.mirrored())


# ---- SAD: slow, heavy, head down -------------------------------------------
_both("slump", "sad", 0, torso=12, head=30, l_arm=-6, l_fore=4, r_arm=6,
      r_fore=-4, l_leg=-6, l_shin=10, r_leg=6, r_shin=-10)
_both("droop-sway", "sad", 0, torso=-9, head=26, l_arm=-8, r_arm=12, dx=-0.15,
      l_leg=-12, l_shin=16, r_leg=6, r_shin=-8)
_both("hug-self", "sad", 0, torso=8, head=24, l_arm=40, l_fore=100,
      r_arm=-40, r_fore=-100)
_both("hand-on-heart", "sad", 0, torso=6, head=22, l_arm=-8, l_fore=4,
      r_arm=-40, r_fore=-100)
_both("longing-reach", "sad", 1, torso=-8, head=20, l_arm=-100, l_fore=10,
      r_arm=10, r_fore=-6, dx=-0.1)

# ---- CALM: smooth, flowing --------------------------------------------------
_both("sway", "calm", 0, torso=-7, head=-12, l_arm=-30, l_fore=-15, r_arm=22,
      r_fore=25, dx=-0.18, l_leg=-14, l_shin=14, r_leg=4, r_shin=-4)
_both("head-bob", "calm", 0, torso=5, head=14, l_arm=-22, r_arm=22, l_fore=-30,
      r_fore=30)
_both("float-arms", "calm", 0, torso=3, head=-6, l_arm=-100, l_fore=20,
      r_arm=100, r_fore=-20)
_both("slow-reach", "calm", 0, torso=-5, head=-8, l_arm=-95, l_fore=-10,
      r_arm=18, dx=-0.1)
_both("tai-chi", "calm", 1, torso=-4, head=6, l_arm=-50, l_fore=-80, r_arm=45,
      r_fore=-60, l_leg=-18, l_shin=22, r_leg=10, r_shin=-14, dx=-0.12)
_both("step-touch", "calm", 1, torso=4, l_arm=-40, l_fore=-50, r_arm=40,
      r_fore=50, l_leg=-32, l_shin=32, dx=-0.25)

# ---- HAPPY: bouncy, arms up, jumping ---------------------------------------
_both("shimmy", "happy", 0, torso=6, head=8, l_arm=-60, l_fore=-100,
      r_arm=60, r_fore=100)
_both("wave", "happy", 1, torso=5, head=8, l_arm=-150, l_fore=-28, r_arm=12,
      r_fore=10)
_both("disco-point", "happy", 1, torso=7, head=-8, l_arm=-145, l_fore=0,
      r_arm=28, r_fore=0, l_leg=-14, l_shin=14, r_leg=14, r_shin=-14)
_both("robot-arms", "happy", 1, l_arm=-90, l_fore=-90, r_arm=90, r_fore=90,
      head=10)
_both("skip", "happy", 1, torso=-5, l_arm=-60, l_fore=-50, r_arm=40,
      r_fore=30, l_leg=-12, l_shin=36, r_leg=38, r_shin=-8, dy=-0.25)
_both("jump", "happy", 2, l_arm=-160, l_fore=-10, r_arm=160, r_fore=10,
      l_leg=-22, l_shin=45, r_leg=22, r_shin=-45, dy=-0.55)
_both("cheer", "happy", 2, torso=-6, head=-10, l_arm=-155, l_fore=-30,
      r_arm=150, r_fore=25, l_leg=-16, l_shin=38, r_leg=16, r_shin=-38,
      dy=-0.35)
_both("spin", "happy", 2, spin=True, l_arm=-100, l_fore=-10, r_arm=100,
      r_fore=10, l_leg=-4, l_shin=4, r_leg=4, r_shin=-4)

# ---- INTENSE: aggressive, wide, stomping -----------------------------------
_both("wide-stance", "angry", 0, torso=0, head=-4, l_arm=-40, l_fore=100,
      r_arm=40, r_fore=-100, l_leg=-35, l_shin=35, r_leg=35, r_shin=-35)
_both("robot-alt", "angry", 1, l_arm=-90, l_fore=-90, r_arm=25, r_fore=60,
      torso=-4, l_leg=-20, l_shin=20, r_leg=20, r_shin=-20)
_both("fist-pump", "angry", 1, torso=-6, head=-6, l_arm=-150, l_fore=40,
      r_arm=30, r_fore=-70, l_leg=-28, l_shin=28, r_leg=28, r_shin=-28)
_both("punch", "angry", 1, torso=-8, head=-8, l_arm=-95, l_fore=0, r_arm=20,
      r_fore=-100, l_leg=-30, l_shin=30, r_leg=22, r_shin=-22, dx=-0.1)
_both("stomp", "angry", 1, torso=-4, l_arm=-60, l_fore=-80, r_arm=60,
      r_fore=80, l_leg=-6, l_shin=6, r_leg=60, r_shin=-50)
_both("headbang", "angry", 2, torso=24, head=20, l_arm=-62, l_fore=-115,
      r_arm=62, r_fore=115, l_leg=-18, l_shin=22, r_leg=18, r_shin=-22)
_both("kick", "angry", 2, torso=-9, l_arm=-100, l_fore=-20, r_arm=100,
      r_fore=20, l_leg=-6, l_shin=6, r_leg=62, r_shin=-8, dx=-0.12)

MOVES_BY_MOOD: dict[str, list[Move]] = {m: [] for m in MOODS}
for _m in _ALL:
    MOVES_BY_MOOD[_m.mood].append(_m)

REST = Move("rest", "calm", 0, make_pose())


# ----------------------------------------------------------------------------
# Skeleton (forward kinematics)
# ----------------------------------------------------------------------------
def _down(a: float):
    r = math.radians(a)
    return math.sin(r), math.cos(r)


def _up(a: float):
    r = math.radians(a)
    return math.sin(r), -math.cos(r)


def _add(p, d, s):
    return p[0] + d[0] * s, p[1] + d[1] * s


def skeleton_points(pose: dict, origin=(0.0, 0.0), scale: float = 1.0,
                    sx: float = 1.0) -> dict:
    """
    Turn a pose into 2D joint positions.
    origin = (x, y) of the floor under the robot; feet stay on the floor
    automatically, `dy` < 0 lifts the robot into the air.
    sx < 1 squeezes the body horizontally (cheap "spin" illusion; negative = back).
    """
    t = pose["torso"]
    right = (math.cos(math.radians(t)), math.sin(math.radians(t)))

    hip = (0.0, 0.0)
    hip_l = _add(hip, right, -HIP_W)
    hip_r = _add(hip, right, HIP_W)

    neck = _add(hip, _up(t), TORSO)
    sh_l = _add(neck, right, -SHOULDER_W)
    sh_r = _add(neck, right, SHOULDER_W)
    head = _add(neck, _up(t + pose["head"]), HEAD_R * 1.35)
    antenna = _add(head, _up(t + pose["head"]), HEAD_R * 1.9)

    l_elbow = _add(sh_l, _down(pose["l_arm"]), UPPER_ARM)
    l_hand = _add(l_elbow, _down(pose["l_arm"] + pose["l_fore"]), FOREARM)
    r_elbow = _add(sh_r, _down(pose["r_arm"]), UPPER_ARM)
    r_hand = _add(r_elbow, _down(pose["r_arm"] + pose["r_fore"]), FOREARM)

    l_knee = _add(hip_l, _down(pose["l_leg"]), THIGH)
    l_foot = _add(l_knee, _down(pose["l_leg"] + pose["l_shin"]), SHIN)
    r_knee = _add(hip_r, _down(pose["r_leg"]), THIGH)
    r_foot = _add(r_knee, _down(pose["r_leg"] + pose["r_shin"]), SHIN)

    pts = dict(hip=hip, hip_l=hip_l, hip_r=hip_r, neck=neck, sh_l=sh_l,
               sh_r=sh_r, head=head, antenna=antenna,
               l_elbow=l_elbow, l_hand=l_hand, r_elbow=r_elbow, r_hand=r_hand,
               l_knee=l_knee, l_foot=l_foot, r_knee=r_knee, r_foot=r_foot)

    # keep feet on the floor (floor is y = 0), then apply jump lift + dx
    lowest = max(pts["l_foot"][1], pts["r_foot"][1])
    shift_y = -lowest + pose["dy"]
    shift_x = pose["dx"]
    out = {}
    for k, (x, y) in pts.items():
        x = x * sx                      # squeeze around the hip axis
        out[k] = (origin[0] + (x + shift_x) * scale,
                  origin[1] + (y + shift_y) * scale)
    return out


# ----------------------------------------------------------------------------
# Choreographer: music analysis -> a move for every beat
# ----------------------------------------------------------------------------
def kmeans(x: np.ndarray, k: int, iters: int = 30):
    """Tiny k-means (numpy only). Deterministic init spread over feature 0."""
    n = len(x)
    k = max(1, min(k, n))
    order = np.argsort(x[:, 0])
    c = x[order[np.linspace(0, n - 1, k).astype(int)]].astype(float).copy()
    lab = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((x[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(0)
    return lab, c


def ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 0.5 - 0.5 * math.cos(math.pi * p)


@dataclass
class Choreography:
    grid: np.ndarray          # beat times, padded at both ends
    moves: list               # one Move per grid entry
    energy: np.ndarray        # 0..1 per grid entry
    brightness: np.ndarray    # 0..1 per grid entry
    valence: np.ndarray       # 0..1 (dark/minor -> bright/major)
    arousal: np.ndarray       # 0..1 (relaxed -> energetic)
    moods: list               # "sad" | "calm" | "happy" | "angry" per grid entry
    levels: np.ndarray        # 0/1/2 intensity per grid entry
    period: float             # average seconds per beat


def _smooth_rows(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k:
        return x
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid")
                     for j in range(x.shape[1])], axis=1)


def choreograph(beat_times, beat_energy, beat_brightness, beat_onset,
                beat_valence, beat_arousal,
                beats_per_bar: int = 4, seed: int = 7) -> Choreography:
    """
    1. Group beats into bars and describe each bar by
       [arousal, valence, brightness, punchiness].
    2. Cluster the bars with k-means into song "sections".
    3. Every section gets a MOOD from its average valence/arousal:
          bright + energetic -> HAPPY      bright + relaxed -> CALM
          dark   + energetic -> INTENSE    dark   + relaxed -> SAD
       and an intensity (small / medium / big moves) from its arousal.
    4. Build a 4-beat phrase per bar from that mood's move pool. Sad and calm
       moods move slowly (2 beats per move). Repeating sections repeat (and
       mirror) their phrase, like real choreography.
    """
    rng = random.Random(seed)
    beat_times = np.asarray(beat_times, float)
    n = len(beat_times)
    period = float(np.median(np.diff(beat_times))) if n > 1 else 0.5

    n_bars = int(math.ceil(n / beats_per_bar))
    feats = np.zeros((n_bars, 4))
    for b in range(n_bars):
        s = slice(b * beats_per_bar, (b + 1) * beats_per_bar)
        feats[b] = [np.mean(beat_arousal[s]), np.mean(beat_valence[s]),
                    np.mean(beat_brightness[s]), np.mean(beat_onset[s])]
    feats = _smooth_rows(feats, 3)                  # avoid flickering moods

    span = feats.max(0) - feats.min(0)
    span[span < 1e-9] = 1.0
    z = (feats - feats.min(0)) / span * np.array([1.5, 1.5, 0.7, 0.7])
    lab, _ = kmeans(z, 4)

    section = {}
    for c in np.unique(lab):
        a, v = feats[lab == c, 0].mean(), feats[lab == c, 1].mean()
        section[int(c)] = (mood_of(v, a), intensity_of(a))

    moves: list[Move] = []
    moods: list[str] = []
    levels: list[int] = []
    prev_phrase, prev_label, flip = None, None, False
    last = REST
    for b in range(n_bars):
        label = int(lab[b])
        mood, lvl = section[label]
        if prev_phrase is not None and label == prev_label:
            flip = not flip
            phrase = [m.mirrored() for m in prev_phrase] if flip else prev_phrase
        else:
            flip = False
            pool = [m for m in MOVES_BY_MOOD[mood] if m.level <= lvl]
            hold = MOOD_STYLE[mood]["hold"]
            phrase = []
            for _ in range(max(1, beats_per_bar // hold)):
                choices = [m for m in pool
                           if m.name.rstrip("~") != last.name.rstrip("~")]
                last = rng.choice(choices or pool)
                phrase.extend([last] * hold)
            prev_phrase = phrase
        prev_label = label
        moves.extend(phrase)
        moods.extend([mood] * beats_per_bar)
        levels.extend([lvl] * beats_per_bar)
    moves, moods, levels = moves[:n], moods[:n], levels[:n]

    grid = np.concatenate([[beat_times[0] - period], beat_times,
                           [beat_times[-1] + period, beat_times[-1] + 2 * period]])
    pad = lambda a, lo: np.concatenate([[lo], np.asarray(a, float), [a[-1], a[-1]]])
    return Choreography(
        grid=grid,
        moves=[REST] + moves + [moves[-1], moves[-1]],
        energy=pad(beat_energy, 0.2),
        brightness=pad(beat_brightness, 0.5),
        valence=pad(beat_valence, beat_valence[0]),
        arousal=pad(beat_arousal, 0.2),
        moods=[moods[0]] + moods + [moods[-1], moods[-1]],
        levels=np.array([0] + levels + [levels[-1], levels[-1]]),
        period=period)


def pose_at(t: float, ch: Choreography):
    """
    Pose of the robot at song-time t.
    Returns (pose, sx, move_name, beat_index, phase).
    The pose for beat i is reached exactly ON the beat (phase 1.0 of the
    previous interval), then the knees dip and spring back. Sad/calm moods
    add a slow body sway so held moves never look frozen.
    """
    g = ch.grid
    i = int(np.searchsorted(g, t, side="right")) - 1
    i = min(max(i, 0), len(g) - 2)
    span = g[i + 1] - g[i]
    phase = min(1.0, max(0.0, (t - g[i]) / span))

    a, b = ch.moves[i], ch.moves[i + 1]
    e = ease(phase)
    pose = lerp_pose(a.pose, b.pose, e)
    style = MOOD_STYLE[ch.moods[i]]

    dip = (1.0 - phase) ** 3 * (0.35 + 0.65 * float(ch.energy[i])) * style["dip"]
    pose["l_leg"] -= 22 * dip
    pose["l_shin"] += 26 * dip
    pose["r_leg"] += 22 * dip
    pose["r_shin"] -= 26 * dip
    pose["torso"] += 3 * dip * (1 if i % 2 else -1)

    if style["sway"]:
        w = 2 * math.pi * t / (ch.period * 4)
        pose["torso"] += style["sway"] * math.sin(w)
        pose["head"] += 0.8 * style["sway"] * math.sin(w + 1.0)

    sx = math.cos(2 * math.pi * e) if b.spin else 1.0
    return pose, sx, b.name, i, phase
