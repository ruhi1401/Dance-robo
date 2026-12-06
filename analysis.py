"""
analysis.py - listen to a song (with librosa) and extract what the robot needs:
beat times, per-beat loudness / brightness / punchiness, and a mel spectrogram
for the equalizer bars.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOP = 512
SR = 22050
N_BANDS = 28


@dataclass
class Analysis:
    path: str
    duration: float
    tempo: float
    beat_times: np.ndarray
    beat_energy: np.ndarray       # 0..1 loudness around each beat
    beat_brightness: np.ndarray   # 0..1 spectral centroid (dull -> shiny)
    beat_onset: np.ndarray        # 0..1 how punchy each beat is
    beat_valence: np.ndarray      # 0..1 dark/minor -> bright/major
    beat_arousal: np.ndarray      # 0..1 relaxed -> energetic
    mel: np.ndarray               # (frames, N_BANDS) 0..1 for the equalizer
    hop: int = HOP
    sr: int = SR


# Krumhansl-Kessler key profiles: how strongly each of the 12 notes (C, C#, ...)
# is expected in a major / minor key.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def mode_score(chroma_vec) -> float:
    """> 0 means the notes fit a MAJOR key best, < 0 means MINOR (about -0.5 .. 0.5)."""
    c = np.asarray(chroma_vec, float)
    if c.std() < 1e-9:
        return 0.0
    major = max(np.corrcoef(c, np.roll(_MAJOR, k))[0, 1] for k in range(12))
    minor = max(np.corrcoef(c, np.roll(_MINOR, k))[0, 1] for k in range(12))
    return float(major - minor)


def tempo_term(tempo: float) -> float:
    """70 BPM -> 0 (slow), 140 BPM -> 1 (fast)."""
    return float(np.clip((tempo - 70.0) / 70.0, 0.0, 1.0))


def valence_from(mode_scores, tempo: float) -> np.ndarray:
    """Happiness guess: mostly major-vs-minor, a little tempo."""
    vmode = np.clip(0.5 + 2.5 * np.asarray(mode_scores, float), 0.0, 1.0)
    return np.clip(0.7 * vmode + 0.3 * tempo_term(tempo), 0.0, 1.0)


def arousal_from(energy, onset, tempo: float) -> np.ndarray:
    """Energy guess: loudness, punchiness and tempo."""
    return np.clip(0.4 * np.asarray(energy, float) + 0.2 * np.asarray(onset, float)
                   + 0.4 * tempo_term(tempo), 0.0, 1.0)


def _norm(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [5, 95])
    if hi - lo < 1e-9:
        return np.full_like(x, 0.5, dtype=float)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def analyze(path: str) -> Analysis:
    import librosa  # imported here so the error message below is friendly

    y, sr = librosa.load(path, sr=SR, mono=True)
    duration = float(len(y) / sr)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)

    if len(beat_times) < 8:   # no clear beat found -> fall back to a steady grid
        tempo = tempo if tempo > 40 else 110.0
        beat_times = np.arange(0.5, duration, 60.0 / tempo)
        beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=HOP)

    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]

    n_frames = len(rms)
    edges = np.concatenate([beat_frames, [min(n_frames, beat_frames[-1] + int(sr * 0.5 / HOP))]])
    energy, bright, onset = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        a = int(min(a, n_frames - 1))
        b = int(max(a + 1, min(b, n_frames)))
        energy.append(rms[a:b].mean())
        bright.append(centroid[a:b].mean())
        onset.append(onset_env[a:min(a + 4, len(onset_env))].max())
    beat_energy = _smooth(_norm(np.array(energy)))
    beat_brightness = _smooth(_norm(np.array(bright)))
    beat_onset = _norm(np.array(onset))

    # --- mood: which key (major / minor) are the notes in, around each beat? ---
    try:                                   # drums confuse key detection: use the tonal part only
        y_tonal = librosa.effects.harmonic(y, margin=3.0)
    except Exception:
        y_tonal = y
    chroma = librosa.feature.chroma_stft(y=y_tonal, sr=sr, hop_length=HOP)
    n_chroma = chroma.shape[1]
    nb = len(beat_frames)
    scores = []
    for i in range(nb):
        lo = int(beat_frames[max(0, i - 8)])
        hi = int(beat_frames[min(nb - 1, i + 8)]) + 1
        lo = min(max(lo, 0), n_chroma - 1)
        hi = min(max(hi, lo + 1), n_chroma)
        scores.append(mode_score(chroma[:, lo:hi].mean(axis=1)))
    beat_valence = _smooth(valence_from(scores, tempo))
    beat_arousal = _smooth(arousal_from(beat_energy, beat_onset, tempo))

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_BANDS, hop_length=HOP)
    mel_db = librosa.power_to_db(mel, ref=np.max)          # <= 0 dB
    mel01 = np.clip((mel_db + 60.0) / 60.0, 0.0, 1.0).T    # (frames, bands)

    return Analysis(path, duration, tempo, np.asarray(beat_times, float),
                    beat_energy, beat_brightness, beat_onset,
                    beat_valence, beat_arousal, mel01)
