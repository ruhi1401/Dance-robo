"""
make_demo_song.py - synthesize a 40 s, 120 BPM electronic track (demo.wav) so you
can try the robot without hunting for a song. Intro -> groove -> drop -> outro. The drop
switches from A minor to C major, so the robot has different moods to react to. Pure numpy + stdlib.
"""
import wave
from pathlib import Path

import numpy as np

SR = 44100
BPM = 120
BEAT = 60.0 / BPM
BARS = 20
N = int(SR * BEAT * 4 * BARS)
rng = np.random.default_rng(1)


def env(n, decay):
    return np.exp(-np.arange(n) / (SR * decay))


def kick():
    n = int(SR * 0.3)
    t = np.arange(n) / SR
    f = 50 + 110 * np.exp(-t * 28)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.09)


def snare():
    n = int(SR * 0.22)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n) * env(n, 0.05)
    return 0.7 * noise + 0.4 * np.sin(2 * np.pi * 190 * t) * env(n, 0.04)


def hat(open_=False):
    n = int(SR * (0.18 if open_ else 0.05))
    noise = np.diff(rng.standard_normal(n + 1))
    return noise * env(n, 0.08 if open_ else 0.015) * 0.5


def tone(freq, dur, kind="saw"):
    n = int(SR * dur)
    t = np.arange(n) / SR
    if kind == "sine":
        w = np.sin(2 * np.pi * freq * t)
    elif kind == "saw":
        w = 2 * ((t * freq) % 1.0) - 1
    else:
        w = np.sign(np.sin(2 * np.pi * freq * t))
    return w * env(n, dur * 0.45)


def put(buf, sound, start_s, gain):
    i = int(start_s * SR)
    j = min(len(buf), i + len(sound))
    if i < len(buf):
        buf[i:j] += sound[: j - i] * gain


mix = np.zeros(N + SR)
K, S, H, HO = kick(), snare(), hat(), hat(True)
bass_minor = [55.0, 55.0, 65.41, 49.0]            # A1 A1 C2 G1   (A minor: moody)
arp_minor = [220, 261.63, 329.63, 392, 329.63, 261.63, 440, 392]
bass_major = [65.41, 87.31, 98.0, 65.41]          # C2 F2 G2 C2   (C major: happy)
arp_major = [261.63, 329.63, 392, 523.25, 392, 329.63, 440, 392]

for bar in range(BARS):
    t0 = bar * 4 * BEAT
    intro, groove, drop, outro = bar < 4, 4 <= bar < 8, 8 <= bar < 16, bar >= 16
    bass_notes = bass_major if drop else bass_minor      # the drop switches to a major key
    arp_notes = arp_major if drop else arp_minor
    for beat in range(4):
        tb = t0 + beat * BEAT
        if intro:
            put(mix, HO if beat % 2 else H, tb + BEAT / 2, 0.18)
            if beat == 0:                      # soft A-minor chord: A C E
                for f in (110.0, 130.81, 164.81):
                    put(mix, tone(f, 4 * BEAT, "sine"), tb, 0.06)
        g = 0.45 if groove else (0.6 if outro else 1.0)   # groove softer than the drop
        if groove or drop or (outro and bar < 18):
            put(mix, K, tb, 0.9 * g)
            put(mix, tone(bass_notes[bar % 4], BEAT * 0.9), tb + BEAT / 2, 0.22 * g)
        if groove or drop:
            put(mix, H, tb + BEAT / 2, 0.3 * g)
        if drop:
            if beat % 2 == 1:
                put(mix, S, tb, 0.55)
            put(mix, H, tb, 0.25)
            put(mix, tone(bass_notes[bar % 4], BEAT * 0.45), tb, 0.2)
            for e in range(2):
                note = arp_notes[(beat * 2 + e + bar) % len(arp_notes)]
                put(mix, tone(note, BEAT * 0.45, "sq"), tb + e * BEAT / 2, 0.16)

mix = mix[: N + SR // 2]
mix = np.tanh(mix * 0.9)
mix = mix / np.max(np.abs(mix)) * 0.9
pcm = (mix * 32767).astype(np.int16)

out = Path(__file__).with_name("demo.wav")
with wave.open(str(out), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(f"wrote {out} ({len(pcm) / SR:.1f}s)")
