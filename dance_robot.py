#!/usr/bin/env python3
"""
Dance Robot - a robot that listens to a song, feels its mood, and dances to it.

    python dance_robot.py                 # dances to the built-in demo track
    python dance_robot.py mysong.mp3      # dances to your own music
    python dance_robot.py song.mp3 --offset 0.08   # fix audio/visual lag

Moods it recognises: SAD, CALM, HAPPY, INTENSE (each has its own moves,
colours, face and effects).

Keys:  SPACE pause   R restart   D debug overlay   ESC / Q quit
"""
from __future__ import annotations

import argparse
import colorsys
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

from moves import MOOD_STYLE, choreograph, pose_at, skeleton_points

W, H = 1000, 620
FLOOR_Y = H - 165
SCALE = 100.0
HERE = Path(__file__).resolve().parent


def hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0, min(1, s)), max(0, min(1, v)))
    return int(r * 255), int(g * 255), int(b * 255)


def shade(c, f):
    return tuple(max(0, min(255, int(x * f))) for x in c)


EYE_COLOR = {"sad": (0.60, 0.45), "calm": (0.46, 0.35),
             "happy": (0.14, 0.55), "angry": (0.0, 0.90)}   # (hue, saturation)


def draw_robot(pg, surf, pts, color, glow, mood, hue):
    """Draw the robot from skeleton points. `glow` (0..1) lights up eyes + chest."""
    limb = int(SCALE * 0.14)
    dark = shade(color, 0.55)

    def limb_line(a, b, c, w=limb):
        pg.draw.line(surf, c, pts[a], pts[b], w)
        pg.draw.circle(surf, c, (int(pts[b][0]), int(pts[b][1])), w // 2)

    # back-to-front: legs, arms, torso, head
    for side in ("l", "r"):
        limb_line(f"hip_{side}", f"{side}_knee", dark)
        limb_line(f"{side}_knee", f"{side}_foot", dark)
        pg.draw.circle(surf, color, (int(pts[f"{side}_foot"][0]),
                                      int(pts[f"{side}_foot"][1])), int(limb * 0.85))
    for side in ("l", "r"):
        limb_line(f"sh_{side}", f"{side}_elbow", dark, int(limb * 0.9))
        limb_line(f"{side}_elbow", f"{side}_hand", dark, int(limb * 0.9))
        pg.draw.circle(surf, color, (int(pts[f"{side}_hand"][0]),
                                      int(pts[f"{side}_hand"][1])), int(limb * 0.75))

    torso = [pts["sh_l"], pts["sh_r"], pts["hip_r"], pts["hip_l"]]
    pg.draw.polygon(surf, color, torso)
    pg.draw.polygon(surf, shade(color, 1.3), torso, 3)
    cx = (pts["neck"][0] + pts["hip"][0]) / 2
    cy = (pts["neck"][1] + pts["hip"][1]) / 2
    core = hsv(hue + 0.02, 0.6, 0.35 + 0.65 * glow)
    pg.draw.circle(surf, core, (int(cx), int(cy)), int(SCALE * (0.12 + 0.07 * glow)))

    # antenna + head
    pg.draw.line(surf, dark, pts["head"], pts["antenna"], 4)
    pg.draw.circle(surf, hsv(hue + 0.5, 0.8, 0.5 + 0.5 * glow),
                   (int(pts["antenna"][0]), int(pts["antenna"][1])), 7)
    hx, hy = int(pts["head"][0]), int(pts["head"][1])
    hr = int(SCALE * 0.30)
    pg.draw.circle(surf, color, (hx, hy), hr)
    pg.draw.circle(surf, shade(color, 1.3), (hx, hy), hr, 3)
    visor = pg.Rect(0, 0, int(hr * 1.45), int(hr * 0.7))
    visor.center = (hx, hy)
    pg.draw.rect(surf, (12, 14, 24), visor, border_radius=8)

    # the face shows the mood
    ehue, esat = EYE_COLOR[mood]
    eye = hsv(ehue, esat, 0.6 + 0.4 * glow)
    off = int(hr * 0.36)
    for sgn in (-1, 1):
        ex = hx + sgn * off
        if mood == "happy":            # ^ ^
            r = pg.Rect(0, 0, int(hr * 0.46), int(hr * 0.46))
            r.center = (ex, hy + int(hr * 0.1))
            pg.draw.arc(surf, eye, r, 0.0, math.pi, 4)
        elif mood == "calm":           # peaceful closed eyes
            r = pg.Rect(0, 0, int(hr * 0.46), int(hr * 0.46))
            r.center = (ex, hy - int(hr * 0.05))
            pg.draw.arc(surf, eye, r, math.pi, 2 * math.pi, 4)
        else:
            rad = int(hr * (0.14 + 0.06 * glow)) if mood == "angry" else int(hr * 0.12)
            pg.draw.circle(surf, eye, (ex, hy + (int(hr * 0.06) if mood == "sad" else 0)), rad)
            top = visor.top
            outer, inner = ex + sgn * 9, ex - sgn * 9
            if mood == "angry":        # \ /  brows
                a, b = (outer, top - 6), (inner, top + 3)
            else:                      # sad: / \  brows
                a, b = (outer, top + 3), (inner, top - 6)
            pg.draw.line(surf, (20, 20, 32), a, b, 4)


def parse_args():
    ap = argparse.ArgumentParser(description="A robot that feels your music and dances to it.")
    ap.add_argument("song", nargs="?", help="audio file (mp3/wav/ogg/flac). Default: demo.wav")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="seconds to shift the dance (positive = dance later). Default 0")
    ap.add_argument("--seed", type=int, default=7, help="changes the choreography")
    ap.add_argument("--silent", action="store_true", help="no audio, wall-clock timing (debugging)")
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        import pygame as pg
    except ImportError:
        sys.exit("pygame is missing. Run:  pip install -r requirements.txt")
    try:
        from analysis import analyze
    except ImportError as e:
        sys.exit(f"Missing dependency: {e}. Run:  pip install -r requirements.txt")

    song = Path(args.song) if args.song else HERE / "demo.wav"
    if not song.exists():
        if args.song:
            sys.exit(f"Can't find {song}")
        import make_demo_song  # noqa: F401  (writes demo.wav next to this file)
    print(f"Listening to {song.name} ... (a few seconds)")
    an = analyze(str(song))
    ch = choreograph(an.beat_times, an.beat_energy, an.beat_brightness,
                     an.beat_onset, an.beat_valence, an.beat_arousal, seed=args.seed)
    seen = [m for i, m in enumerate(ch.moods) if i == 0 or m != ch.moods[i - 1]]
    print(f"Found {len(an.beat_times)} beats at ~{an.tempo:.0f} BPM. "
          f"Moods in this song: {' -> '.join(MOOD_STYLE[m]['label'] for m in seen)}. Showtime!")

    pg.init()
    if not args.silent:
        pg.mixer.init()
        pg.mixer.music.load(str(song))
    screen = pg.display.set_mode((W, H))
    pg.display.set_caption("Dance Robot")
    font = pg.font.SysFont("menlo,consolas,dejavusansmono,monospace", 17)
    big = pg.font.SysFont("menlo,consolas,dejavusansmono,monospace", 28, bold=True)
    clock = pg.time.Clock()
    rng = random.Random(3)

    def start():
        if args.silent:
            return time.perf_counter()
        pg.mixer.music.play()
        return 0.0

    wall0 = start()
    paused, ended, debug = False, False, False
    pause_t = 0.0
    last_t = 0.0
    last_beat = -1
    pulse = 0.0
    hue = MOOD_STYLE[ch.moods[1]]["hue"]
    particles = []   # [x, y, vx, vy, life, hue, gravity]
    rain = [[rng.uniform(0, W), rng.uniform(0, H), rng.uniform(380, 560)] for _ in range(70)]
    running = True

    while running:
        dt = clock.tick(60) / 1000.0
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                running = False
            elif ev.type == pg.KEYDOWN:
                if ev.key in (pg.K_ESCAPE, pg.K_q):
                    running = False
                elif ev.key == pg.K_d:
                    debug = not debug
                elif ev.key == pg.K_SPACE and not ended:
                    paused = not paused
                    if args.silent:
                        if paused:
                            pause_t = time.perf_counter() - wall0
                        else:
                            wall0 = time.perf_counter() - pause_t
                    else:
                        (pg.mixer.music.pause if paused else pg.mixer.music.unpause)()
                elif ev.key == pg.K_r:
                    if not args.silent:
                        pg.mixer.music.stop()
                    wall0 = start()
                    paused = ended = False
                    last_beat = -1
                    last_t = 0.0

        # ---- song clock -------------------------------------------------
        if args.silent:
            t = (pause_t if paused else time.perf_counter() - wall0)
        else:
            pos = pg.mixer.music.get_pos()
            t = pos / 1000.0 if pos >= 0 else last_t
            if not paused and not ended and not pg.mixer.music.get_busy() and last_t > 1.0:
                ended = True
        t = max(0.0, t + args.offset)
        if t >= an.duration + 0.5 and args.silent:
            ended = True
        last_t = t

        # ---- dance ------------------------------------------------------
        pose, sx, move_name, bi, phase = pose_at(t, ch)
        energy = float(ch.energy[bi])
        level = int(ch.levels[bi])
        mood = ch.moods[bi]
        style = MOOD_STYLE[mood]

        if bi != last_beat and not paused and not ended:
            last_beat = bi
            pulse = 1.0
            spawn = {"happy": energy > 0.3, "angry": energy > 0.3,
                     "calm": energy > 0.7, "sad": False}[mood]
            if spawn:
                pts_now = skeleton_points(pose, (W / 2, FLOOR_Y), SCALE, sx)
                for _ in range(int(6 + 14 * energy)):
                    src = pts_now[rng.choice(["l_hand", "r_hand", "head"])]
                    ang = rng.uniform(0, math.tau)
                    sp = rng.uniform(60, 240)
                    if mood == "happy":      # confetti
                        ph_, grav = rng.random(), 380
                    elif mood == "angry":    # rising embers
                        ph_, grav = rng.uniform(0.0, 0.1), -160
                    else:                    # calm: slow floating lights
                        ph_, grav = 0.46 + rng.uniform(-0.05, 0.1), -50
                        sp *= 0.4
                    particles.append([src[0], src[1], math.cos(ang) * sp,
                                      math.sin(ang) * sp - 80, 1.0, ph_, grav])

        pulse = max(0.0, pulse - dt * 3.0)
        diff = ((style["hue"] + 0.04 * (float(ch.brightness[bi]) - 0.5) - hue + 0.5) % 1.0) - 0.5
        hue = (hue + diff * min(1.0, 2.5 * dt)) % 1.0

        # ---- draw -------------------------------------------------------
        screen.fill(hsv(hue, 0.55, style["bg"] + 0.06 * pulse))
        for r in range(4):                                       # beat rings
            rad = int(120 + r * 110 + (1 - pulse) * 70 + level * 20)
            col = hsv(hue, 0.6, 0.20 + 0.25 * pulse * (1 - r / 4))
            pg.draw.circle(screen, col, (W // 2, FLOOR_Y - 150), rad, 3)

        if mood == "sad":                                        # rain
            for d in rain:
                d[1] += d[2] * dt
                if d[1] > FLOOR_Y:
                    d[0], d[1] = rng.uniform(0, W), rng.uniform(-60, 0)
                pg.draw.line(screen, hsv(hue, 0.35, 0.55), (d[0], d[1]), (d[0] - 3, d[1] + 14), 2)

        pg.draw.rect(screen, hsv(hue, 0.5, 0.22), (0, FLOOR_Y, W, H - FLOOR_Y))
        pg.draw.line(screen, hsv(hue, 0.4, 0.8), (0, FLOOR_Y), (W, FLOOR_Y), 3)

        frame = min(len(an.mel) - 1, int(t * an.sr / an.hop))     # equalizer
        bands = an.mel[frame]
        bw = W / len(bands)
        for k, v in enumerate(bands):
            h = int(8 + 95 * v * v)
            pg.draw.rect(screen, hsv(hue + k / len(bands) * 0.2, 0.7, 0.9),
                         (int(k * bw) + 3, H - 14 - h, int(bw) - 6, h), border_radius=4)

        color = hsv(hue + 0.04, 0.55, 0.95)
        pts = skeleton_points(pose, (W / 2, FLOOR_Y), SCALE, sx)
        shadow_w = int(150 - 40 * abs(min(0.0, pose["dy"])))
        pg.draw.ellipse(screen, shade(hsv(hue, 0.5, 0.22), 0.5),
                        (W // 2 - shadow_w // 2 + int(pose["dx"] * SCALE), FLOOR_Y - 8, shadow_w, 18))
        draw_robot(pg, screen, pts, color, max(pulse, 0.25 * energy), mood, hue)

        alive = []
        for p in particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += p[6] * dt
            p[4] -= dt * 1.4
            if p[4] > 0:
                pg.draw.circle(screen, hsv(p[5], 0.55, 1.0), (int(p[0]), int(p[1])),
                               max(1, int(5 * p[4])))
                alive.append(p)
        particles[:] = alive

        # ---- HUD --------------------------------------------------------
        screen.blit(big.render(style["label"], True, hsv(hue, 0.35, 1.0)), (20, 12))
        screen.blit(font.render(f"{an.tempo:.0f} BPM   move: {move_name}",
                                True, (200, 210, 235)), (20, 48))
        for n, (name, val) in enumerate((("happiness", float(ch.valence[bi])),
                                         ("energy", float(ch.arousal[bi])))):
            y = 76 + n * 20
            screen.blit(font.render(name, True, (150, 160, 190)), (20, y - 4))
            pg.draw.rect(screen, (60, 66, 90), (130, y, 130, 8), border_radius=4)
            pg.draw.rect(screen, hsv(hue, 0.6, 1.0), (130, y, int(130 * val), 8), border_radius=4)
        hint = "ended - press R to replay" if ended else "SPACE pause | R restart | D debug | ESC quit"
        screen.blit(font.render(hint, True, (150, 160, 190)), (20, 120))
        if debug:
            lines = [f"t={t:6.2f}s  beat={bi}  phase={phase:.2f}",
                     f"valence={float(ch.valence[bi]):.2f} arousal={float(ch.arousal[bi]):.2f} "
                     f"offset={args.offset:+.2f}s"]
            for n, s in enumerate(lines):
                screen.blit(font.render(s, True, (255, 220, 120)), (W - 520, 14 + n * 22))

        pg.display.flip()

    pg.quit()


if __name__ == "__main__":
    main()
