# 🤖 Dance Robot

**A robot that listens to any song, works out how it *feels* (happy, calm, sad or intense), and dances to it in time with the beat.**

Built in Python with `librosa` for music analysis and `pygame` for real-time animation. Runs entirely on a laptop, no robot hardware or GPU needed.

<!-- Add a screenshot or GIF of the running app here, then delete this line:
![Dance Robot demo](docs/demo.gif)
-->

## Features

- **Beat-synced dancing:** every move lands exactly on the beat, then the knees dip and spring back, harder when the music is louder.
- **Mood recognition:** detects major/minor key, energy and tempo to classify sections of a song as **happy, calm, sad or intense**.
- **Mood-specific choreography:** 26 hand-designed moves (52 with left/right mirroring) split across four moods, each with its own speed, colour palette, robot face and particle effects.
- **Song-aware structure:** songs are split into sections with k-means clustering; repeating sections repeat (and mirror) their dance phrase, like real choreography.
- **Works with your own music:** mp3 / wav / ogg / flac, plus a built-in synthesized demo track.
- **Live visuals:** beat rings, spectrum equalizer, rain for sad songs, confetti for happy ones.

| Mood | Music sounds like | Dance style | Look |
|---|---|---|---|
| **Happy** | major key, energetic | jumps, spins, cheering, waves | yellow, `^ ^` eyes, confetti |
| **Calm** | major key, relaxed | slow sways, floating arms, tai-chi | teal, closed eyes, floating lights |
| **Sad** | minor key, relaxed | slumped, hugging itself, longing reach | blue, drooping brows, rain |
| **Intense** | minor key, energetic | headbanging, stomping, punching | red, angry brows, rising embers |

## Quick start

Requires **Python 3.10 or newer**.

```bash
git clone https://github.com/<your-username>/dance-robot.git
cd dance-robot

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python dance_robot.py                  # built-in demo track
python dance_robot.py path/to/song.mp3 # your own music
```

**Controls:** `SPACE` pause · `R` restart · `D` debug overlay · `ESC` quit

**Options**

| Flag | What it does |
|---|---|
| `--offset 0.1` | Shift the dance later (use a negative value for earlier). Helpful with Bluetooth audio lag. |
| `--seed 3` | Generate a different choreography for the same song. |
| `--silent` | No audio, wall-clock timing (for debugging). |

## How it works

```
 song ──► librosa ──► beats, energy, punchiness, spectrum, major/minor key
                              │
                              ▼
              per-beat valence (happiness) & arousal (energy)
                              │
                              ▼
        group beats into bars ──► k-means into song sections
                              │
                              ▼
        section → mood (valence × arousal) + intensity
                              │
                              ▼
       mood's move pool ──► 4-beat dance phrases per bar
                              │
                              ▼
     forward-kinematics skeleton + beat-locked easing ──► pygame
```

1. **Analysis (`analysis.py`)** – tracks beats, measures loudness, punchiness and spectrum, and detects major vs minor key by correlating the song's note content (chroma of the harmonic component) with the Krumhansl-Kessler key profiles. Key and tempo give **valence**; loudness, punchiness and tempo give **arousal**.
2. **Choreography (`moves.py`)** – bars are clustered with a small NumPy k-means. Each cluster's average valence/arousal picks one of four moods and a move size (small, medium, big). Sad and calm moods use one move per 2 beats with a gentle sway; happy and intense moods change every beat.
3. **Animation (`moves.py`)** – a 2D skeleton with forward kinematics. Poses interpolate with easing so each one is reached on the beat, feet stay planted automatically, and a fake-3D squeeze produces spins.
4. **Rendering (`dance_robot.py`)** – pygame draws the robot, face, effects and HUD, using the audio clock for sync.

## Project structure

```
dance-robot/
├── dance_robot.py        # pygame app: playback, rendering, controls
├── analysis.py           # librosa feature extraction + mood scoring
├── moves.py              # skeleton, moves, moods, choreographer
├── make_demo_song.py     # synthesizes demo.wav (A minor -> C major)
├── tests/                # unit tests for the pure-math parts
├── requirements.txt
└── README.md
```

## Customize

- **Add a move:** one line in `moves.py`, for example
  `_both("my-move", "happy", 1, l_arm=-120, r_arm=60, torso=8)`
  (name, mood, size 0-2, joint angles in degrees). The mirrored version is added automatically.
- **Tune the moods:** edit `mood_of()`, `intensity_of()` and `MOOD_STYLE` in `moves.py`.
- **Change the look:** edit `draw_robot()` in `dance_robot.py`.

## Tests

```bash
python tests/test_choreography.py     # no extra packages needed
# or:  pip install pytest && python -m pytest
```

The tests cover key detection, skeleton geometry, mirroring, mood classification and animation smoothness. They don't need pygame or librosa.

## Limitations

- Mood detection is a **heuristic estimate**, not ground truth. It works best on songs with a clear beat and key; ambiguous music (jazz, dense layered tracks, key changes) can land between moods.
- Beat tracking is automatic, so tempo can be slightly off on some songs (use `--offset` or try a different song).
- The robot is 2D, with a cheap squeeze effect to suggest spinning.

## Roadmap

- [ ] Live microphone mode with online beat tracking
- [ ] Learn real dance moves from webcam pose capture (MediaPipe) and generate choreography with a sequence model
- [ ] 3D humanoid in PyBullet / MuJoCo trained with reinforcement learning
- [ ] Export the performance to video

## Tech stack

Python · librosa · NumPy · pygame-ce

## License

MIT, see [LICENSE](LICENSE).
