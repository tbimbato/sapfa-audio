# SAPFA: Spectral Audio Partials Frequency Annotator

SAPFA reads an audio file (WAV, FLAC, AIFF, MP3, M4A…), finds its partials and labels each one with its
frequency, the nearest note and the deviation in cents. It writes an annotated spectrogram (PNG)
and a table of the partials (CSV).

![Annotated spectrogram](example/example_high_crop.png)

## Installation

Tested only on macOS with Python 3.12; other Unix systems should work (on Linux, playback needs
PortAudio: `libportaudio2`). Windows is not supported.

**Double-click.** Install [uv](https://docs.astral.sh/uv/) once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

then double-click `sapfa.command`: it opens the interactive menu in a Terminal window. The first
run downloads Python and the libraries, which takes a couple of minutes. If the folder was
downloaded as a zip, macOS may refuse to open the file the first time: right-click it and choose
Open.

**Manual.**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

### CLI tool

```bash
.venv/bin/python sapfa.py input.wav   # or: uv run sapfa.py input.wav
.venv/bin/python sapfa.py input.wav -p mid -o out --dpi 300
```

| Option | Default | Description |
|---|---|---|
| `-p`, `--precision` | `high` | Analysis precision: `low`, `mid`, `high`, `extra` |
| `-o`, `--outdir` | folder of the input | Output folder |
| `--dpi` | `500` | Resolution of the PNG |

The results are saved as `<name>_<precision>.png` and `<name>_<precision>.csv`.

### Interactive mode and player

```bash
.venv/bin/python sapfa.py
```

Without arguments, a menu asks for the file and the options, runs the analysis and can open the
player: the annotated spectrogram in a window, with playback.

| Action | Control |
|---|---|
| Play / pause | space |
| Jump to a time | click |
| Pan / zoom | drag / mouse wheel |
| Listen to a frequency band only | shift+drag vertically; repeat for more bands |
| Reset bands | esc |

Outside the selected bands the sound is silenced: the filter is a spectral mask over the whole
file, with edges softened over 3 Hz.

### Precision

The precision level sets the length of the analysis window. A longer window separates partials
that lie closer together, at the cost of blurring onsets and offsets in time.

| Level | Window | Separates partials at least | Onset/offset blur up to |
|---|---|---|---|
| `low` | 0.17 s | ~16 Hz apart | ~0.09 s |
| `mid` | 0.34 s | ~8 Hz apart | ~0.17 s |
| `high` | 0.68 s | ~4 Hz apart | ~0.35 s |
| `extra` | 1.36 s | ~2 Hz apart | ~0.7 s |

`high` suits sustained sounds; `low` suits faster material. `extra` is intended for very stable
sounds: on acoustic instruments, the natural fluctuations of pitch can split a single partial
into several spurious ones.

## Output

**PNG.** A spectrogram on a logarithmic frequency axis from 15 Hz to 5 kHz. Each partial is
traced and labeled near its start, e.g. `440.0 Hz La4 +0c`. Partials shorter than 0.5 s appear
only in the CSV; a label that finds no free spot is dropped.

**CSV.** One row per partial:

| Column | Description |
|---|---|
| `track_id` | Partial index, ordered by start time |
| `t_start`, `t_end` | Start and end time (s) |
| `freq_hz` | Median frequency over the partial (Hz) |
| `amp_db` | Peak amplitude (dBFS; a full-scale sine reads 0 dB) |
| `note` | Nearest equal-tempered note, Italian names (Do, Re, Mi…), La4 = 440 Hz |
| `cents` | Deviation from that note, between -50 and +50 |

## Example: bumblebee buzz

SAPFA is built for musical sounds, but it works on any harmonic sound. Insect flight is one: the
wingbeat sets a fundamental and the wings add its harmonics. On an 8 s bumblebee excerpt
(`example/bumblebee.flac`, from [freesound.org #202993](https://freesound.org/people/sinewave1kHz/sounds/202993/),
CC0) at `low` precision, SAPFA reads the wingbeat at 157 Hz, with harmonics up to the 12th
(about 1.9 kHz). Note names and cents mean nothing here: read `freq_hz`.

![Bumblebee buzz](example/bumblebee_low_crop.png)

## How it works

```mermaid
flowchart LR
    wav["Audio<br/>mono mix"] --> spec["Spectrum<br/>STFT, Blackman-Harris"]
    spec --> peaks["Peaks<br/>15 dB above local noise<br/>parabolic interpolation"]
    peaks --> parts["Partials<br/>linked within 30 cents<br/>split at note changes"]
    parts --> labels["Labels<br/>Hz · note · cents"]
    labels --> out["PNG + CSV"]
    classDef step fill:#1b1b1b,stroke:#6b6b6b,color:#e6e6e6
    classDef io fill:#000000,stroke:#e6e6e6,color:#ffffff
    class spec,peaks,parts,labels step
    class wav,out io
    linkStyle default stroke:#8a8a8a
```

The constant-Q spectrogram is only the background of the PNG; all measurements come from the
Fourier analysis.

## Tests

```bash
.venv/bin/python test_sapfa.py
```

Sines at known frequencies are analyzed at 44.1 and 96 kHz on every precision level. The test
checks that each frequency is measured within 1 cent, that each note name is correct and that
start and end times fall within half a window.

## Limitations

- Partials closer than the resolution of the chosen precision merge into one.
- Onsets and offsets are blurred by up to half a window.
- Stereo files are mixed down to mono.

## Roadmap

- Polyphonic fundamental estimation (harmonic summation) and the ratio of each partial to its
  fundamental.
- A flag for partials shared by several fundamentals.
- Temperaments from Scala (`.scl`) files.

## License

MIT, example sounds included, except `example/bumblebee.flac` (CC0, by sinewave1kHz on
freesound.org). See [LICENSE](LICENSE).
