# Mixlyzer

Languages: [한국어](docs/README.ko.md) | [日本語](docs/README.ja.md)

## About

Mixlyzer is a track analysis and editing tool for DJs and producers.
It analyzes, stores and manages each song's beatgrid, keys, structure and jump points.
You can refine the results by hand and take them to rekordbox, Serato and other tools.

## Features

- **High-precision beatgrid analysis** - Accurately analyzes songs whose tempo, bar structure or time signature changes. ([Benchmark](Benchmark.md))
- **Key and modulation analysis** - Analyzes a song's key and follows its key changes when it modulates.
- **Song structure analysis** - Analyzes the structure of a song: intro, verse, chorus, bridge, outro and more.
- **JumpCUE analysis** - Finds points within a song that connect naturally and stores them as JumpCUEs.
- **Editing the analysis** - An editor in which the beatgrid, keys, structure, CUE points and JumpCUEs can be corrected on the spot.
- **CJK library search** - Full search support for Korean, Japanese and Chinese titles and artists. Find them as they are written, or by typing how they are read in Hangul, kana or Latin letters, or even by Korean initial consonants alone.
- **Related tracks** - Find other versions of a song (instrumental, TV size ...), tracks that mix well by BPM and key, and the anime or game a song comes from.
- **Search by Music** - Hum, sing or whistle a melody, or play a song from your phone, and Mixlyzer finds it in your library through the microphone.
- **DJ software sync** - Send the analysis to rekordbox and Serato, or write it into the files' tags.
- **Export** - Take the tempo map to your DAW as a MIDI file, and render the audio to WAV at another tempo or key, or with a JumpCUE's jump.
- **Playback** - Play tracks while changing their tempo and key, from keyboard shortcuts or a DJ controller.
- **Deck Monitor** - Shows what your DJ software is playing, with Mixlyzer's analysis beside it.
- **Languages** - Available in English, Korean and Japanese.

## Made For

- DJs who want to play tracks with shifting tempos or complex rhythms without drifting grids.
- DJs who make the most of anime, doujin, game music, Vocaloid, VTuber and other songs full of tempo and key changes.
- Producers and remixers who need reliable analysis data before rebuilding a track.

## Getting Started

### Option A: Using a released binary
1. Download the latest Mixlyzer build from the Releases page.
2. Extract it wherever you like.
3. Run the executable (`Mixlyzer.exe` on Windows).
4. Set your music library path on first launch, and start analyzing right away.

### Option B: From the source
1. [Install uv](https://github.com/astral-sh/uv).
2. Clone this repository and open the project folder.
3. Run `uv sync`, then launch Mixlyzer with `uv run python -m app.main`.
4. (Optional) Build the native audio engine (`uv run --group native python build/audio_engine.py`) and FFmpeg (`uv run python build/ffmpeg.py`). See [build/README.md](build/README.md) for the tools they need. Without them, Mixlyzer plays on its Python engine and uses the FFmpeg on your PATH.

To build the whole package yourself, see [build/README.md](build/README.md).

## Typical Workflow

1. **Load a track** - Drag a file in or pick one from the library.
2. **Automatic analysis** - The beatgrid, keys, structure and JumpCUEs are analyzed automatically.
3. **Refine** - Fix anything that needs it in the editor.
4. **Take it with you** - Sync to rekordbox or Serato and play.
