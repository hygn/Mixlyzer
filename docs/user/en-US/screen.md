# The Screen

![Main screen](../images/en-US/screen_main.png)

| No. | Name | What it does |
|---|---|---|
| 1 | Menu bar | Settings, Tie-up Works, Workers, Open Source, Diagnostics, About |
| 2 | Toolbar | Controller, mixer, effects, key shift, master level, Deck Monitor |
| 3 | Main view | The waveform and analysis around the playhead |
| 4 | Track info | The loaded track's title, BPM, key and time |
| 5 | Editor | Editing the beatgrid, key, phrases and CUEs |
| 6 | Deck controls | Play, CUE, Tempo, Volume, channel knobs |
| 7 | Overview | The waveform and analysis of the whole track |
| 8 | Sources panel | Library, Mix Candidates, Related Tracks, Tracks with Variants, playlists, local folders |
| 9 | Search field | Text search and filters, Search by Music |
| 10 | Track list | The tracks of the chosen source |
| 11 | Track panel | Edit, Index, Tie-ups, Export and Sync for the selected track. With several tracks selected, Export and Sync work on all of them |
| 12 | Status bar | The result of what you just did, and on the right the progress of the analyses |

## Menu bar

| Menu | What it does |
|---|---|
| Settings | All settings. See [Settings](settings.md) |
| Tie-up Works | The tie-up works in your library. Edit a work's category, start date and names, merge works, delete them |
| Workers | The queue and progress of analyses and tie-up lookups |
| Open Source | The open source projects Mixlyzer is built on, and how to support them |
| Diagnostics | Information to attach when you report a problem (version, audio device, recent log). Copy it or save it to a file |
| About | Version, licenses and open source notices |

## Toolbar

![Toolbar](../images/en-US/toolbar.png)

| Block | What it does |
|---|---|
| CONTROLLER | **MIDI**: turns DJ controller input on and off |
| JOG MODE | **VINYL**: touching the top of the jog wheel holds the record (scratch). **CDJ**: the jog wheel only bends the tempo |
| EQ CURVE | **ISO**: isolator (each band from fully off to +6 dB). **EQ**: equalizer (-26 dB to +6 dB) |
| CH FADER | The volume fader's curve: the app's own / steep / slow |
| COLOR FX | The effect the COLOR knob applies. The knob is off in the middle, with a different effect to the left and to the right. PARAMETER sets the amount |
| KEY | Key shift (±6 semitones, tempo unchanged). The knob moves smoothly; the **−** / **+** buttons move by a semitone. Click the value in the middle to go back to the original key |
| MASTER LEVEL | The master output level. Double-click for 0 dB |
| DECKS MONITOR | Opens the Deck Monitor window. See [Playback and Controllers](playback.md#deck-monitor) |

The toolbar's controls, except DECKS MONITOR, work only with the native audio engine.

## Main view

Shows a close-up of the area around the playhead (the vertical line in the middle).

- The beatgrid (beat and bar lines) is drawn over the waveform, with the phrase strip and key strip below it.
- JumpCUEs and CUE points are shown at the top. The current bar.beat is shown left of the playhead, and the current tempo to its right.
- The cue point set with the CUE button is an orange triangle on top of the phrase strip.
- **Drag**: grab and move it like a record (scratch).
- **Mouse wheel**: zoom in / out. The `=` / `-` keys do the same.

## Track info

![Track info](../images/en-US/track_info.png)

| Row | What it shows |
|---|---|
| BPM | The current BPM, the track's original BPM, the tempo change and the time signature |
| KEY | The key you hear now, the track's original key and the key shift (in semitones) |
| Time | Click to switch between elapsed / total, −remaining / total and elapsed / −remaining. The current phrase is shown on the right |

Drag the album art or the title onto rekordbox, a folder or a playlist to hand over the track's file as it is. Keys are shown in both Alphanumeric and standard notation (for example, `8B / C`).

## Deck controls

| Control | What it does |
|---|---|
| ■ | Stops and goes back to the start of the track |
| CUE | When stopped, sets the cue point here. Held on the cue point, plays until you let go. While playing, goes back to the cue point and stops |
| ▶ | Play / pause |
| MT | Master tempo. Keeps the key when you change the tempo |
| RST | Resets the tempo to 100% |
| TRIM / HI / MID / LOW | Channel gain (-24 to +9 dB) and 3-band EQ. Double-click for 0 dB |
| Peak meter | The channel level before the fader (-30 to +12 dB) |
| Volume | The channel volume fader |
| Tempo range button | The tempo fader's range. Each click switches between ±6% / ±10% / ±16% / WIDE |
| Tempo fader | The tempo. In WIDE it goes from 0 to 200% (0 stops playback) |

## Overview

Shows the whole track in one strip. Phrases and key are below the waveform and the BPM is at the bottom left. JumpCUEs (letters) and CUE points (triangles) are shown at the top. Click or drag to move to that position.

## Library area

Parts 8 to 11 are explained in [Library](library.md).
