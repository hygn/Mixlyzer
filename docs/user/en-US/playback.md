# Playback and Controllers

## Playback

| Action | Key | On screen |
|---|---|---|
| Play / pause | `Z`, `Space` | ▶ |
| CUE | `A` | CUE |
| Stop and go back to the start | `Shift+A` | ■ |
| One beat back / forward | `←` / `→` | |
| One bar back / forward | `Alt+←` / `Alt+→` | |
| Jump to JumpCUE A–H | `1`–`8` | JUMP on the CUE page |
| Move to the previous / next CUE point | `R` / `T` | CALL on the CUE page |
| Zoom in / out | `=` / `-` | Mouse wheel in the main view |
| Unload the track | `Shift+U` | The eject button that appears when you hover over the middle of the album art |

Grab the main view with the mouse and drag it to move it like a record (scratch). Click or drag the overview to move to that position.

## Tempo and key

| Action | Key | On screen |
|---|---|---|
| Tempo down / up | `Shift+W` / `Shift+E` | Tempo fader |
| Tempo to 100% | `Shift+R` | RST |
| Change the tempo range | `Shift+Q` | Tempo range button (±6% / ±10% / ±16% / WIDE) |
| Master tempo | `Shift+5` | MT |
| Key a semitone down / up | `Shift+-` / `Shift+=` | − / + of KEY in the toolbar |
| Key 5 cents down / up | `Alt+-` / `Alt+=` | KEY knob in the toolbar |
| Back to the original key | `Shift+0` | The value in the middle of KEY in the toolbar |
| Key shift straight to +1 – +6 / −1 – −6 semitones | `Alt+Shift+1`–`6` / `Alt+Shift+A`, `S`, `D`, `F`, `G`, `H` | |

- With **MT** (master tempo) on, the key stays the same when you change the tempo.
- **KEY** in the toolbar changes only the key, within ±6 semitones, and leaves the tempo as it is. The knob moves smoothly and − / + move by a semitone. Click the value in the middle to go back to the original key.
- How soon you hear a tempo or key change is set with **Time stretch profile** in **Settings > Audio > Engine**: toward xLL it is heard sooner, and drums may sound worse.
- The BPM and KEY rows of the track info show the current and original values together. To have the main view and the overview show the tempo and key you hear as well, turn on **Show the tempo and key as played** in **Settings > View > Display**.

## Mixer and effects

Use the knobs right of the deck controls and the toolbar.

| Control | What it does |
|---|---|
| TRIM | Channel gain, -24 to +9 dB |
| HI / MID / LOW | 3-band EQ. Choose ISO (each band can be cut completely) or EQ (down to -26 dB) with **EQ CURVE** in the toolbar |
| Volume | Channel volume. Choose its curve with **CH FADER** in the toolbar |
| COLOR FX | Applies one of SPACE, DUB ECHO, SWEEP, NOISE, CRUSH or FILTER with the COLOR knob (`;` / `'` change the effect). The knob is off in the middle, with a different effect to the left and to the right. PARAMETER sets the amount |
| MASTER LEVEL | The master output level |

Double-click a knob to return it to the middle (0 dB, off). TRIM and Volume work with either audio engine; the EQ, effects, master level and key shift work only with the native audio engine.

## Metronome

Turn it on and off with the metronome button on the editor's BEATGRID page, or with `M`. It clicks along with the beatgrid, so you can check by ear that the grid is right. Set its sound, volume, pitch and timing in **Settings > Audio > Metronome**.

## DJ controllers

You can control deck 1 and mixer channel 1 with a USB MIDI DJ controller, and browse and load tracks in the library. The native audio engine reads the controller directly, so it responds right away even while the app is analyzing.

1. Connect the controller and choose it under **MIDI input** in **Settings > MIDI**.
2. Set up the controls. There are two ways:
   - **Import rekordbox CSV**: imports a MIDI mapping (CSV) exported from rekordbox as it is.
   - **Learn**: choose an action in the list, click **Learn**, then move or press a control on the controller.
3. If you use the jog wheel, set **Jog wheel: messages per turn** to match your controller (DDJ-400: 720).

Turn controller input on and off with **CONTROLLER > MIDI** in the toolbar (`Alt+Shift+M`). **JOG MODE** in the toolbar sets whether touching the top of the jog wheel scratches (VINYL) or only bends the tempo (CDJ).

## Deck Monitor

A window that shows decks 1–4 playing in other DJ software or on DJ hardware, together with Mixlyzer's analysis. Open it with **DECKS > MONITOR** in the toolbar (`Alt+Shift+Y`).

![Deck Monitor](../images/en-US/deck_monitor.png)

- Each deck shows the track info, the remaining time, the current phrase, the bars left until the next phrase, and the BPM and key.
- Tracks in your library are shown with Mixlyzer's analysis (beatgrid, phrases, key, CUEs).
- Deck Monitor only displays. It does not control Mixlyzer's deck or the other software.

At the top of the window, choose how to receive the deck information.

| Method | What it does |
|---|---|
| OSC Basic / Full | Receives from software that sends deck information as OSC messages. Set the address and port, then click **Listen** |
| Pro DJ Link | Experimental. Receives from CDJs / XDJs on the same network. Choose the network the devices are on under **Network**, then click **Listen** |

Next to them, **JumpCUE** and **CUE points** choose whose cues a track in your library shows when the sender's hot cues or memory cues differ from Mixlyzer's: **Mixlyzer** or **Sender**.

## Audio output

Settings such as the output device, buffer size and exclusive mode are in **Settings > Audio**. If the sound drops out, see buffer size and process priority in [Settings](settings.md#audio). If playback misbehaves, click **Restart Audio Engine** in **Settings > Audio > Engine** (`Alt+Shift+E`).
