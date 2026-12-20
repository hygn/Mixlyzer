# Quick Start

The steps you need the first time, from installing to taking your tracks to rekordbox.

## 1. Install

### Windows

1. Download the latest version's archive from [Releases](https://github.com/hygn/Mixlyzer/releases).
2. Extract it to a folder of your choice. Your library and settings are saved inside this folder, so put it somewhere you can write to (for example, under `Documents`).
3. Run `Mixlyzer.exe`.

> If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.
>
> Mixlyzer does not run as administrator. Run it as a regular user.

### macOS

Mixlyzer runs on macOS 15 or later.

1. From [Releases](https://github.com/hygn/Mixlyzer/releases), download `Mixlyzer-macOS-ARM64.tar.gz` for a Mac with Apple silicon (M1 or later), or `Mixlyzer-macOS-X64.tar.gz` for an Intel Mac.
2. Double-click the file to extract `Mixlyzer.app`, and move it to **Applications**.
3. Mixlyzer is not signed by Apple, so macOS blocks it the first time. Allow it once in one of these two ways.

   **Allow it in System Settings**

   1. Open Mixlyzer from **Applications**. When a window says "Mixlyzer" was not opened, click **Done**.
   2. Open **System Settings** → **Privacy & Security**, and scroll down to **Security**.
   3. Next to the message that "Mixlyzer" was blocked, click **Open Anyway**, and confirm with your password or Touch ID.
   4. In the window that appears again, click **Open Anyway**.

   **Allow it in Terminal**

   Open **Terminal** and run this once:

   ```
   xattr -dr com.apple.quarantine /Applications/Mixlyzer.app
   ```

4. From then on, open Mixlyzer from **Applications**.

> On macOS, your library and settings are saved in `~/Library/Application Support/Mixlyzer`. Where this guide says "the app folder", it means that folder.
>
> The first time you use **Search by Music**, macOS asks to allow the microphone. Click **Allow**.

## 2. Add tracks

Drag music files or folders onto the track list at the bottom of the window. Each file is analyzed and then added to the library.

- When you drop a folder, everything in its subfolders is added too.
- Supported formats: MP3, AAC, M4A, MP4, ALAC, FLAC, WAV, AIFF, OGG, Opus, WMA
- See the progress in the status bar at the bottom right of the window, and each track's under **Workers** in the menu bar.

![Track list](../images/en-US/library.png)

The analysis makes the following for each track.

| Item | What it is |
|---|---|
| Beatgrid | BPM, beats, downbeats and time signature. In a track whose tempo changes, also where it changes |
| Key | The track's key. If the key changes within the track, the new key too |
| Phrases | The track's sections and their labels, such as INTRO, VERSE and CHORUS |
| CUE points | The phrase starts and ends chosen in **Settings > Analysis > CUE** |
| JumpCUE | Two points in the track you can jump between (default: the first CHORUS and the last CHORUS). Turn it off with **Analyze JumpCUEs** in **Settings > Analysis > CUE** |
| Waveform | The waveforms of the main view and the overview |
| Search by Music index | The index used to find a track by humming or a recording |
| Variants | Other versions of the same song in your library |
| Tie-ups | The works the track is a theme song of, such as anime, looked up in the list that comes with the app without sending anything. See [Library](library.md) |

## 3. Load a track

Double-click a track in the track list (or select it and press `Shift+←`) to load it onto the deck. You can also drag a file onto the deck area at the top. A track that has not been analyzed yet plays right away, and the results appear on the screen when the analysis is done.

## 4. Play and check

| Action | Key |
|---|---|
| Play / pause | `Z` or `Space` |
| CUE | `A` |
| Move one beat / one bar | `←` `→` / `Alt+←` `Alt+→` |
| Jump to JumpCUE A–H | `1`–`8` |

In the main view (top) and the overview (middle), check that the beatgrid, phrases and key match the music. Click the overview to move to that position.

## 5. Fix and save

If something is wrong, fix it in the editor in the middle of the screen. The editor has four pages, **BEATGRID**, **KEY**, **PHRASE** and **CUE**, and its tools apply to the section where the playhead is.

- Undo / redo: `Ctrl+Z` / `Ctrl+Y`
- Save: `Ctrl+S`

If you have unsaved edits, Mixlyzer asks whether to save them when you load another track or close the app. For details, see [Editor](editor.md).

## 6. Take your tracks to rekordbox

1. From the start, Mixlyzer writes your library to `rekordbox.xml` in the app folder. Each time you analyze a track or save an edit, that track is updated automatically.
2. To write somewhere else, change the XML path in **Settings > Library > Rekordbox** and click **OK**. The whole library is written to the new file.
3. In rekordbox, go to Preferences > [Advanced] > [Database] and set this XML as the Imported Library for [rekordbox xml].
4. Turn on [rekordbox xml] in Preferences > [View] > [Layout] to show it in the tree view. Import tracks into your collection from there.

The beatgrid, key, CUE points (as memory cues) and JumpCUEs (as hot cues) all come along. To write phrases to rekordbox, or to use Serato, see [DJ Software and Export](sync-export.md).

## Next steps

- [The Screen](screen.md): what each part is called and what it does
- [Library](library.md): search, playlists, Mix Candidates, Search by Music
- [Settings](settings.md): every setting
