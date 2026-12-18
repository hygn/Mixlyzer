# DJ Software and Export

| Destination | How | What goes in |
|---|---|---|
| rekordbox | Rekordbox XML | Beatgrid, key, CUE points (as memory cues), JumpCUEs (as hot cues), playlists |
| rekordbox | Sync tab > Phrases | Phrases |
| Serato DJ | Sync tab > File tags | Beatgrid, hot cues |
| Other DJ software | Sync tab > File tags | Title, artist, album, comment, BPM, key |
| DAW | Export tab > DAW tempo map | Tempo (including ramps), bars, key changes |
| Audio file | Export tab > Render audio | Audio with the tempo or key changed, audio that jumps at JumpCUEs |
| Music analysis tools | Export tab > JAMS | Beats, tempo, key, phrases, CUE points, JumpCUEs |

## rekordbox

### Rekordbox XML

Mixlyzer keeps writing your library to a Rekordbox XML file. Each time you analyze a track or save an edit, that track is updated automatically. By default the file is `rekordbox.xml` in the app folder.

To import into rekordbox:

1. In rekordbox, go to Preferences > [Advanced] > [Database] and set this XML as the Imported Library for [rekordbox xml].
2. Turn on [rekordbox xml] in Preferences > [View] > [Layout].
3. Import tracks or playlists into your collection from [rekordbox xml] in the tree view.

After you fix a track in Mixlyzer, import the same track again to update it in rekordbox.

rekordbox has no tempo ramps, so a section where the tempo changes gradually is written as many short sections of steady tempo. Set how finely it is divided with **Tempo ramp tolerance** in **Settings > Library > Rekordbox**.

### Phrases

The Rekordbox XML cannot hold phrases, so phrases are written directly into rekordbox's analysis file. Select several tracks to write them all at once.

1. First import the track into rekordbox with the XML. The phrases are placed on rekordbox's own beatgrid.
2. Close rekordbox.
3. In the track panel's **Sync** tab in Mixlyzer, check **Phrases** and click **Sync**.
4. In the preview window, compare rekordbox's current phrases with the ones to be written, choose a **Backup before writing**, then click **Write Phrases**.

With several tracks selected, the preview opens at once and lists them on the left, 100 to a page: click a track to see its change, and uncheck the ones you don't want to write. The tracks are read while the window is open, and **Write Phrases** can be clicked once all of them are read. Tracks that can't be written (not in rekordbox's collection, not analyzed by rekordbox) and tracks whose rekordbox phrases are already the same are greyed in the list: click one to see why. If rekordbox is running, a note above the list says so.

![Write Phrases with several tracks](../images/en-US/win_write_phrases_several.png)

The phrases are written with the window open, which shows the progress and then the result: the tracks that failed are greyed, and **Cancel** becomes **Close**. If you close the window while it writes, it stops after the tracks being written and a window shows the failures counted by reason (**Show Details** lists each track).

| Backup before writing | What it saves |
|---|---|
| None | No backup |
| The analysis file (.EXT) | The one file the phrases are written to |
| The track's analysis folder | All of the track's rekordbox analysis files |

To undo, close rekordbox and click **Restore from Backup** in the same tab.

rekordbox's phrase names depend on the mood (High / Mid / Low). Choose which mood to use, and which rekordbox name each Mixlyzer label is written as, under **Rekordbox phrases** in **Settings > Library > Rekordbox**.

## Serato DJ

Serato reads the beatgrid and hot cues from the file's tags.

1. In the track panel's **Sync** tab, check **Serato beatgrid and hot cues** under **File tags**.
2. Click **Write Tags**, check the contents in the confirmation window, then write.

Choose what fills the 8 hot cues (JumpCUEs, CUE points or both), whether to keep hot cues set in Serato, and whether to lock the beatgrid in **Settings > Library > Serato**. Serato has no memory cues, so CUE points become hot cues too.

## File tags

![Sync tab](../images/en-US/track_tab_sync.png)

Writes the library's values to the music file's tags. When DJ software reads the title, BPM or key from the file, it sees the values you fixed in Mixlyzer.

1. In the track panel's **Sync** tab, check the fields to write (Title, Artist, Album, Comment, BPM, Key).
2. Click **Write Tags**.
3. The confirmation window shows the file's current values next to the values to be written. Uncheck any field you don't want to write.
4. Choose a **Backup before writing**, then write.

| Backup before writing | What it saves |
|---|---|
| None | No backup |
| The tags only | Only the part that changes (a few KB). The file can be restored exactly as it was |
| The whole file | A copy of the whole file |

- Turn on **Tie-ups after the comment** (with Comment checked) to add the tie-ups after the comment in the form `[Work OP; Other Work ED]`. Their language and what is written of each tie-up are set in **Settings > Library > General**, the same as for the Rekordbox XML. The comment in the library does not change.
- Key is written in standard notation (Am, F#). MP4 / M4A files hold a whole-number BPM only.
- To undo, click **Restore from Backup** and choose a backup.
- Only the tags are written; the audio data is not touched.
- Select several tracks to write them all at once. The confirmation window opens at once and lists every file, 100 to a page, reading the files while it is open; **Write Tags** can be clicked once all of them are read. Files that can't be read and files that already hold the values are greyed in the list: click one to see why. The tags are written with the window open, which shows the progress and the result; if you close it while it writes, it stops after the files being written. With **Sync with Rekordbox XML** on, the XML is updated afterwards.

![Write Tags with several tracks](../images/en-US/win_write_tags_several.png)

To read a file's tags back into the library, right-click it in the track list and choose **Reload Tags**.

## Export

![Export tab](../images/en-US/track_tab_export.png)

Use the track panel's **Export** tab. The files are saved to the **Destination folder**.

### Tempo change, Key change

The tempo and key applied to audio rendering and the DAW tempo map.

- **Tempo**: change it by up to ±100% from the track's tempo, or set a **Target BPM**.
- **Key**: change it by up to ±6 semitones, or set a **Target key** (it moves to the nearest one in the same major / minor).

### Render audio

Writes the track to a WAV file. Changing the tempo or key requires the native audio engine.

- **Jump from** / **Jump to**: plays up to the Jump from JumpCUE, then continues from the Jump to JumpCUE. With **No jump**, the whole track is written.
- **At the changed tempo**, **At the changed key**: apply the tempo and key set above. You can turn on both.

The changed tempo and key are added to the file name (for example, `_150BPM_key+2`).

Render audio works on one track at a time: it is off while several tracks are selected.

### DAW tempo map

Writes the track's beatgrid to a MIDI file, with the tempo (including ramps), bars and key changes. In your DAW, place the audio at the very start of the project and import this MIDI file's tempo map at the same position. With **At the changed tempo** and **At the changed key** on, the tempo map matches the rendered audio.

### JAMS

Writes the beats, tempo, key, phrases, CUE points and JumpCUEs to a JAMS file for music analysis tools.

- **Include file path**: writes the audio file's path. When off, the file is identified by its audio data alone.
- **Include track UID**: writes the track's ID in this library.

### Several tracks at once

![Export tab with several tracks](../images/en-US/track_tab_export_several.png)

With several tracks selected, the Export tab shows how many, and **Export MIDI** and **Export JAMS** write one file per track.

- The tempo and key change by the % and semitones you set, from each track's own BPM and key. **Target BPM** and **Target key** are off.
- Each file is named as for one track (a tempo map with each track's own target BPM). A second track with the same name gets `_2`.
- If some of the files are already in the Destination folder, you are asked once: **Overwrite** overwrites them, **Skip Existing Files** skips them, **Cancel** writes nothing.
- When it is done, one window shows how many files were written and the failures counted by reason; **Show Details** lists each failed track.

## Import Analysis

Drag a JAMS file (`.jams`) or a tempo map exported from a DAW (`.mid`) onto an analyzed track's row to open a window comparing the file's contents with the current analysis. Check what to import (beatgrid, key, phrases, CUE points, JumpCUEs), and only those parts are replaced.

## Local Apps

Other programs on the same computer can ask Mixlyzer for an analysis and receive the results. This is off by default.

1. In **Settings > Library > Local Apps**, turn on **Let apps on this computer ask for analyses** and click **Apply**.
2. Click **Pair an App**, then within 2 minutes request pairing from the program you want to connect.
3. Enter the 4-digit code shown in the program into Mixlyzer.

To disconnect a paired app, click **Unpair** in the list on the same page. If you develop such a program, see the [local API documentation](https://github.com/hygn/Mixlyzer/blob/main/docs/local_api.md).
