# Settings

Open it from **Settings** in the menu bar. **OK** saves and closes, **Apply** saves and keeps the window open, and **Cancel** discards changes you haven't applied and closes.

- [View](#view)
- [Audio](#audio)
- [Search](#search)
- [Library](#library)
- [Analysis](#analysis)
- [Shortcuts](#shortcuts)
- [MIDI](#midi)

## View

### General

![View > General](../images/en-US/settings_view_general.png)

| Item | Description |
|---|---|
| Language | The app's language. **System** follows the operating system's language (shown in brackets). Takes effect the next time you start the app |
| Reduce FPS when occluded | Redraws less often while the window is covered by another window or minimized, to save CPU |
| FPS | The target rate for redrawing the screen |
| Actual FPS | How often the main view was actually redrawn. It reads low while nothing on screen moves |
| Record image path | The image drawn on the record in the deck controls when a track has no album art |

### Display

| Item | Description |
|---|---|
| Display waveform | The waveform in the main view |
| Display beatgrid | Beat and bar lines |
| Display keystrip | The strip showing the key over time |
| Display JumpCUE | JumpCUE marks |
| Display phrase overlay | The phrase strip |
| Show the tempo and key as played | Shows the BPM and key in the main view and the overview with the tempo fader and key shift applied. When off, they are the track's original values |
| Highlight changed parts | What an edit, undo or reanalysis changed flashes once |
| Use output volume as peak meter input | When on, the peak meter shows the level after the volume fader (what you hear). When off, it shows the level after the trim only |

### Waveform

![View > Waveform](../images/en-US/settings_view_waveform.png)

| Item | Description |
|---|---|
| Waveform style | **RGB**: colors by the balance of low / mid / high. **RGB Phrase**: draws the same balance in shades of the phrase color. **3Band**: draws the low (blue), mid (amber) and high (white) bands on top of each other |
| Lower waveform for quieter tracks | Draws the main view's waveform lower for a quieter track. RGB and RGB Phrase only. When off, every track is drawn at the same height. On by default |
| Spectrum | The ranges of the three bands are shown over the spectrum of what is playing now. Drag a range to change the band |
| Frame, close / short / long view | The time of one waveform bar for each main view width (3 seconds or less, 9 seconds or less, wider). Smaller is more detailed |
| Filter order | How sharply the bands are split. Higher splits the bands more cleanly |
| Low / Mid / High | The frequency range of each band (Hz) |

The preview below shows your changes right away. They apply to every track without analyzing again.

### Phrase labels

Set the name shown on screen (**Alias**) and the abbreviation used in the overview for each label. Leave them empty to use the defaults.

### Library

The columns shown in the track list and their order. Checked columns are shown. Drag them, or use **Up** / **Down**, to change the order.

## Audio

### Overview

Shows the path the sound takes (deck, time stretch, channel, master, output device) as a diagram. A block with a problem turns yellow (woke up late) or red (dropouts, or the device could not be opened).

![Audio > Overview](../images/en-US/settings_audio_overview.png)

### Engine

| Item | Description |
|---|---|
| Audio engine | **Native first**: an engine that runs in its own process. It rarely drops out even when the computer is busy, and it lets you use the mixer, effects and key shift. If it cannot start, the Python engine is used. **Python**: uses the Python engine only. Takes effect the next time you start the app |
| Process priority | Set to **High** so the sound rarely drops out, even during analysis. Takes effect right away. On Linux and macOS it is **Thread priority** |
| Power throttling | **Off**: always runs the engine at full speed. **The system's choice**: Windows may slow the engine down to save power |
| Time stretch profile | How soon a tempo or key change is heard. Toward **xLL** it is heard sooner, but drums may sound worse. The delay: **HQ** 100 ms, **LL** 74 ms, **xLL** 24 ms. **HQ** by default |
| Restart Audio Engine | Stops the engine and starts it again on the same output. Use it when playback has a problem |
| Advanced | Shows the buffer size of the engine that is not playing |

### Main output

![Audio > Main output](../images/en-US/settings_audio_output.png)

| Item | Description |
|---|---|
| Output device | The device that plays the sound |
| Audio API | **WASAPI**: low latency. Use this normally. **WASAPI (cpal)**: for devices that don't open with WASAPI. On Linux you can also choose JACK |
| Output mode | **Shared**: plays alongside other apps. **Exclusive**: only Mixlyzer uses the device, for the lowest latency. Meanwhile, other apps cannot play sound on that device |
| Sample rate (exclusive) | The device's sample rate in exclusive mode. Takes effect from the next track you load |
| Channels | The device channels the master is sent to |
| Buffer size | How much sound is queued ahead of the output device. Smaller responds faster; larger drops out less |
| Output buffer, 1% low, Histogram | How much was in the buffer during playback. If the histogram reaches its left edge, the sound dropped out |
| Output limiting | Keeps the output from going over 0 dBFS. **Hard clip**: cuts off what goes over (sounds like distortion). **Soft clip (tanh)**: rounds off the very top. **Limiter**: lowers the level smoothly just before it goes over. Delays the output by 1 ms |

If the sound drops out, increase the buffer size or set the process priority to **High**.

### Metronome

Turn the metronome on and off with the metronome button on the editor's BEATGRID page (`M`).

| Item | Description |
|---|---|
| WAV path | The WAV file used as the click sound |
| Offset (ms) | Moves the click relative to the beat. A positive value sounds earlier |
| Downbeat volume / pitch | The volume (%) and pitch (semitones) of the click on the first beat of the bar |
| Beat volume / pitch | The volume and pitch of the click on the other beats |
| Duck music under metronome clicks | Lowers the music by up to 6 dB at each click so the click is easy to hear |

## Search

![Search](../images/en-US/settings_search.png)

### Library Readings

How the titles, artists and albums of your tracks are read. If you change it, the library is read again when you save.

| Item | Description |
|---|---|
| Han Characters | The language names written in kanji without kana are read in: Japanese, Mandarin, Cantonese, Korean Hanja, Sino-Vietnamese, Taiwan Mandarin |
| Mixed Text | Lets you find kanji mixed with other scripts by their Korean Hanja reading too. Next to kana, only runs of kanji of at least the set length are read as Korean Hanja |
| Sort Names | How the Title, Artist, Album and Tie-up columns sort: **As written**, or by reading in one order regardless of script, **By reading: ABC**, **By reading: 가나다** or **By reading: 五十音** |
| Re-read Library | Reads every track's readings again. Readings you edited in the Index tab are kept |
| Rebuild Sort Index | Rebuilds the index used for sorting and 초성 (initial consonant) search |

### Search Query

How the text you type in the search field is read.

| Item | Description |
|---|---|
| Han Characters | The language kanji in a query are read in |
| Hangul: As Korean | Reads Hangul as Korean. `사랑하는 소행성` finds a tie-up work by its Korean title |
| Hangul: As a foreign word | Reads Hangul the way Korean spells foreign words. `유메지` finds 夢路 |
| Hangul: Typed without 한/영 | Also finds a query typed with the keyboard in the wrong input mode. `tkfkdgksms` finds `사랑하는` |
| 초성 search | Type consonants only to search by initial consonants. `ㅇㅇㅋㄱ` finds 宵加減テトラゴン (요이카겐) |
| 초성 search typed without 한/영 | Typing three or more consonant keys with the keyboard in English mode is also an initial consonant search. `ddzr` is `ㅇㅇㅋㄱ` |

### Search by Music

| Item | Description |
|---|---|
| Index tracks when analyzing | Also makes the Search by Music index during analysis. Adds about 6 seconds per track |
| Listen to the last | How much of the most recent microphone sound is searched. Melodies are found best at 8–15 seconds |
| Search every | How often it searches while listening |
| Index Now | Indexes the tracks that have no index |

## Library

### General

| Item | Description |
|---|---|
| Library Path | The folder where the library is saved |
| Local Music Folders | The folders shown under **Local Folders** in the Sources panel. Leave it empty to use the operating system's default music folder |
| Add a tie-up to the track's versions too | A tie-up added in the Tie-ups tab is also added to the other versions of the same song |
| Look up a new track's tie-ups | After a new track is analyzed, looks up its tie-up in the theme song list made from the Japanese Wikipedia that comes with the app, and adds only a certain one. Nothing is sent. On by default |
| Also look it up on Wikipedia | Looks up a track the list has no tie-up for on the Japanese Wikipedia and Wikidata. The track's title and artist are sent. Off by default |
| Also look up the work's titles in other languages | The list has only the work's Japanese title, so its titles in other languages are looked up on Wikidata. The work's Wikipedia page title is sent. Off by default |
| Clear Web Lookup Cache | Deletes the lookup results kept for 30 days. Tie-ups already added stay |
| Tie-up Titles | The language tie-up works are shown in. **The interface's language** by default. If there is no title in that language, another title is shown |
| Exported Tie-ups | The language of the tie-ups written after the comment, in the file tags and the Rekordbox XML alike. **As the tie-up titles** by default |
| Start Date / Role / Category / Detail | What is written with each tie-up after the work's title, in the file tags and the Rekordbox XML alike: the year the work began, its role (OP, ED and so on), its category and its detail, like `[Title (Anime, 2022) OP2, TV size]`. Only **Role** by default |

### Database

| Item | Description |
|---|---|
| Update the library database when the editor saves | When you save an edit, the BPM, key and search data in the track list change too |
| Sync Now | Rebuilds every track's BPM, key and search data from the stored analysis. BPM and key typed in the Edit tab change too. Title, artist, rating and comment stay as they are |
| Back Up Library / Restore Library | See [Backup and Restore](backup.md) |

### Backups

The list of backups the Sync tab made before writing file tags or rekordbox analysis. Delete them with **Delete Selected**, and open the backup folder with **Open Folder**.

### Rekordbox

| Item | Description |
|---|---|
| Sync with Rekordbox XML | Keeps writing the library to a Rekordbox XML file. On by default |
| XML Path | The XML file to write |
| Tempo ramp tolerance | rekordbox has no tempo ramps, so a ramp is divided into short sections of steady tempo. Smaller divides it more finely |
| Tie-ups after the comment | Adds the tie-ups after the comment in the XML in the form `[Work OP; Other Work ED]`. Their language and what is written of each are set on the General page. The comment in the library stays as it is |
| Sync Now | Saves the settings and rebuilds the whole XML |
| Mood | The mood used when writing phrases to rekordbox. High, Mid and Low each allow different phrase names. **Mid** by default |
| Phrase per label | Which rekordbox phrase each Mixlyzer label is written as. With **Go on with the phrase before**, that section does not become a separate phrase in rekordbox; the phrase right before it continues to the end of that section. By default, only SILENCE goes on with the phrase before |

### Serato

| Item | Description |
|---|---|
| Hot Cues | What fills Serato's 8 hot cues: **JumpCUEs (A-H in their slots)**, **CUE points (in time order)**, or **JumpCUEs, then CUE points in the slots left** |
| Keep the file's Serato hot cues in the slots left | Keeps hot cues set in Serato in the empty slots. When off, all hot cues are replaced |
| Lock the beatgrid | Keeps the written beatgrid even if Serato analyzes the track again |

### Local Apps

Lets other programs on the same computer ask for analyses. See [DJ Software and Export](sync-export.md#local-apps).

| Item | Description |
|---|---|
| Let apps on this computer ask for analyses | Turn it on and apply to pair apps. Off by default |
| Port | The port apps connect to |
| Pair an App | Accepts pairing requests for 2 minutes. Enter the 4-digit code shown in the app |
| Unpair | Disconnects the selected app right away |

### Advanced

| Item | Description |
|---|---|
| Write log to file | Keeps the app's log in a file. Takes effect the next time you start the app |
| Log Path | Where the log file is |

## Analysis

Changes here apply to the tracks you analyze next. To apply them to tracks already analyzed, right-click them in the track list and choose **Reanalyze Track**.

### Global

![Analysis > Global](../images/en-US/settings_analysis_global.png)

| Item | Description |
|---|---|
| Full analyses at once | How many tracks are analyzed at the same time. More is faster but keeps the computer busier |
| Analysis profile | **Full**: every analysis. **Balanced**: faster, and the results are almost always the same. **Fast**: the fastest, but phrases and JumpCUEs sometimes differ slightly |
| Analysis order and dependencies | The order the analyses run in and which results each one needs. Click a block to open its settings |

### Beat

| Item | Description |
|---|---|
| BPM min | Tempos are read from this value up to twice it (for example, 110 means 110–220 BPM). Tracks outside this range are read at half or double |
| Dynamic Analysis | When on, finds tempo changes within the track (segments, ramps). When off, the whole track has one BPM |
| Dynamic Downbeat | When on, finds odd bars and time signature changes within the track. When off, the whole track has one time signature |

### Key

| Item | Description |
|---|---|
| Dynamic Analysis | When on, finds key changes within the track. When off, the whole track has one key |

### CUE

![Analysis > CUE](../images/en-US/settings_analysis_cue.png)

| Item | Description |
|---|---|
| Automatic start | The mark placed at the start of the track (the end of the lead-in, the first downbeat or 0:00): **CUE point**, **JumpCUE** or **Off** |
| CUE points by phrase label | For each label, whether to put a CUE point **At start** and **At end** of its phrases. Where phrases of the label follow each other, **Between two of them**, **from the first** / **from the last**, set how many of the boundaries between them also get one, counted from the first phrase and from the last. By default, only at the start of INTERLUDE and OUTRO |
| CUE point limits | **Least gap (bars)**: no two CUE points closer than this. **Most CUE points**: at most this many (AutoCUE's counts, and is always kept). Both are off by default. **Priority**: the labels whose CUE points are kept first. **Dropped first**: of one priority, the later or the earlier ones |
| Analyze JumpCUEs | When off, JumpCUEs are not looked for, and the analysis is faster. A JumpCUE from Automatic start is kept |
| Earlier point / Later point | Where the two points of a JumpCUE can go. By default, the first CHORUS and the last CHORUS |
| Section margin (beats) | Points within this many beats before or after a section count as part of it |
| Minimum score | JumpCUEs less natural than this are not made (0–1) |
| Least gap (beats) | The minimum distance between the two points |
| Clear after the first singing (beats) | No point is placed within this many beats after the singing first starts |
| Move a JumpCUE off CUE points | If both points fall on CUE points, the JumpCUE is moved 8 beats earlier |

### Model files

Change the model file paths under **Advanced** on the Beat, Key and Phrase pages and **JumpCUE Advanced** on the CUE page only when you use a model you trained yourself. If left empty, or if the file is missing, the default model is used.

## Shortcuts

![Shortcuts](../images/en-US/settings_shortcuts.png)

You can change the shortcut of every action. Each action can have one main shortcut and one alternative.

1. Choose an action in the list. You can find it by action name or key with the box at the top.
2. Click the **Shortcut** or **Alternative** field below the list and press the new keys.
3. If another action uses that key, you are asked whether to reassign it.

**Revert** restores the selected action, and **Revert All** restores every action, to the default shortcuts. Keys already used by other programs, such as a graphics card overlay, are marked, and you are asked before they are assigned. The default shortcuts are listed in [Keyboard Shortcuts](shortcuts.md).

## MIDI

![MIDI](../images/en-US/settings_midi.png)

| Item | Description |
|---|---|
| MIDI input | The controller. The output of the same name lights the PLAY and CUE lamps. **Refresh** looks for connected devices again |
| Jog wheel: messages per turn | The number of messages per jog wheel turn (DDJ-400: 720) |
| Learn | Adds the next controller control you move to the action selected in the list |
| Clear | Clears the selected action's MIDI messages |
| Import rekordbox CSV | Replaces the current mapping with a MIDI mapping (CSV) exported from rekordbox |
| Revert / Revert All | Restores the selected action / every action to the default mapping |

MIDI works only with the native audio engine. It supports deck 1's controls and the faders and EQ of mixer channel 1.
