# Editor

This is where you fix the analysis. It sits in the middle of the screen, right of the track info.

![Editor](../images/en-US/editor_page_0.png)

## Basics

- Choose a page with **BEATGRID**, **KEY**, **PHRASE** and **CUE** at the top (`F1`–`F4`). In a wide window, two or four pages are shown side by side. Then the page you picked (`F1`–`F4`) or clicked last is the current page, marked in the selector: a shortcut that several pages have works on it.
- The tools apply to **the section where the playhead is**. Move to the place you want to fix, then click a tool.
- What changed flashes once in the main view and the overview (turn it off with **Highlight changed parts** in **Settings > View > Display**).
- The three buttons at the far right are undo (`Ctrl+Z`), redo (`Ctrl+Y`) and save (`Ctrl+S`). Nothing reaches the library until you save.
- Every tool has a shortcut. Hover over a button to see what it does and its shortcut.

The modifier key tells you what kind of shortcut it is. Keys without a modifier do not change data, `Ctrl` edits, and `Ctrl+Shift` deletes.

## Beatgrid

A track is divided into one or more **segments**. Each segment has a BPM (or a ramp from a start BPM to an end BPM), a time signature and downbeats. Segments split where the tempo or time signature changes. The bottom row of the page shows the current segment's number, the time elapsed in it and the time remaining.

![BEATGRID page](../images/en-US/editor_page_0.png)

**Edit scope**

| Button | What it does |
|---|---|
| ![](../images/en-US/ctl/editor0_001.png) | All: shifts and BPM x2 / x1/2 apply to every segment |
| ![](../images/en-US/ctl/editor0_002.png) | Current segment: shifts and BPM x2 / x1/2 apply to this segment only |

**Alignment**

| Button | What it does |
|---|---|
| ![](../images/en-US/ctl/editor0_003.png) ![](../images/en-US/ctl/editor0_008.png) | Half a beat earlier / later |
| ![](../images/en-US/ctl/editor0_004.png) ![](../images/en-US/ctl/editor0_007.png) | 10 ms earlier / later |
| ![](../images/en-US/ctl/editor0_005.png) ![](../images/en-US/ctl/editor0_006.png) | 1 ms earlier / later |
| ![](../images/en-US/ctl/editor0_019.png) | Makes the beat nearest the playhead a downbeat |

**BPM**

| Button | What it does |
|---|---|
| ![](../images/en-US/ctl/editor0_010.png) | Tap along with the beat to set the reference BPM (tap). A pause of more than 2 seconds starts the taps again. While the tempo is not 100 %, it is yellow and the tapped BPM is converted to the track's own |
| ![](../images/en-US/ctl/editor0_011.png) | The reference BPM. You can also type it in |
| ![](../images/en-US/ctl/editor0_009.png) | Clears the reference BPM and the taps |
| ![](../images/en-US/ctl/editor0_012.png) | Applies the reference BPM to the current segment (the downbeat at the segment start) |
| ![](../images/en-US/ctl/editor0_013.png) | Makes the reference BPM the current segment's start tempo (a ramp to its end tempo) |
| ![](../images/en-US/ctl/editor0_014.png) | Makes the reference BPM the current segment's end tempo (a ramp from its start tempo) |
| ![](../images/en-US/ctl/editor0_020.png) ![](../images/en-US/ctl/editor0_021.png) | Halves / doubles the BPM. The downbeats stay |
| ![](../images/en-US/ctl/editor0_015.png) | Analyzes the current segment's beatgrid again from the audio. With a reference BPM set, it analyzes it at that BPM |

**Segments**

| Button | What it does |
|---|---|
| ![](../images/en-US/ctl/editor0_016.png) | Splits the current segment at the playhead |
| ![](../images/en-US/ctl/editor0_017.png) ![](../images/en-US/ctl/editor0_018.png) | Merges the previous / next segment into the current one (keeps the current tempo and phase) |
| ![](../images/en-US/ctl/editor0_022.png) ![](../images/en-US/ctl/editor0_023.png) ![](../images/en-US/ctl/editor0_024.png) ![](../images/en-US/ctl/editor0_025.png) | Sets the current segment's time signature to 3/4, 4/4, 5/4 or 7/4 |
| ![](../images/en-US/ctl/editor0_027.png) | Sets another time signature (1/4 to 8/4) |
| ![](../images/en-US/ctl/editor0_026.png) | Turns the metronome on and off (`M`) |

### Fixing a beatgrid, step by step

1. Turn on the metronome and listen to the start of the track.
2. If all the beats are off by the same amount, align them with the 1 ms / 10 ms shifts in the **All** scope.
3. If the first beat of the bar is wrong, move to the real first beat and click the downbeat button.
4. If the tempo changes partway and the grid doesn't follow, split the segment where it changes, then analyze that segment again or set its BPM with TAP.
5. If the BPM was read at double or half, click x2 / x1/2.

## KEY

A track whose key changes is divided into key segments. Keys are shown in both Alphanumeric and standard notation (for example, `8B / C`).

![KEY page](../images/en-US/editor_page_1.png)

| Button | What it does |
|---|---|
| ![](../images/en-US/ctl/editor1_001.png) ![](../images/en-US/ctl/editor1_002.png) | Applies the key-changing tools to the whole track / the current segment |
| ![](../images/en-US/ctl/editor1_003.png) ![](../images/en-US/ctl/editor1_004.png) | Moves boundaries by one beat / one bar |
| ![](../images/en-US/ctl/editor1_005.png) ![](../images/en-US/ctl/editor1_006.png) | Moves the start of the current key segment earlier / later |
| ![](../images/en-US/ctl/editor1_007.png) ![](../images/en-US/ctl/editor1_008.png) | Moves the end of the current key segment earlier / later |
| ![](../images/en-US/ctl/editor1_009.png) | Analyzes the key of the whole track again |
| ![](../images/en-US/ctl/editor1_010.png) | Analyzes the key of the current key segment again |
| ![](../images/en-US/ctl/editor1_019.png) | Picks the key on the Alphanumeric wheel. For the whole track, the track becomes one segment in that key |
| ![](../images/en-US/ctl/editor1_011.png) ![](../images/en-US/ctl/editor1_012.png) | A semitone down / up |
| ![](../images/en-US/ctl/editor1_013.png) ![](../images/en-US/ctl/editor1_014.png) | One step down / up the circle of fifths (Alphanumeric -1 / +1) |
| ![](../images/en-US/ctl/editor1_020.png) | Switches to the relative key (C ↔ Am) |
| ![](../images/en-US/ctl/editor1_015.png) | Splits the current key segment at the beat nearest the playhead |
| ![](../images/en-US/ctl/editor1_016.png) ![](../images/en-US/ctl/editor1_017.png) | Merges the previous / next key segment into the current one (keeps the current key) |
| ![](../images/en-US/ctl/editor1_018.png) | Merges all neighboring segments that have the same key |

While the key you hear is not the track's (the deck's KEY shift, or a tempo change with MT off), the key-changing tools are yellow: they still change the track's own keys.

### Checking the key by ear

The three buttons on the right play the current key's notes under the music, until you click them again. They follow the key under the playhead and work while stopped too.

| Button | Sound | What to listen for |
|---|---|---|
| ![](../images/en-US/ctl/editor1_021.png) | Root | If it feels like the note the music rests on, the tonic is right |
| ![](../images/en-US/ctl/editor1_022.png) | Root and fifth | If it sounds natural from start to end, the key is right. If it keeps clashing, try moving a semitone or a fifth, or look for where the key changes |
| ![](../images/en-US/ctl/editor1_023.png) | Tonic chord | If the root is right but the chord clashes, try switching major / minor. If the melody keeps resolving somewhere else, try the relative key |

## Phrases

The structure of the track (intro, verse, chorus and so on). Phrases are shown as colored strips in the main view and the overview. When a label appears more than once, the phrases are numbered (Verse1, Verse2 …).

![PHRASE page](../images/en-US/editor_page_2.png)

| Button | What it does |
|---|---|
| ![](../images/en-US/ctl/editor2_001.png) ![](../images/en-US/ctl/editor2_002.png) | Moves boundaries by one beat / one bar |
| ![](../images/en-US/ctl/editor2_003.png) ![](../images/en-US/ctl/editor2_004.png) | Moves the start of the current phrase earlier / later |
| ![](../images/en-US/ctl/editor2_005.png) ![](../images/en-US/ctl/editor2_006.png) | Moves the end of the current phrase earlier / later |
| ![](../images/en-US/ctl/editor2_007.png) | Analyzes the phrases of the whole track again on the current beatgrid |
| ![](../images/en-US/ctl/editor2_008.png) | Splits the current phrase at the beat nearest the playhead |
| ![](../images/en-US/ctl/editor2_009.png) ![](../images/en-US/ctl/editor2_010.png) | Merges the previous / next phrase into the current one (keeps the current label) |
| ![](../images/en-US/ctl/editor2_011.png) | Replaces all CUE points with the ones the CUE rules (**Settings > Analysis > CUE**) give the current phrases |
| ![](../images/en-US/ctl/editor2_012.png) | Clears the current phrase's label (UNASSIGNED) |
| ![](../images/en-US/ctl/editor2_022.png) | Counts the beats that pass while you hold it. The box next to it shows the count and the current bar.beat |

**Labels**: set the current phrase's label with the buttons on the right.

| Label | Meaning |
|---|---|
| LEAD_IN | A short lead-in at the very start of the track |
| INTRO | Intro |
| VERSE | Verse (A-melo, B-melo) |
| CHORUS | Chorus (sabi) |
| BREAK_CHORUS | A chorus where the instruments drop out and it goes quiet (ochisabi) |
| BRIDGE | Bridge (C-melo) |
| OUTRO | Outro |
| INTERLUDE | Interlude |
| SILENCE | Silence |

INTRO, INTERLUDE and OUTRO are the sections that mix well with other tracks. They become your mix points, so set the boundaries of these three labels especially carefully. If a track ends on a chorus, keep it CHORUS to the end; use OUTRO only when the ending differs from the chorus.

You can change the label names and their abbreviations in the overview in **Settings > View > Phrase Labels**.

## CUE

Edit JumpCUEs and CUE points here.

- **JumpCUE**: points in a track that connect naturally to each other. You can jump between JumpCUEs of the same color. There are 26 slots, A to Z; the keys work on A to H.
- **CUE point**: a mark at a key point of the track (such as the start of a phrase). There is no limit on how many you can have.

![CUE page](../images/en-US/editor_page_3.png)

Switch between the JumpCUE list and the CUE point list with the two buttons at the top left. The arrows under them turn the list's pages (eight slots a page).

### JumpCUE

| Control | What it does |
|---|---|
| **SET** (`Ctrl+1`–`Ctrl+8`) | Puts a JumpCUE in an empty slot (at the nearest beat) |
| **JUMP** (`1`–`8`) | Jumps to that JumpCUE on the next beat. When stopped, only moves the playhead |
| Double-click the name | Renames it |
| Click the color square | Opens the JumpCUE editor |
| Drag a slot onto another slot | Moves the slot (swapping with the JumpCUE there). Hold it over a page arrow to turn the page |
| ![](../images/en-US/ctl/editor3_003.png) | Analyzes the JumpCUEs again on the current beatgrid |

In the JumpCUE editor you can write a comment, change the color (group), move JumpCUEs of the same color together by a beat or a bar (`Ctrl+G` / `Ctrl+J` / `Ctrl+K` / `Ctrl+L`: a bar earlier, a beat earlier, a beat later, a bar later), and delete the JumpCUE (`Ctrl+Shift+1`–`Ctrl+Shift+8` also delete). Click its close button or the color square again to close it.

![JumpCUE editor](../images/en-US/jc_editor.png)

### CUE points

![CUE point list](../images/en-US/editor_cuepoints.png)

| Control | What it does |
|---|---|
| **MEMORY** (`Ctrl+T`) | Puts a CUE point on the beat (or the track's start or end) nearest the playhead |
| **CALL** | Moves to that CUE point (when not playing). `R` / `T` go to the previous / next CUE point |
| Click the color square | Changes the color or deletes it. `Ctrl+Shift+R` deletes the CUE point the playhead is on |
| Double-click the name | Renames it |

The analysis sets CUE points automatically from the phrases. In **Settings > Analysis > CUE**, choose for each label whether a phrase gets one at its start, at its end, and between phrases of that label in a row, and set limits (the least gap, the most CUE points, which labels are kept first).

## Reanalysis and editing

- A page's reanalysis button analyzes only that part again. Your edits elsewhere stay.
- While a reanalysis runs, you cannot edit. Playback, the metronome, TAP, beat counting, the key's listening buttons and moving between CUEs still work.
- To analyze the whole track again, right-click it in the track list and choose **Reanalyze Track**.
