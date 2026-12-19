# Library

![Library](../images/en-US/library.png)

From left to right: the Sources panel, the search field with the track list, and the track panel.

## Adding tracks

| How | Result |
|---|---|
| Drag files or folders onto the track list | Analyzes them and adds them to the library. Folders include their subfolders |
| Drag files or folders onto a playlist | Analyzes them and adds them to the library and to that playlist |
| Select tracks in Local Folders, then right-click > **Analyze Track** | Analyzes and adds the selected tracks |
| Drag a single file onto the deck area | Plays it right away and adds it to the library when the analysis is done |

Tracks that have not been analyzed yet are dimmed in the list. The status bar shows how many tracks are left; see each analysis under **Workers** in the menu bar.

## Track list

- **Double-click**: loads the track onto the deck. The loaded track is shown in green.
- **Click a column header**: sorts by that column. Title, Artist, Album and Tie-up can also be sorted by how they read (**Settings > Search > Sort names**). The Album column keeps an album's tracks in disc and track order.
- Choose which columns are shown, and their order, in **Settings > View > Library**.

Right-click menu:

| Item | What it does |
|---|---|
| Show in Explorer | Opens the folder that holds the file (**Show in Finder** on macOS, **Show in File Manager** on Linux) |
| Remove from Library | Removes the track from the library, with its analysis and edits, after asking. The music file is not deleted |
| Edit Track | Opens the Edit tab of the track panel (one track only) |
| Analyze Track / Reanalyze Track | Analyzes the track (again). When reanalyzing, you can pick analysis options for this time only |
| Reload Tags | Reads the file's tags again, shows the values that differ from the library and applies only the ones you choose |
| Export Track | Opens the Export tab of the track panel |
| Remove from Playlist | Appears only while you are viewing a playlist |
| Add to Playlist | Adds the track to the chosen playlist |

## Search

The list is filtered as you type in the search field. In the list on the right, choose which column to search (**All** searches every visible column).

While there is a search, the best matches come first. Click a column header to sort by that column instead, until you clear the search.

### Searching in Korean, Japanese and Chinese

Titles, artists, albums and tie-ups are found by how they read, even if you don't type the original spelling.

| You type | It finds |
|---|---|
| `ゆめじ` | 夢路らびりんす (the kanji as kana) |
| `유메지` | 夢路らびりんす (Japanese read as Hangul) |
| `yumeji` | 夢路らびりんす (romaji) |
| `ㅇㅇㅋㄱ` | 宵加減テトラゴン (the initial consonants of 요이카겐) |
| `킨이로` | Happy★Pretty★Clover (its tie-up work, きんいろモザイク) |
| `사랑하는 소행성` | 歩いていこう！ (the Korean title of its tie-up work) |
| `tkfkdgksms` | 歩いていこう！ (`사랑하는` typed with the keyboard left in English mode) |

![Finding a Japanese title by its romaji](../images/en-US/library_search_roman.png)

- **Fuzzy**: when on (the default), also finds names that sound similar (when what you type reads as 6 letters or more). It finds tracks even with a typo.
- **As written**: when on, finds the text as it is written, not by its reading (**Fuzzy** is then off). Symbols a keyboard does not type (♡ ☆ 〜) are skipped, so 恋カナ finds 恋♡カナ.
- Choose which language kanji are read in, and how Hangul is read, in **Settings > Search**.

### Filters

| Button | It finds |
|---|---|
| Phrase | Tracks with a phrase of the chosen label. You can also require a BPM or key inside that phrase |
| BPM → | Tracks whose BPM changes from one tempo to another |
| Key → | Tracks whose key changes from one key to another |

Turn on **Compat** in a key condition to also accept ±1 on the Alphanumeric wheel and the relative key. In the BPM → and Key → conditions, **1st** requires the change to start at the first segment, and **Min seg** sets how long both sides of the change must last. Use **AND** / **OR** to choose whether every condition must match or any one is enough, and **Clear** to remove all conditions.

## Search by Music

Click the microphone button left of the search field (`Alt+M`) to find tracks in your library by listening through the microphone. Hum, sing or whistle the melody, or play the track from your phone.

- The results keep updating while it listens, with the most likely track at the top.
- Click the name of the input device to choose another microphone.
- Double-click a result to load that track and move to where it was found.
- If nothing is found, hum or whistle for 8 seconds or more.
- Click the microphone button again to stop listening, and the close button to go back to the list.

A track must be in the search index to be found. The index is made during analysis. Check it in **Settings > Search > Search by Music**, and click **Index Now** to add the tracks that are missing.

## Sources panel

| Source | What it shows |
|---|---|
| Library | Every analyzed track |
| Mix Candidates | Tracks that mix well after (or before) the loaded track, closest BPM first |
| Related Tracks | Tracks by the **Same Artist**, from the **Same Album** or with the **Same Tie-up Work** as the loaded track, and other **Variants** of the same song |
| Tracks with Variants | Songs with two or more versions in your library, grouped by song |
| Playlists | Your playlists and folders |
| Local Folders | The music folders set in **Settings > Library > General** (**Local music folders**). Files that have not been analyzed are shown too. Right-click > **Refresh Folders** reads them again |

### Mix Candidates

![Mix Candidates](../images/en-US/library_mix.png)

When you choose Mix Candidates, its conditions appear to the right of the search field.

- **Next** / **Previous**: Next finds tracks that come in at their start from the loaded track's interlude or outro; Previous finds tracks whose interlude or outro leads into the loaded track's start
- **BPM ±%**: the tempo difference to allow where the two tracks meet (one at half or double the other also counts)
- **Key**: the keys where the two tracks meet must be the same, the relative key or ±1 on the Alphanumeric wheel
- **AND** / **OR**: whether both the BPM and key conditions must match, or either one is enough

Hover over a row to see the BPM and key where the two tracks meet.

### Variants

Other versions of the same song are found by their audio. Instrumentals (Inst, Off Vocal), TV-size versions, versions by other singers and the same recording bought from another store are all grouped together. Hover over a row to see how the two versions differ (same mix, short edit, extended version, some sections differ).

### Playlists

Right-click to use **New Playlist**, **New Folder**, **Rename**, **Move Up** / **Move Down** and **Delete Playlist** / **Delete Folder** (a folder is deleted with everything in it, after asking).

- Drag playlists and folders to reorder them or to put them in a folder.
- Drag tracks onto a playlist to add them. While viewing a playlist, drag tracks within the list to reorder them.
- Playlists are included in the Rekordbox XML too.

## Track panel

Click a vertical tab right of the track list (**Edit**, **Index**, **Tie-ups**, **Export**, **Sync**) to open that panel for the selected track. Click the open tab again to collapse it.

With several tracks selected, **Export** and **Sync** work on all of them (see [DJ Software and Export](sync-export.md)); their Title, Artist and Source show the first track's, such as `Title and 2 more`. **Edit**, **Index** and **Tie-ups** work on one track only: they are greyed out. Loading onto the deck, and the shortcuts for Rebuild Audio Fingerprints, Find Tie-ups on the Web, Sync Track to Rekordbox XML and Render Track Audio, also do nothing then.

### Edit

![Edit tab](../images/en-US/track_tab_edit.png)

Change the path, title, artist, album, BPM, key, rating and comment, then click **Apply**. **Reset** discards the changes you haven't applied.

- **Path**: set the new file when you have moved or renamed it. The analysis, playlists and CUEs stay.
- **Rating**: click a star to set it, and click the last star again to clear it.

### Index

You can edit the readings used for search: how the title, artist and album read in Latin letters, a column each, up to 7 readings each. Type in a cell to add a reading, and empty it to remove one. Click **Apply** when done.

**Audio fingerprints** shows whether the track is in the Variants and Search by Music indexes. **Rebuild Audio Fingerprints** rebuilds this track's fingerprint for finding Variants, and its Search by Music index.

### Tie-ups

The works a track appears in, such as anime or games, and its role there (opening, ending, insert song and so on). Manage them with **Add…**, **Edit…** and **Remove**.

- **Add…** and **Edit…** open a window where you find a work by any of its names, or enter a new one: its category, **Start date** (YYYY/MM/DD; the day, or the month and day, may be left out), titles by language, aliases and references. Then set the role, its number (OP2: 2) and the detail of this use.
- A tie-up you add is added to the track's other versions too (**Add a tie-up to the track's versions too** in **Settings > Library > General**, on by default).
- **Find Locally** looks the track up in the theme song list that comes with the app, without sending anything, and lists the candidates: the sure ones are checked, and the checked ones are added.
- **Find on the Web** looks the track up in the theme song list and on the Japanese Wikipedia and Wikidata too (the track's title and artist are sent) and lists the candidates the same way.
- While a track is looked up, other tracks can be looked up too; if another track is selected when the candidates arrive, the sure one is added without asking (or, if there is none, the work the other tracks of its album share) and the status bar says so.
- To look up many tracks at once, select them and choose **Find Tie-ups Locally** from the track list's menu. Each selected track without tie-ups gets the sure one from the theme song list (or, if there is none, the work the other tracks of its album share); tracks that already have tie-ups are left as they are. Its progress is shown in the **Tie-up Lookup** tab of **Workers**, and a message gives the counts when it is done.

A newly analyzed track takes the tie-ups of its other versions in the library. If it has none, its tie-ups are looked up in the theme song list made from the Japanese Wikipedia that comes with the app, without sending anything (**Look up a new track's tie-ups** in **Settings > Library > General**, on by default). Turn on **Also look it up on Wikipedia** under it to look up the tracks the list has nothing for on the Japanese Wikipedia and Wikidata too (their title and artist are sent; off by default). If nothing sure is found, the work that the other tracks of its album share is added. Each lookup is shown in the **Tie-up Lookup** tab of **Workers**.

### Export, Sync

See [DJ Software and Export](sync-export.md).

## Tie-up Works

**Tie-up Works** in the menu bar shows every tie-up work in your library, with its start date and how many tracks use it. Find a work by any of its names, or show one category only. You can edit a work's category, start date, names (titles by language, aliases) and references, merge two entries of the same work (**Merge Into…**), or delete a work with its tie-ups (**Delete Work**). Your changes appear right away in the library and in the comments of the Rekordbox XML.

![Tie-up Works](../images/en-US/win_works.png)
