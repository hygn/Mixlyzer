# Backup and Restore

## Backing up the library

Puts your library into a single file (`.mxlib`). Use it when you change computers, or to keep the current state before a big job.

1. In **Settings > Library > Database**, click **Back Up Library**.
2. Choose where to save it and the file name.

What goes in: the library database, every track's analysis, thumbnails, search indexes, the tie-up web lookup cache, settings, shortcuts, the MIDI mapping and any models you retrained yourself.

Music files are not included. Back them up separately.

While a backup or a restore runs, Mixlyzer's other windows can't be used. Playback goes on.

## Restoring the library

1. In **Settings > Library > Database**, click **Restore Library** and choose the backup file. If the editor has unsaved edits, save or undo them first.
2. In the restore window, check what the backup holds (when it was made, the OS it was made on, the number of tracks, its size).
3. Set the **New library folder**. It must be a new or empty folder. A new folder beside the current library is filled in.
4. Click **Restore**. Mixlyzer restarts with the restored library.

The library you are using now is not deleted; it stays as it is. Your shortcuts, MIDI mapping and retrained models are replaced by the backup's; the ones on this computer are kept beside them.

A backup whose library version differs from this Mixlyzer's cannot be restored.

> We strongly recommend restoring only backups you made yourself. A backup includes settings, and restoring one you got from someone else can overwrite yours.

### Moving to another computer

If your music files are in a different place now, connect the folders in the **Music folders** table of the restore window.

| Column | What it shows |
|---|---|
| In the Backup | The folder that held the music on the computer the backup was made on |
| Tracks | The number of tracks in that folder |
| On This Device | The folder on this computer that holds the same music. Set it with **Choose Folder** |
| Found | How many tracks were found in the folder on this device, how many differ in size and how many are missing |

Tracks in connected folders move to the new location. Tracks in folders you don't connect keep their original paths, except a folder on another computer (a network folder): connect it, or the restore is refused. You can also move between Windows, macOS and Linux.

Settings that differ from computer to computer, such as the audio device, stay as this computer has them instead of coming from the backup.

## Backups before writing

When Mixlyzer writes to a music file's tags or to rekordbox's analysis file, the confirmation window first asks whether to make a backup. When you write several tracks at once, the choice applies to all of them.

| Written to | Backup choices | To undo |
|---|---|---|
| File tags | None / The tags only / The whole file | **Restore from Backup** under File tags in the Sync tab |
| rekordbox phrases | None / The analysis file (.EXT) / The track's analysis folder | **Restore from Backup** under Rekordbox in the Sync tab |

**Restore from Backup** works on one selected track at a time.

You can see the backups you made, with their kind, when they were made and their size, in **Settings > Library > Backups**. Select the ones you no longer need and click **Delete Selected** to delete them. **Open Folder** opens the folder they are kept in.

## Unsaved edits

If you have unsaved edits in the editor, Mixlyzer asks whether to **Save** them when you load another track, unload the track, reanalyze it or close the app. Before restoring a library, save or undo them.

## Libraries from an earlier version

When Mixlyzer opens a library made by an earlier release, it first asks whether to migrate it (**Migrate the Library**). The files the migration replaces are kept in the `migration_backups` folder inside the library folder. Once the library works as it should, you can delete that folder. A library made by a later Mixlyzer is not opened.

## Where your data is kept

Your library and settings are in the Mixlyzer folder (on macOS, `~/Library/Application Support/Mixlyzer`).

| Location | What it holds |
|---|---|
| `library/` | The library database and each track's analysis. Another folder can be set with **Library path** in **Settings > Library > General** |
| `config.json`, `deck.json` | Settings |
| `backups/` | Backups made before writing tags (`backups/tags/`) or rekordbox analysis (`backups/rekordbox/`) |
| `rekordbox.xml` | The Rekordbox XML (default location) |
