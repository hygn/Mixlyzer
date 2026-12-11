-- library.db's schema as commit 31be76a made it (LibraryDB.connect), for tests/test_library_schema.py
CREATE TABLE tracks (
            uid         TEXT PRIMARY KEY,
            path        TEXT NOT NULL UNIQUE,
            title       TEXT NOT NULL DEFAULT '',
            artist      TEXT DEFAULT '',
            album       TEXT DEFAULT '',
            bpm         REAL,
            key         INTEGER,
            duration    REAL,
            total_samples INTEGER,
            rating      INTEGER DEFAULT 0,
            added_ts    INTEGER NOT NULL,
            comment     TEXT DEFAULT '',
            file_mtime  REAL DEFAULT 0,
            file_size   INTEGER DEFAULT 0
        );
CREATE TABLE playlists (
            uid        TEXT PRIMARY KEY,
            name       TEXT NOT NULL COLLATE NOCASE,
            sort_index INTEGER NOT NULL DEFAULT 0
        );
CREATE TABLE playlist_tracks (
            playlist_uid TEXT NOT NULL,
            position     INTEGER NOT NULL,
            track_uid    TEXT NOT NULL,
            PRIMARY KEY (playlist_uid, position),
            FOREIGN KEY (playlist_uid) REFERENCES playlists(uid) ON DELETE CASCADE,
            FOREIGN KEY (track_uid) REFERENCES tracks(uid) ON DELETE CASCADE
        );
CREATE TABLE playlist_folders (
            uid        TEXT PRIMARY KEY,
            name       TEXT NOT NULL,
            parent_uid TEXT REFERENCES playlist_folders(uid) ON DELETE CASCADE,
            sort_index INTEGER NOT NULL DEFAULT 0
        );
CREATE TABLE playlist_folder_items (
            playlist_uid TEXT PRIMARY KEY REFERENCES playlists(uid) ON DELETE CASCADE,
            folder_uid   TEXT NOT NULL REFERENCES playlist_folders(uid) ON DELETE CASCADE
        );
CREATE TABLE track_readings (
            track_uid TEXT NOT NULL,
            field     TEXT NOT NULL,
            slot      INTEGER NOT NULL,
            reading   TEXT NOT NULL,
            source    TEXT NOT NULL,
            PRIMARY KEY (track_uid, field, slot),
            FOREIGN KEY (track_uid) REFERENCES tracks(uid) ON DELETE CASCADE
        );
CREATE TABLE track_reading_removals (
            track_uid TEXT NOT NULL,
            field     TEXT NOT NULL,
            reading   TEXT NOT NULL,
            PRIMARY KEY (track_uid, field, reading),
            FOREIGN KEY (track_uid) REFERENCES tracks(uid) ON DELETE CASCADE
        );
CREATE TABLE track_name_keys (
            track_uid TEXT NOT NULL,
            field     TEXT NOT NULL,
            rules     INTEGER NOT NULL,
            initials  TEXT NOT NULL,
            abc       TEXT NOT NULL,
            hangul    TEXT NOT NULL,
            gojuon    TEXT NOT NULL,
            PRIMARY KEY (track_uid, field),
            FOREIGN KEY (track_uid) REFERENCES tracks(uid) ON DELETE CASCADE
        );
CREATE TABLE track_tag_sources (
            track_uid TEXT NOT NULL,
            field     TEXT NOT NULL,
            slot      INTEGER NOT NULL,
            source    TEXT NOT NULL,
            PRIMARY KEY (track_uid, field, slot),
            FOREIGN KEY (track_uid) REFERENCES tracks(uid) ON DELETE CASCADE
        );
CREATE TABLE track_bpm_segments (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            track_uid     TEXT NOT NULL,
            seq_index     INTEGER NOT NULL,
            start_sec     REAL NOT NULL,
            end_sec       REAL NOT NULL,
            duration_sec  REAL NOT NULL,
            bpm           REAL,
            bpm_rounded   INTEGER,
            time_signature INTEGER DEFAULT 4,
            bpm_end       REAL,
            UNIQUE(track_uid, seq_index)
        );
CREATE TABLE track_key_segments (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            track_uid     TEXT NOT NULL,
            seq_index     INTEGER NOT NULL,
            start_sec     REAL NOT NULL,
            end_sec       REAL NOT NULL,
            duration_sec  REAL NOT NULL,
            key_value     INTEGER,
            key_label     TEXT DEFAULT '',
            UNIQUE(track_uid, seq_index)
        );
CREATE TABLE track_phrase_sections (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            track_uid           TEXT NOT NULL,
            phrase_seq_index    INTEGER NOT NULL,
            section_index       INTEGER NOT NULL,
            phrase_label        TEXT NOT NULL,
            phrase_start_sec    REAL NOT NULL,
            phrase_end_sec      REAL NOT NULL,
            phrase_duration_sec REAL NOT NULL,
            start_sec           REAL NOT NULL,
            end_sec             REAL NOT NULL,
            duration_sec        REAL NOT NULL,
            bpm_seq_index       INTEGER,
            bpm                 REAL,
            bpm_rounded         INTEGER,
            time_signature      INTEGER,
            key_seq_index       INTEGER,
            key_value           INTEGER,
            key_label           TEXT DEFAULT '',
            UNIQUE(track_uid, phrase_seq_index, section_index)
        );
CREATE INDEX idx_tbs_track_uid ON track_bpm_segments(track_uid);
CREATE INDEX idx_tbs_bpm_duration ON track_bpm_segments(bpm_rounded, duration_sec);
CREATE INDEX idx_tks_track_uid ON track_key_segments(track_uid);
CREATE INDEX idx_tks_key_duration ON track_key_segments(key_value, duration_sec);
CREATE INDEX idx_tps_track_phrase ON track_phrase_sections(track_uid, phrase_seq_index, section_index);
CREATE INDEX idx_tps_label_bpm ON track_phrase_sections(phrase_label, bpm_rounded, phrase_duration_sec);
CREATE INDEX idx_tps_label_bpm_value ON track_phrase_sections(phrase_label, bpm, phrase_duration_sec);
CREATE INDEX idx_tps_label_key ON track_phrase_sections(phrase_label, key_value, phrase_duration_sec);
CREATE INDEX idx_playlists_sort ON playlists(sort_index);
CREATE INDEX idx_playlist_tracks_track ON playlist_tracks(track_uid);
CREATE INDEX idx_playlist_folders_parent ON playlist_folders(parent_uid);
CREATE INDEX idx_playlist_folder_items_folder ON playlist_folder_items(folder_uid);
CREATE TABLE tieup_work (
    id       TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT 'other'
);
CREATE TABLE tieup_name (
    work_id    TEXT NOT NULL REFERENCES tieup_work(id) ON UPDATE CASCADE ON DELETE CASCADE,
    name       TEXT NOT NULL,
    lang       TEXT NOT NULL CHECK (lang GLOB '[a-z][a-z]-[A-Z][A-Z]'),
    type       TEXT NOT NULL DEFAULT 'official',
    is_primary INTEGER NOT NULL DEFAULT 0,
    rank       INTEGER NOT NULL DEFAULT 0,
    readings   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (work_id, name)
);
CREATE TABLE tieup_url (
    work_id TEXT NOT NULL REFERENCES tieup_work(id) ON UPDATE CASCADE ON DELETE CASCADE,
    url     TEXT NOT NULL,
    label   TEXT NOT NULL DEFAULT '',
    rank    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (work_id, url)
);
CREATE TABLE tieup (
    track_uid TEXT NOT NULL REFERENCES tracks(uid) ON DELETE CASCADE,
    work_id   TEXT NOT NULL REFERENCES tieup_work(id) ON UPDATE CASCADE ON DELETE CASCADE,
    role      TEXT NOT NULL DEFAULT 'unspecified',
    seq       INTEGER NOT NULL DEFAULT 0,
    detail    TEXT NOT NULL DEFAULT '',
    rank      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (track_uid, work_id, role, seq)
);
CREATE INDEX idx_tieup_work ON tieup(work_id);
CREATE TABLE tieup_name_keys (
    work_id  TEXT NOT NULL,
    name     TEXT NOT NULL,
    rules    INTEGER NOT NULL,
    initials TEXT NOT NULL,
    abc      TEXT NOT NULL,
    hangul   TEXT NOT NULL,
    gojuon   TEXT NOT NULL,
    PRIMARY KEY (work_id, name),
    FOREIGN KEY (work_id, name) REFERENCES tieup_name(work_id, name) ON UPDATE CASCADE ON DELETE CASCADE
);
