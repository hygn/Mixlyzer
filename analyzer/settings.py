"""What an analysis is asked for: the settings the app hands the analyzer (where they are kept and edited, and the
defaults, are the app's). Every model file is given as the file to read: the analyzer looks for none itself."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

# every analysis decodes at this rate: the learned models were trained on frames of it (the beat tracker's, the key
# model's, the phrase models')
ANALYSIS_SAMPLE_RATE = 22050


@dataclass(frozen=True)
class ModelPaths:
    """The learned models' files, as read."""
    beat_tcn: str            # the beat tracker's frame TCN (its trainings in one file)
    beat_critic: str         # its metronome critic
    beat_decoder: str        # its decoder's costs (JSON)
    downbeat_ctx: str        # the contextual downbeat GBM
    refine_onset: str        # the tempo-change onset GBM
    phrase: str              # the phrase boundary and label models
    jumpcue: str             # the JumpCUE pair models (analyzer.jumpcue.pairs)
    key: str                 # the chord-aware key model


@dataclass(frozen=True)
class CueRule:
    """Where a phrase of a label gets a CUE point."""
    at_start: bool               # where it starts
    at_end: bool                 # where it ends
    # In a run of phrases of the label, the boundaries between them that get one too: this many from the run's
    # start and this many from its end (0 and 0: only next to another label)
    same_label_first: int = 0
    same_label_last: int = 0


@dataclass(frozen=True)
class CuePointRules:
    """The CUE points the analysis sets from the phrases: each label's rule (uppercase label -> CueRule), then the
    track's limits. AutoCUE's point is always kept and counts toward ``max_points``; of the others the lower
    ``priority`` goes first (a label's place in it, an end by its label; a label not in it after those in it), and of
    one priority the later point (``drop_from`` "later") or the earlier one."""
    by_label: Mapping[str, CueRule] = field(default_factory=dict)
    min_gap_bars: int = 0        # no two CUE points closer than this many bars (0: no limit)
    max_points: int = 0          # at most this many CUE points (0: no limit)
    priority: tuple[str, ...] = ()
    drop_from: Literal["later", "earlier"] = "later"


@dataclass(frozen=True)
class JumpCueRules:
    """Where the automatic JumpCUE may put its one pair (Settings > Analysis > CUE): the sections of its earlier and
    its later point, the value it needs, and the rules on its points. The defaults are the ones fitted on the user's
    tracks reviewed whole."""
    earlier: Literal["first_chorus", "chorus", "any"] = "first_chorus"
    later: Literal["last_chorus", "chorus", "any"] = "last_chorus"
    section_margin_beats: int = 4   # a section still holds a point this many beats before its head or past its end
    min_score: float = 0.9          # the pair's score at least this, else no JumpCUE (a wrong pair costs more)
    min_gap_beats: int = 48         # its two points this many beats apart at least
    first_sung_beats: int = 20      # no point within this many beats of the first sung phrase's head
    avoid_cue_points: bool = True   # a pair wholly on CUE points offered some beats earlier (a mix start is hard to jump)


@dataclass(frozen=True)
class AnalysisProfile:
    """How much of the analysis is spent for its speed (the app's assets/analysis/profiles.json, picked in Settings >
    Analysis > Global). The defaults are the whole analysis (Full)."""
    beat_trainings: int = 0              # the beat TCN's trainings decoded (0: all, their consensus; 1: the first)
    metronome_critic: bool = True        # the beat tracker's metronome critic (3:2 / 4:3 misreads)
    key_tuning_estimate: bool = True     # the keys' STFT chroma estimates the tuning (off: 0 cents)
    cqt_gains: str = ""                  # the frame features' CQTs approximated from STFTs with these gains
                                         # (audio.stft_cqt; "": librosa's CQTs)


@dataclass(frozen=True)
class AnalysisSettings:
    models: ModelPaths
    bpm_min: float                       # every tempo is read in the octave from here (bpm_min .. 2 x bpm_min)
    bpm_dynamic: bool = True             # tempo changes within a track (off: one steady grid)
    dynamic_downbeat: bool = True        # odd bars and meter changes of a steady grid (always with bpm_dynamic)
    key_dynamic: bool = True             # key changes within a track (off: one key)
    # AutoCUE: what goes where the LEAD_IN ends (an early first downbeat, or 0:00): a CUE point, a JumpCUE, nothing
    autocue: Literal["off", "cue_point", "jumpcue"] = "off"
    cue_rules: CuePointRules = field(default_factory=CuePointRules)
    jumpcue: bool = True                 # the learned JumpCUE pair analyzed (off: AutoCUE's JumpCUE alone)
    jumpcue_rules: JumpCueRules = field(default_factory=JumpCueRules)
    music_index: bool = False            # Search by Music's index entry made too (about 2 s of CPU a track)
    profile: AnalysisProfile = field(default_factory=AnalysisProfile)
