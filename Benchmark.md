# Beat tracking benchmark: OSU2Mir

## Systems

| System | Version | Settings |
|---|---|---|
| Mixlyzer | commit `cda094a` | Full analysis profile, lowest BPM 110, dynamic tempo and dynamic downbeats on. Beats and downbeats as stored by the app. |
| DJ application A | 6 (Windows) | A commercial DJ application. BPM range 108–215, tempo change detection automatic. Beat grid as stored by the application, not edited. |
| Beat This! | `final0` checkpoint | Default postprocessing (no DBN), GPU. Audio read by its own loader; 6 files it could not read were decoded with FFmpeg. |

## Dataset

- OSU2Mir: Ziyun Liu, Chris Donahue, "Osu2MIR: Beat Tracking Dataset Derived From Osu! Data", ISMIR 2025 Late-Breaking Demo, [arXiv:2509.12667](https://arxiv.org/abs/2509.12667) (doi:10.48550/arXiv.2509.12667). Subset `osu2beat2025_metered_beats.zip`: 741 annotations of 708 audio files. Each audio file matches the MD5 in its annotation's name.
- 6 audio files were merged by DJ application A into the library entry of another file and have no grid of their own. These 6 files (6 annotations) are excluded for all systems: 702 audio files, 735 annotations.
- Mixlyzer's models were not trained or tuned on this dataset.

## Metrics

- Beats in the first 5 s are excluded (`mir_eval.beat.trim_beats`).
- All beat and downbeat metrics: each track's constant offset is removed first. The offset is the median distance from each reference beat to its nearest estimated beat, using distances within 60 ms (`tests/ground_truth/metrics.py`). Median offset per track: Mixlyzer +20.4 ms, DJ application A +23.2 ms, Beat This! +32.2 ms.
- F, 25 ms / 70 ms: F-measure with a ±25 ms / ±70 ms window, each event matched once.
- Octave forgiven: the maximum F over the estimate, the estimate at double tempo (midpoints added) and at half tempo (either phase). Off-beat at the same tempo is not forgiven.
- CMLt, AMLt: `mir_eval` 0.8 defaults.
- 95 % intervals: bootstrap, 2000 resamples of audio files.

## Results

735 annotations, mean per annotation.

| Metric | Mixlyzer | DJ application A | Beat This! |
|---|---|---|---|
| Beat F, 25 ms | 0.933 [0.923, 0.942] | 0.887 [0.875, 0.898] | 0.841 [0.830, 0.851] |
| Beat F, 25 ms, octave forgiven | 0.973 [0.968, 0.977] | 0.928 [0.921, 0.936] | 0.870 [0.861, 0.879] |
| Downbeat F, 25 ms | 0.885 [0.873, 0.897] | 0.709 [0.687, 0.730] | 0.805 [0.794, 0.816] |
| Beat F, 70 ms | 0.938 [0.928, 0.947] | 0.898 [0.886, 0.909] | 0.875 [0.866, 0.884] |
| CMLt | 0.839 [0.814, 0.863] | 0.789 [0.765, 0.812] | 0.685 [0.662, 0.708] |
| AMLt | 0.955 [0.947, 0.963] | 0.900 [0.890, 0.910] | 0.764 [0.748, 0.779] |

Annotations where one system scores higher than the other by more than the margin, Mixlyzer against each:

| Metric (margin) | Against | Mixlyzer higher | Other higher | Within margin |
|---|---|---|---|---|
| Beat F, 25 ms, octave forgiven (0.02) | DJ application A | 351 | 28 | 356 |
| | Beat This! | 583 | 27 | 125 |
| Downbeat F, 25 ms (0.05) | DJ application A | 431 | 33 | 271 |
| | Beat This! | 445 | 99 | 191 |

Tempo, estimate's median beat interval against the annotation's:

| | Mixlyzer | DJ application A | Beat This! |
|---|---|---|---|
| Same (within 4 %) | 87.1 % | 86.5 % | 78.9 % |
| Double or half | 12.7 % | 12.4 % | 13.2 % |
| Other | 0.3 % | 1.1 % | 7.9 % |

Tempo ranges: Mixlyzer 110–220 BPM, DJ application A 108–215 BPM, Beat This! none.

## Results by group

Groups are assigned from the annotations alone:

- Steady: 99 % of beat intervals within 0.5 % of the median, and all bars of one length.
- Bar changes: steady tempo, at least one bar of another length.
- Tempo changes: the rest.

| Group | Annotations | Metric | Mixlyzer | DJ application A | Beat This! |
|---|---|---|---|---|---|
| Steady | 119 | Beat F, 25 ms, octave forgiven | 0.986 | 0.942 | 0.902 |
| | | Downbeat F, 25 ms | 0.915 | 0.838 | 0.847 |
| Bar changes | 383 | Beat F, 25 ms, octave forgiven | 0.986 | 0.945 | 0.875 |
| | | Downbeat F, 25 ms | 0.885 | 0.634 | 0.800 |
| Tempo changes | 233 | Beat F, 25 ms, octave forgiven | 0.944 | 0.894 | 0.845 |
| | | Downbeat F, 25 ms | 0.871 | 0.767 | 0.792 |
