# AGENTS (stretchrs)

The time stretch and key shift for a DJ deck: Mixlyzer's native engine uses it; the standalone player's engine
still has its own copy of the same code (it is to move onto this crate).

## The interface (`src/lib.rs` names it; everything else is private)
- Frozen: the user wants it never changed again. A new need is a new field of a `#[non_exhaustive]` struct (`Setup`,
  `Params`, `Rendered`, `Hooks`, `Stats`, `Profile`) or a new method, never a change of one there.
- `Stream` (`src/stream.rs`): the one real-time interface. `Stream::new(&Setup)` (channels 1..=`CHANNELS_MAX`, rate
  44.1 - 192 kHz, profile; None outside them; all it allocates), then `render` / `prepare` / `prepare_step` /
  `follow` / `work_ahead` with the program's `Source`, where to play (`Place`: pos, step, pitch; step, pitch and
  step / pitch above 0 and 16 at most, pos within 2^52) and the call's `Params` (keep_streaming, restore_attacks, the
  table lent for the call), `Rendered` back (frames, content, slow); `position`, `input_step`, `output_until`;
  `reset`; `clone_from` copies without an allocation. A call it cannot use (a source of other channels, a place out
  of range, a span of the wrong length) is refused: no frames or silence, `prepare_step` true and `work_ahead` false
  (a loop until done ends), said once through `Hooks::report`, never a panic (`misuse_is_refused_not_a_panic`).
- `Source` / `SourceId` / `Span` / `Plain` (`src/source.rs`): the program holds the samples and reads windows for the
  stream. `SourceId::track`: a stream goes on across sources of one track (a stems' mix in its place) and a table
  serves all of them; `version`: the samples themselves (the detector's downmix made again).
- `DetectorTable::spawn(samples, channels, rate, track)` (optional: `Params::table` None by default, each stream then
  detecting its own; dropped, its thread stops), `resample` (`varispeed`, `read_at` over a `Source` into the caller's
  slice), `stretch_buffer` (offline), `install(Hooks { report, pace, thread_start })`, `stats` (`failed`; with the
  feature `testing` the thread's counts and `Stream::stream_state`, for the engines' tests), `warm` (once a process:
  `Stream::new` and `DetectorTable::spawn` make it; a program calling the readers first calls it before its threads
  start), `key_ratio`, `Profile`. A table serves only the streams of its track, frames, channels and rate (another
  rate: the stream detects its own, `a_table_of_another_rate_is_not_read`).
- An attack's restoration is made 2 frames a render beyond those it reads (`Stream::RESTORE_FRAMES`), the same
  samples as all at once (`an_attacks_restoration_made_a_few_frames_a_render_is_the_same`): no knob.

## Layout
- `src/stretch.rs`: the time stretch (`Stretcher`, `Config`: crate-internal, `MIXLYZER_STRETCH_CFG` overrides it;
  `DetectorTable`); `src/split.rs` its band split.
- `src/keyshift.rs`: the key shift (`Pitched`, the stretcher read at the pitch ratio: what `Stream` wraps);
  `src/resample.rs` the readers it uses (the Kaiser sinc, varispeed).
- `src/source.rs`: what a stream reads (`Source`; inside, `Src`: the program's or a slice); `src/vk.rs`: VOLK's
  kernels (private: an engine declares its own; `warm` makes their first calls).
- `src/check.rs`: `check!`, its breaches handed to the program's reporter (`install`).
- `src/rtalloc.rs`: the allocator counting real-time allocations (the tests' global allocator; private).
- `src/lib.rs`: the profiles, the hooks, `stats`, `stretch_buffer` (offline).

## Profiles (chosen at creation: `Setup::profile`)
- `Hq`: attacks restored, 20 ms windows, look-ahead 100 ms (Mixlyzer's).
- `Ll`: 10 ms windows, 74 ms (the standalone player's).
- `Xll`: attacks' phases reset, none restored, 24 ms.
- A stream's, set when it is made (`Setup::new` takes `Hq`, `Profile::default()`); never a build's feature: streams
  of every profile run in one program, and a detector table serves them all. A profile is the stretch's attack
  settings only; every other value is shared (the detector's too).

## Build and test
- VOLK is found by pkg-config (the `volk` crate): `PKG_CONFIG_PATH` at its install's `lib/pkgconfig`, its library on
  `PATH` (Windows) for the tests. Mixlyzer's `build/audio_engine.py` builds one (`audioengine/native/third_party`).
- `cargo test --release` (Hq), and the tests in the other profiles by their settings in `MIXLYZER_STRETCH_CFG`: LL
  `attack_window_ms=10,attack_after_ms=10`, xLL those and `attack_reset=1`.

## Rules
- A change keeps each profile's output bit-identical unless it means to change the sound: compare renders before
  and after (tempo, key, a key sweep) in each profile.
- The environment's settings (`MIXLYZER_STRETCH_CFG`, `MIXLYZER_STRETCH_STATS`, `MIXLYZER_WARM`,
  `MIXLYZER_STRETCH_PMU` with the `pmu` feature) keep the engines' names, so their measurement scripts work as before.
- Nothing allocates on a real-time call once a stream is made (`keyshift::tests::a_stream_allocates_nothing...`,
  `stream::tests::the_programs_calls_allocate_nothing`).
