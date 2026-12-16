# AGENTS (stretchrs)

The time stretch and key shift shared by Mixlyzer's native engine and the standalone player's: one codebase, its
tuning chosen per build.

## Layout
- `src/stretch.rs`: the time stretch (`Stretcher`, `Config`, `DetectorTable`); `src/split.rs` its band split.
- `src/keyshift.rs`: the key shift (`Pitched`); `src/resample.rs` the readers it uses (the Kaiser sinc, varispeed).
- `src/source.rs`: what a stream reads (`Src`); `src/vk.rs`: VOLK's kernels (`warm` before the threads start).
- `src/check.rs`: `check!`, its breaches handed to the program's reporter (`check::set_reporter`).
- `src/rtalloc.rs`: the allocator counting real-time allocations (the tests' global allocator; a program's too).
- `src/lib.rs`: the profiles, the hooks (`set_pacer`), `stretch_buffer` (offline).

## Profiles (features, one a build)
- `hq` (default): attacks restored, 20 ms windows, look-ahead 100 ms (Mixlyzer's).
- `ll`: 10 ms windows, 74 ms (the standalone player's).
- `xll`: attacks' phases reset, none restored, 24 ms.
- `ll` / `xll`: `--no-default-features --features ll`. Two at once is a compile error.
- A profile is `Config`'s attack settings only (`Profile::attack_ms`, `attack_reset`); every other value is shared.
  `Config::of(profile)` and `Stretcher::with_config` give any profile in any build.

## Build and test
- VOLK is found by pkg-config (the `volk` crate): `PKG_CONFIG_PATH` at its install's `lib/pkgconfig`, its library on
  `PATH` (Windows) for the tests. Mixlyzer's `build/audio_engine.py` builds one (`audioengine/native/third_party`).
- `cargo test --release` for each profile (`--no-default-features --features ll`, `... xll`).

## Rules
- A change keeps each profile's output bit-identical unless it means to change the sound: compare renders before
  and after (tempo, key, a key sweep) in each profile.
- The environment's settings (`MIXLYZER_STRETCH_CFG`, `MIXLYZER_STRETCH_STATS`, `MIXLYZER_WARM`,
  `MIXLYZER_STRETCH_PMU` with the `pmu` feature) keep the engines' names, so their measurement scripts work as before.
- Nothing allocates on a real-time call once a stream is made (`keyshift::tests::a_stream_allocates_nothing...`).
