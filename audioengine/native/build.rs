//! Windows (MSVC): the engine's version resource, linked into mixlyzer-audio.exe: its file and product version (the
//! crate's, which is the app's), product name Mixlyzer, as code signing reads them. Compiled by the Windows SDK's
//! rc.exe, on PATH in vcvars' environment (build/msvc.py); without it a warning only (a test build), and
//! build/audio_engine.py refuses an engine built without the resource.

use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if !windows || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return;
    }
    let version = env::var("CARGO_PKG_VERSION").expect("cargo sets CARGO_PKG_VERSION");
    // 0.2.0 / 0.2.0-alpha -> 0,2,0,0 (the numeric form takes the first three numbers)
    let mut numbers: Vec<u16> = version
        .split(|c: char| !c.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .take(3)
        .map(|part| part.parse().expect("a version number fits 16 bits"))
        .collect();
    numbers.resize(4, 0);
    let fixed = numbers.iter().map(u16::to_string).collect::<Vec<_>>().join(",");
    // no #include: the constants as numbers (VOS_NT_WINDOWS32, VFT_APP), so rc needs no INCLUDE path
    let script = format!(
        r#"1 VERSIONINFO
FILEVERSION {fixed}
PRODUCTVERSION {fixed}
FILEFLAGSMASK 0x3F
FILEFLAGS 0x0
FILEOS 0x40004
FILETYPE 0x1
FILESUBTYPE 0x0
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "FileDescription", "Mixlyzer audio engine"
      VALUE "FileVersion", "{version}"
      VALUE "InternalName", "mixlyzer-audio"
      VALUE "OriginalFilename", "mixlyzer-audio.exe"
      VALUE "ProductName", "Mixlyzer"
      VALUE "ProductVersion", "{version}"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#
    );
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let rc = out.join("version.rc");
    let res = out.join("version.res");
    fs::write(&rc, script).expect("OUT_DIR is writable");
    let compiled = Command::new("rc.exe").arg("/nologo").arg("/fo").arg(&res).arg(&rc).status();
    match compiled {
        Ok(status) if status.success() => println!("cargo:rustc-link-arg-bins={}", res.display()),
        _ => println!("cargo:warning=no version resource: rc.exe (the Windows SDK's) not run"),
    }
}
