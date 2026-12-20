# -*- mode: python ; coding: utf-8 -*-
import os
import re
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

app_name = 'Mixlyzer'

block_cipher = None

icon_path = os.path.abspath(os.path.join(os.path.dirname(vars().get('__file__', 'build/mixlyzer.spec')), '..', 'assets', 'images', 'mixlyzer.ico'))
REPO = os.path.abspath(os.path.join(SPECPATH, '..'))


def shipped(folder, keep=lambda name: True):
    """(file, its folder in the app) for the files under ``folder`` (repo-relative) that ``keep`` accepts."""
    out = []
    for root, _dirs, files in os.walk(os.path.join(REPO, folder)):
        for name in files:
            if keep(name):
                out.append((os.path.join(root, name), os.path.relpath(root, REPO)))
    return out


def ffmpeg():
    """The repository root's FFmpeg into _internal (analyzer/audio/decoder.py looks there): FFmpeg's own code under
    the LGPL (build/ffmpeg.py; one built with --enable-gpl or --enable-nonfree, or with another project's library, is
    refused), the one the notices name (build/notices.py)."""
    sys.path.insert(0, SPECPATH)
    import notices
    if not notices.FFMPEG.is_file():
        print(f"no {notices.FFMPEG.name} at the repository's root: the package leaves FFmpeg out (the decoder then "
              "takes the one on PATH)")
        return []
    version, _compiler, _options = notices.ffmpeg_build(notices.ffmpeg_version_text())
    if f"--- FFmpeg {version}\n" not in notices.OUT.read_text(encoding='utf-8'):
        raise SystemExit(f"the notices do not name FFmpeg {version}: run build/notices.py again")
    return [(str(notices.FFMPEG), '.')]


def build_info():
    """The commit the package is built from, written into it (system.version.BUILD_INFO, read by the diagnostics and
    the smoke test): git's HEAD, else GitHub Actions' GITHUB_SHA; "modified" when a tracked file differs from it,
    each such file printed (not the untracked build outputs, nor the notices, which build/make.py writes again on each
    system: they name the FFmpeg built there). Written in PyInstaller's work folder, not the repository. Without git
    or a commit the package says none."""
    import json
    import shutil
    import subprocess
    sys.path.insert(0, REPO)
    from system.version import BUILD_INFO
    commit, modified = None, False
    git = shutil.which('git')
    if git:
        head = subprocess.run([git, '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True)
        if head.returncode == 0:
            commit = head.stdout.strip()
            changes = subprocess.run([git, '-C', REPO, 'status', '--porcelain', '--untracked-files=no', '--', '.',
                                      ':!assets/notices/THIRD_PARTY_NOTICES.txt'], capture_output=True, text=True)
            modified = changes.returncode != 0 or bool(changes.stdout.strip())
            for line in changes.stdout.splitlines():
                print(f"changed from {commit[:12]}: {line.strip()}")
    commit = commit or os.environ.get('GITHUB_SHA') or None
    if commit is None:
        print("no git commit found: the package names none")
        return []
    path = os.path.join(workpath, BUILD_INFO)
    os.makedirs(workpath, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as out:
        json.dump({'commit': commit, 'modified': modified}, out)
    print(f"built from {commit}{' (modified)' if modified else ''}")
    return [(path, '.')]


def development_modules():
    """The modules of the installed packages the app does not run on (build/notices.py)."""
    sys.path.insert(0, SPECPATH)
    import notices
    return notices.development_modules()


def own_binaries(binaries):
    """The package's binaries, each from the repository (its environment) or the Python it runs on: PyInstaller finds
    a library's DLL by the build computer's search path, so another program's file of the same name would be packaged
    in place of Python's own (an OpenSSL an installer left in a system folder, the C runtime beside a JDK). On
    Windows one found elsewhere is replaced by the Python installation's of that name; Windows' own C runtime
    (ucrtbase, api-ms-win-*: a part of Windows 10 and later) is left to Windows; any other stops the build."""
    sys.path.insert(0, REPO)
    from system import os_support
    if os_support.IS_LINUX:
        # the sound server's client (Qt Multimedia's libpulse, with PipeWire too) is the system's own, never bundled:
        # it speaks to the system's server, and would bring libpulsecommon, libsystemd ... with it
        return [b for b in binaries if not os.path.basename(b[1]).startswith('libpulse')]
    if not os_support.IS_WINDOWS:   # elsewhere the system's libraries are the ones Python and Qt are linked to
        return binaries
    roots = [os.path.normcase(os.path.abspath(root)) + os.sep for root in (REPO, sys.prefix, sys.base_prefix)]
    out, refused = [], []
    for dest, source, kind in binaries:
        if os.path.normcase(os.path.abspath(source)).startswith(tuple(roots)):
            out.append((dest, source, kind))
            continue
        name = os.path.basename(source)
        if name.lower() == 'ucrtbase.dll' or name.lower().startswith('api-ms-win-'):
            continue
        own = [path for path in (os.path.join(sys.base_prefix, name), os.path.join(sys.base_prefix, 'DLLs', name))
               if os.path.isfile(path)]
        if own:
            print(f"{dest}: Python's own ({own[0]}), not {source}")
            out.append((dest, own[0], kind))
        else:
            refused.append(source)
    if refused:
        sys.exit("not packaged, as these are neither the repository's nor Python's (found through the search path "
                 "of this computer):\n  " + "\n  ".join(refused))
    return out


QT_FFMPEG = re.compile(r'^(?:lib)?(?:avcodec|avformat|avutil|avfilter|avdevice|swresample|swscale|postproc)(?:-|\.so\.|\.)\d')


def no_media_backends(binaries):
    """Qt Multimedia's media backends left out (its FFmpeg plugin with the FFmpeg libraries Qt ships, the system's
    backend: Windows Media Foundation's, AVFoundation's, GStreamer's): the app uses only the audio devices, QAudioSink
    and QAudioSource, which Qt Multimedia runs without a backend; the decoder is the root's FFmpeg."""
    def media(dest):
        parts = re.split(r'[\\/]', dest)
        return parts[0] == 'PySide6' and ('multimedia' in parts[:-1] or QT_FFMPEG.match(parts[-1]))
    return [b for b in binaries if not media(b[0])]


a = Analysis(
    ['../app/main.py'],
    pathex=['.'],
    binaries=[],
    # The shipped assets, found through system.resource_paths: not the user's files beside them (a retrained model
    # without default_, assets/shortcuts/shortcuts.json, assets/midi/midi.json). config.json is not bundled: the local one holds personal
    # settings, and load_cfg() writes one from default_cfg() on first launch.
    datas=shipped('assets/weights', lambda name: name.startswith('default_'))
    # the analysis profiles and the CQT approximation's gains their faster ones read (fixed: not the user's)
    + shipped('assets/analysis')
    # the images the app shows (not the design sources: the Photoshop file, the large render)
    + shipped('assets/icons') + shipped('assets/images', lambda name: not name.endswith('.psd')
                                        and name != 'mixlyzer_large.png')
    + shipped('assets/fonts') + shipped('assets/sound')
    + shipped('assets/styles') + shipped('assets/readings')
    # the tie-ups' theme song table with its licence and credits (CC BY-SA 4.0: assets/tieups/NOTICE.txt)
    + shipped('assets/tieups')
    # the third-party notices Help > About shows (build/notices.py)
    + shipped('assets/notices')
    # the UI's languages (system.i18n): the list and each one's catalog
    + shipped('assets/i18n', lambda name: name in ('languages.json', 'mixlyzer.po'))
    + shipped('assets/shortcuts', lambda name: name == 'default_shortcuts.json')
    + shipped('assets/midi', lambda name: name == 'default_midi.json')
    # the artist names kept whole (core.tieups.web), not the user's list beside them
    + shipped('assets/artists', lambda name: name.startswith('default_'))
    # the native audio engine and its VOLK (build/audio_engine.py), as built: copied, not analysed or packed
    + shipped('audioengine/native/bin')
    + ffmpeg()
    # the commit it is built from (system.version.build_commit)
    + build_info()
    # the title readings (core.search.reading): the readers' dictionaries and tables
    + collect_data_files('sudachipy')
    + collect_data_files('sudachidict_core')
    + collect_data_files('anyascii')
    + collect_data_files('pypinyin'),
    # Sudachi imports its dictionary package by name (dict="core")
    hiddenimports=['sudachidict_core'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # the package holds the packages the app runs on alone (pyproject.toml's dependencies and theirs): every other
    # installed one is left out (the development groups': training/'s torch, research/'s matplotlib and Pillow, the
    # docs' sphinx, the catalogs' babel, the build's setuptools; never imported by the app, but found through the
    # libraries' optional imports when installed beside them, torch 4 GB), so the notices name all it carries
    excludes=sorted({'torch', 'torchaudio', 'torchvision', 'tensorboard', 'matplotlib', 'sphinx', 'babel'}
                    | set(development_modules())),
    noarchive=False,
)
a.binaries = no_media_backends(own_binaries(a.binaries))

# Include assets/ recursively
#from PyInstaller.building.datastruct import Tree
#a.datas += Tree('assets', prefix='assets')

def windows_version():
    """Windows: the exe's version resource, as code signing reads it (product name Mixlyzer, the app's version; the
    engine's own: audioengine/native/build.rs); None elsewhere."""
    sys.path.insert(0, REPO)
    from system import os_support
    from system.version import APP_VERSION
    if not os_support.IS_WINDOWS:
        return None
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    numbers = tuple(int(n) for n in re.findall(r'\d+', APP_VERSION)[:3])
    numbers += (0,) * (4 - len(numbers))
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=numbers, prodvers=numbers, mask=0x3F, flags=0x0, OS=0x40004, fileType=0x1,
                          subtype=0x0),
        kids=[StringFileInfo([StringTable('040904B0', [
                  StringStruct('FileDescription', 'Mixlyzer'),
                  StringStruct('FileVersion', APP_VERSION),
                  StringStruct('InternalName', 'Mixlyzer'),
                  StringStruct('OriginalFilename', 'Mixlyzer.exe'),
                  StringStruct('ProductName', 'Mixlyzer'),
                  StringStruct('ProductVersion', APP_VERSION)])]),
              VarFileInfo([VarStruct('Translation', [0x0409, 1200])])])


pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=app_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    # windowed app; MIXLYZER_CONSOLE=1 builds one with a console (its output and errors readable, for testing)
    console=os.environ.get('MIXLYZER_CONSOLE') == '1',
    icon=icon_path,
    version=windows_version(),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=app_name,
)


# macOS: the package as an app bundle (dist/Mixlyzer.app), its data in Application Support
# (system.resource_paths.app_folder); its icon made from the PNG (PyInstaller converts it with Pillow); the
# microphone's use said, as macOS asks before Search by Music listens
sys.path.insert(0, REPO)
from system import os_support
from system.version import APP_VERSION
if os_support.IS_MACOS:
    app = BUNDLE(
        coll,
        name=f'{app_name}.app',
        icon=os.path.join(REPO, 'assets', 'images', 'mixlyzer.png'),
        bundle_identifier='io.github.hygn.mixlyzer',
        version=APP_VERSION,
        info_plist={
            'CFBundleShortVersionString': APP_VERSION,
            # macOS 15 on: the macOS 14 builds of numpy and scipy, PySide6's modules built for 15 (the CI builds
            # for 13 still)
            'LSMinimumSystemVersion': '15.0',
            'NSHighResolutionCapable': True,
            'NSMicrophoneUsageDescription': 'Search by Music listens to the music playing near you to find it in '
                                            'your library.',
        },
    )
