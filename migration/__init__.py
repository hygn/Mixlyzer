"""The library migration: everything this app knows of an earlier version's library, and how it is brought to this
app's version (one way, every tagged release from v0.2.0 on to every later one, one version at a time).

    status.inspect(folder)        what a library folder is to this app (NEW, CURRENT, MIGRATE, NEWER, UNSUPPORTED)
    process.run(folder, ...)      a MIGRATE library migrated, always in a process of its own
    chain                         the versions in order and their runner (in that process only)
    versions/<vX_Y_Z>/            one package a library version: its form, and its upgrade from the version before;
                                  fixed snapshots, importing no app code
    finish                        after the chain, what the app makes again with its own code (the overview from the
                                  audio, readings, index rows, thumbnails)
    step                          what an upgrade is given and reports

Inside the library's boundary (tests/test_library_boundary.py): while the migration runs, its process is the
library's one owner; the app's owner (core.library.service) opens only a library of this version.
"""
