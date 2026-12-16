"""Each library version's form, one package a version (``v0_1_0``: library version 0.1.0), in release order
(migration.chain.VERSIONS). A version's package holds everything known of its files, and how a library comes to it:

    __init__.py   VERSION, its version
    form.py       its files: what it reads and writes of them (tables, stored arrays, their keys and layout)
    upgrade.py    run(StepContext) -> StepReport: the library of the version before (its package's form) made this
                  one's (none in the first)

A version's package is a snapshot, fixed once written: it imports the standard library, NumPy, migration.step and
the packages of its own and the version before, never the app (tests/test_migration.py): the app's code changes with
the next version, and a step written with it would write that version's form, not its own. What the app makes again
from the audio or from its own rules (the overview, the loudness, thumbnails, readings, the index rows) is not a
step's: migration.finish makes it once the chain has run, with the app's code as it is.
"""
