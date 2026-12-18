"""The Loudness column's fill (core.workflows.loudness_fill): the tracks without one read a few a job, written every so
many, the last ones at the end; a failed job ends the run."""
import unittest

from core.analysis_library import jobs as analysis_jobs
from core.library import jobs
from core.workflows import loudness_fill
from core.workflows.loudness_fill import LoudnessFill


class _Library:
    """The owner's read / write, answered at once (``fail``: the job that fails)."""

    def __init__(self, uids, fail=None):
        self.uids, self.fail = list(uids), fail
        self.reads, self.writes = [], []

    def read(self, job, *args, done, failed):
        if job is self.fail:
            failed(OSError("unreadable"))
        elif job is jobs.tracks_without_loudness:
            done(list(self.uids))
        elif job is analysis_jobs.loudness_of:
            (batch,) = args
            self.reads.append(list(batch))
            done({uid: -float(i) for i, uid in enumerate(batch)})
        else:
            raise AssertionError(job)

    def write(self, job, values, *, done, failed):
        assert job is jobs.set_loudness
        self.writes.append(dict(values))
        done(None)


class LoudnessFillTests(unittest.TestCase):
    def test_read_in_batches_written_in_blocks(self):
        uids = [f"u{i}" for i in range(loudness_fill.WRITE_TRACKS + 40)]
        lib = _Library(uids)
        fill = LoudnessFill(lib)
        fill.start()
        fill.start()                        # once
        self.assertTrue(all(len(b) <= loudness_fill.READ_TRACKS for b in lib.reads))
        self.assertEqual([u for b in lib.reads for u in b], uids)
        self.assertEqual([len(w) for w in lib.writes], [loudness_fill.WRITE_TRACKS, 40])

    def test_nothing_to_read(self):
        lib = _Library([])
        LoudnessFill(lib).start()
        self.assertEqual((lib.reads, lib.writes), ([], []))

    def test_a_failed_read_ends_the_run(self):
        lib = _Library(["a", "b"], fail=analysis_jobs.loudness_of)
        LoudnessFill(lib).start()
        self.assertEqual(lib.writes, [])


if __name__ == "__main__":
    unittest.main()
