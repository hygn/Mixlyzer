"""PlayerController's commands (core.playback.player): every command the controller sends its audio worker is one the
worker runs (_AudioWorker.run_command drops a name not in _COMMANDS without a word: the time stretch's profile was
dropped so, and the engine never got it)."""
import inspect
import re
import unittest

from core.playback import player


class CommandTests(unittest.TestCase):
    def test_every_command_sent_is_run(self):
        sent = set(re.findall(r'self\._send\(\s*"(\w+)"', inspect.getsource(player.PlayerController)))
        self.assertIn("set_stretch_profile", sent)
        self.assertEqual(sent - player._AudioWorker._COMMANDS, set())
        for name in sent:
            self.assertTrue(callable(getattr(player._AudioWorker, name, None)), name)


if __name__ == "__main__":
    unittest.main()
