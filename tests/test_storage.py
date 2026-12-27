import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.json_files import write_json
from core.trace import TurnTrace


class StorageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_failed_json_replace_preserves_previous_content_and_removes_temporary_file(self):
        target = self.root / "settings.json"
        write_json(target, {"saved": "первое значение"})
        with patch("core.json_files.Path.replace", side_effect=OSError("test replace error")):
            with self.assertRaises(OSError):
                write_json(target, {"saved": "new value"})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"saved": "первое значение"})
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_trace_concurrent_writers_separate_an_incomplete_line(self):
        path = self.root / "events.jsonl"
        path.write_text('{"incomplete":', encoding="utf-8")

        def emit(_):
            with TurnTrace(path).span("test"):
                pass

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(emit, range(8)))
        interrupted, *lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(interrupted, '{"incomplete":')
        events = [json.loads(line) for line in lines]
        self.assertEqual(len(events), 16)
        self.assertEqual(len({event["turn_id"] for event in events}), 8)
        self.assertEqual(sum(event["phase"] == "finished" for event in events), 8)
