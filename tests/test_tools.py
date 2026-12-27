import os
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from core.approvals import TurnApprovals, parse_approval
from core.git_tools import make_git_tools
from core.llm import ToolCall
from core.project_scope import ProjectScope
from core.tool_spec import make_tool, validate_args
from core.tools import make_curl_tool, make_file_tools


class FileToolTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.scope = ProjectScope(self.root, excluded=(self.root / "state",))
        self.tools = {tool.name: tool.fn for tool in make_file_tools(
            self.root, exclude=self.scope.excluded, project_scope=self.scope,
        )}

    def test_create_project_write_read_edit_and_grep(self):
        self.tools["create_dir"]("project", project=True)
        self.assertEqual(self.scope.path, "project")
        self.tools["Write"]("notes.md", "one\nTODO\nTODO\n")
        self.assertEqual(self.tools["Read"]("notes.md", offset=2, limit=1), "TODO\n")
        with self.assertRaises(FileExistsError):
            self.tools["Write"]("notes.md", "replacement")
        with self.assertRaises(ValueError):
            self.tools["Edit"]("notes.md", "TODO", "done")
        self.tools["Edit"]("notes.md", "TODO", "done", replace_all=True)
        self.assertEqual(self.tools["Read"]("notes.md"), "one\ndone\ndone\n")
        self.assertEqual(self.tools["grep"]("^done$"), "project/notes.md:2:done\nproject/notes.md:3:done")
        self.assertIn("project/notes.md", self.tools["list_files"]())
        self.tools["Write"]("notes.md", "replacement", overwrite=True)
        self.assertEqual(self.tools["Read"]("notes.md"), "replacement")

    def test_private_paths_are_hidden_from_reads_and_search(self):
        (self.root / ".env").write_text("private-text", encoding="utf-8")
        (self.root / "public.txt").write_text("public-text", encoding="utf-8")
        with self.assertRaises(PermissionError):
            self.tools["Read"](".env")
        self.assertNotIn(".env", self.tools["list_files"]())
        self.assertIn("public.txt:1:public-text", self.tools["grep"]("text"))
        self.assertNotIn("private-text", self.tools["grep"]("text"))

    def test_project_instructions_use_exact_case_and_regular_files(self):
        project = self.root / "project"
        project.mkdir()
        (project / "AGENTS.MD").write_text("fallback", encoding="utf-8")
        (project / "AGENTS.md").write_text("preferred", encoding="utf-8")
        self.scope.open_project("project")
        self.assertEqual(self.scope.read_instructions(), ("project/AGENTS.md", "preferred", False))
        (project / "AGENTS.md").unlink()
        self.assertEqual(self.scope.read_instructions(), ("project/AGENTS.MD", "fallback", False))

    def test_read_validates_range_and_truncates(self):
        (self.root / "long.txt").write_text("x" * 21000, encoding="utf-8")
        with self.assertRaises(ValueError):
            self.tools["Read"]("long.txt", offset=0)
        self.assertEqual(self.tools["Read"]("long.txt", offset=2), "")
        text = self.tools["Read"]("long.txt")
        self.assertTrue(text.startswith("x" * 20000))
        self.assertLess(len(text), 21000)

    def test_approval_groups_reset_on_project_change_and_exclude_network(self):
        for name in ("one", "two"):
            (self.root / name).mkdir()
        self.scope.open_project("one")
        ask = Mock(side_effect=["group", "deny", "once"])
        approval = TurnApprovals(self.scope, ask)
        read = ToolCall("read", "Read", {"path": "notes.md"})
        self.assertTrue(approval(read))
        self.assertTrue(approval(read))
        self.assertFalse(approval(ToolCall("network", "Bash", {"command": "pip list", "pypi": True})))
        self.scope.open_project("two")
        self.assertTrue(approval(read))
        self.assertEqual(ask.call_count, 3)
        self.assertIsNone(ask.call_args_list[1].args[1])
        for answer, expected in (("y", "once"), ("да", "once"), ("a", "group"), ("", "deny")):
            with self.subTest(answer=answer):
                self.assertEqual(parse_approval(answer), expected)


class ToolContractTests(unittest.TestCase):
    def test_schema_required_fields_and_validation(self):
        def count(path: str, limit: int = 20) -> str:
            return path * limit

        tool = make_tool(count, "Count", params={"path": "Input path"})
        schema = tool.schema()["parameters"]
        self.assertEqual(schema["required"], ["path", "reason"])
        self.assertEqual(schema["properties"]["limit"]["type"], "integer")
        validate_args(tool, {"path": "a", "limit": 1})
        for invalid in ({}, {"path": "a", "limit": True}, {"path": "a", "extra": 0}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_args(tool, invalid)

    def test_curl_parses_redirect_and_propagates_process_error(self):
        curl = make_curl_tool().fn
        process = subprocess.CompletedProcess([], 0, b"body\n302\thttps://example.invalid/next", b"")
        with patch("core.tools.subprocess.run", return_value=process) as run:
            self.assertIn("HTTP 302", curl("https://example.invalid/"))
            self.assertIn("https://example.invalid/next", curl("https://example.invalid/"))
            self.assertEqual(run.call_args.args[0][-2:], ["--", "https://example.invalid/"])
            with self.assertRaises(ValueError):
                curl("file:///tmp/test")
        failure = subprocess.CompletedProcess([], 22, b"", b"mock HTTP failure")
        with patch("core.tools.subprocess.run", return_value=failure), self.assertRaisesRegex(RuntimeError, "mock HTTP"):
            curl("https://example.invalid/")


@unittest.skipUnless(shutil.which("git"), "Git is required for repository integration tests")
class GitToolTests(unittest.TestCase):
    def test_status_diff_log_and_old_version_scope(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            (repo / "app").mkdir()
            (repo / "app" / "health.py").write_text("old\n", encoding="utf-8")
            (repo / "sibling.txt").write_text("sibling\n", encoding="utf-8")

            def git(*args):
                subprocess.run(
                    ["git", "-c", "user.name=Harness Test", "-c", "user.email=harness@example.invalid",
                     "-c", "commit.gpgsign=false", *args],
                    cwd=repo, check=True, capture_output=True,
                    env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
                )

            git("init", "--quiet")
            git("add", "app/health.py", "sibling.txt")
            git("commit", "--quiet", "-m", "Original version")
            (repo / "app" / "health.py").write_text("new\n", encoding="utf-8")
            (repo / "sibling.txt").write_text("changed sibling\n", encoding="utf-8")
            scope = ProjectScope(root, excluded=())
            scope.open_project("repo/app")
            tools = {tool.name: tool.fn for tool in make_git_tools(scope)}
            status = tools["GitStatus"]()
            self.assertIn("app/health.py", status)
            self.assertNotIn("sibling.txt", status)
            self.assertIn("+new", tools["GitDiff"]())
            self.assertIn("Original version", tools["GitLog"]())
            self.assertEqual(tools["GitShow"]("health.py"), "old\n")
            with self.assertRaises(PermissionError):
                tools["GitShow"]("../sibling.txt")
