import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_e8_serving_short.sh"


@unittest.skipUnless(
    os.name == "posix" and shutil.which("bash") and shutil.which("timeout"),
    "requires Bash and GNU timeout on a POSIX host",
)
class ShortServingScriptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="e8-short-script-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runner = self.root / "mock runner.py"
        self.artifacts = self.root / "artifacts"
        self.write_runner()

    def write_runner(self, exit_code=0, sleep_seconds=0):
        self.runner.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys, time\n"
            "with pathlib.Path(__file__).with_suffix('.calls').open('a') as output:\n"
            "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"time.sleep({sleep_seconds})\n"
            "print('MOCK RUNNER ' + json.dumps(sys.argv[1:]))\n"
            f"raise SystemExit({exit_code})\n"
        )
        self.runner.chmod(0o755)

    def invoke(self, cores=28, *options):
        return subprocess.run(
            [
                "bash",
                str(SCRIPT),
                str(self.runner),
                str(cores),
                str(self.artifacts),
                *options,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def calls(self):
        path = self.runner.with_suffix(".calls")
        return (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )

    def assert_bounded(self, calls):
        for arguments in calls:
            batch, context, splits, cores = map(int, arguments[:4])
            self.assertLessEqual((context + 63) // 64, 4)
            self.assertGreaterEqual(context, 0)
            self.assertLessEqual(splits, max(1, cores // (batch * 4)))
            self.assertIn(cores, (28, 32))

    def test_default_is_one_nontrivial_eager_case_with_900s_watchdog(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls(), [["1", "2", "2", "28"]])
        command = shlex.split(next(self.artifacts.rglob("command.txt")).read_text())
        self.assertEqual(
            command[:4], ["timeout", "--signal=TERM", "--kill-after=5s", "900s"]
        )
        self.assertEqual(command[4], str(self.runner))
        self.assertEqual(next(self.artifacts.rglob("exit_code.txt")).read_text(), "0\n")

    def test_matrix_28_uses_measured_batch_four_attention(self):
        result = self.invoke(28, "--matrix")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls(), [["1", "2", "2", "28"], ["4", "2", "1", "28"]])
        self.assert_bounded(self.calls())

    def test_matrix_32_preserves_passing_one_token_batch_four_reference(self):
        result = self.invoke(32, "--matrix")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls(), [["1", "2", "2", "32"], ["4", "1", "2", "32"]])
        self.assert_bounded(self.calls())

    def test_edges_are_eager_and_graph_is_explicit(self):
        result = self.invoke(28, "--edge")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.calls(), [["1", "0", "2", "28"], ["1", "1", "2", "28", "invalid"]]
        )
        self.assert_bounded(self.calls())
        self.assertFalse(
            any("graph" in value for call in self.calls() for value in call)
        )

    def test_graph_mode_selects_only_the_requested_graph_probe(self):
        result = self.invoke(28, "--graph")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls(), [["1", "1", "2", "28", "graph"]])
        self.assert_bounded(self.calls())

    def test_cli_watchdog_override_and_unique_artifact_runs(self):
        for _ in range(2):
            result = self.invoke(32, "--timeout", "7")
            self.assertEqual(result.returncode, 0, result.stderr)
        commands = list(self.artifacts.rglob("command.txt"))
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertEqual(shlex.split(command.read_text())[3], "7s")

    def test_invalid_cli_never_invokes_runner(self):
        for cores, options in (
            (27, ()),
            (33, ()),
            (28, ("--unknown",)),
            (28, ("--matrix", "--graph")),
            (28, ("--edge", "--smoke")),
            (28, ("--timeout",)),
            (28, ("--timeout", "0")),
            (28, ("--timeout", "901")),
            (28, ("--timeout", "999999999999999999999999999")),
            (28, ("--timeout", "x")),
        ):
            with self.subTest(cores=cores, options=options):
                result = self.invoke(cores, *options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(self.calls(), [])

    def test_failure_retains_exit_code_and_stops_before_second_matrix_case(self):
        self.write_runner(exit_code=23)
        result = self.invoke(28, "--matrix")
        self.assertEqual(result.returncode, 23)
        self.assertEqual(self.calls(), [["1", "2", "2", "28"]])
        self.assertEqual(
            next(self.artifacts.rglob("exit_code.txt")).read_text(), "23\n"
        )
        self.assertIn(
            "MOCK RUNNER", next(self.artifacts.rglob("stdout.log")).read_text()
        )

    def test_watchdog_really_bounds_a_slow_mock(self):
        self.write_runner(sleep_seconds=3)
        result = self.invoke(28, "--timeout", "1")
        self.assertEqual(result.returncode, 124)
        self.assertEqual(len(self.calls()), 1)
        self.assertEqual(
            next(self.artifacts.rglob("exit_code.txt")).read_text(), "124\n"
        )

    def test_help_requires_no_runner(self):
        result = subprocess.run(
            ["bash", str(SCRIPT), "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("No graph runs occur without --graph", result.stdout)


if __name__ == "__main__":
    unittest.main()
