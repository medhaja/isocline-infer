"""Host-only tests for diagnostic breadcrumbs and repeatable smoke trials."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import Mock, patch

from benchmarks import smoke_v2_launcher as smoke
import run_isocline_infer_v2 as launcher
from isocline_infer.startup_trace import ENV, startup_event


class TestStartupDiagnostics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def test_disabled_trace_silent(self):
        output = io.StringIO()
        with patch.dict(os.environ, {ENV: "0"}), contextlib.redirect_stdout(output):
            startup_event("stream.packed.begin", tensor="test", shape=[4, 64])
        self.assertEqual(output.getvalue(), "")

    def test_enabled_trace_json(self):
        output = io.StringIO()
        with patch.dict(os.environ, {ENV: "1"}), contextlib.redirect_stdout(output):
            startup_event("stream.packed.begin", tensor="test", shape=[4, 64])
        line = output.getvalue()
        self.assertTrue(line.startswith("ISOCLINE_STARTUP "))
        data = json.loads(line.split(" ", 1)[1])
        self.assertEqual(data["stage"], "stream.packed.begin")
        self.assertEqual(data["tensor"], "test")
        self.assertEqual(data["shape"], [4, 64])
        self.assertGreaterEqual(data["elapsed_s"], 0)

    def test_windows_signed_exit(self):
        e = smoke.ServerExited(-1073741819, "startup", self.folder/"x.log")
        self.assertEqual(e.hex_code, "0xC0000005")
        self.assertEqual(e.stage, "startup")
        self.assertIn("0xC0000005", str(e))

    def test_windows_unsigned_exit(self):
        e = smoke.ServerExited(3221225477, "startup", self.folder/"x.log")
        self.assertEqual(e.hex_code, "0xC0000005")

    def test_failed_child_records_code_and_opt_in(self):
        proc = Mock()
        proc.poll.return_value = 3221225477
        with patch.object(smoke, "idle_port", return_value=True), \
                patch.object(smoke.subprocess, "Popen", return_value=proc) as launch:
            with self.assertRaises(smoke.ServerExited) as error:
                smoke.one("large-int4", 8010, self.folder, 10, trace=True)
        self.assertEqual(error.exception.code, 3221225477)
        self.assertEqual(error.exception.stage, "startup")
        cmd = launch.call_args.args[0]
        self.assertIn("faulthandler", cmd)
        self.assertIn("--startup-trace", cmd)
        proc.terminate.assert_not_called()

    def test_occupied_port_preserves_server(self):
        with patch.object(smoke, "idle_port", return_value=False), \
                patch.object(smoke.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "Port occupied"):
                smoke.one("large-int4", 8010, self.folder, 10)
        launch.assert_not_called()

    def test_repeats_keep_every_failure(self):
        result = {"profile": "large-int4", "passed": True}
        crash = smoke.ServerExited(3221225477, "startup", self.folder/"crash.log")
        with patch.object(smoke, "one", side_effect=[crash, result.copy(), result.copy()]) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                report = smoke.run_trials(["large-int4"], 8010, self.folder, 10,
                                          repeats=3, trace=True, keep_going=True, pause=0)
        self.assertEqual([r["passed"] for r in report], [False, True, True])
        self.assertEqual([r["trial"] for r in report], [1, 2, 3])
        self.assertEqual(report[0]["exit_code_hex"], "0xC0000005")
        self.assertEqual(run.call_count, 3)
        self.assertEqual(json.loads((self.folder/"summary.json").read_text()), report)
        self.assertEqual({r["log"] for r in report},
                         {f"trial_{i:02d}/large-int4.log" for i in range(1, 4)})

    def test_last_complete_startup_event(self):
        log = self.folder/"large-int4.log"
        log.write_text('noise\nISOCLINE_STARTUP {"stage":"stream.dispatch.end"}\n'
                       'ISOCLINE_STARTUP {"stage":"stream.packed.begin","tensor":"q_proj"}\n'
                       'ISOCLINE_STARTUP {"stage":', encoding="utf-8")
        self.assertEqual(smoke.last_startup_event(log),
                         {"stage":"stream.packed.begin","tensor":"q_proj"})

    def test_launcher_trace_opt_in(self):
        for args, enabled in [([],False),(["--startup-trace"],True)]:
            with self.subTest(enabled=enabled):
                plan_result={"environment": {}}
                with patch.object(sys,"argv",["launcher",*args]), \
                     patch.object(launcher,"plan",return_value=plan_result), \
                     patch.object(launcher,"serve") as serve, \
                     contextlib.redirect_stdout(io.StringIO()):
                    launcher.main()
                serve.assert_called_once_with(plan_result)
                self.assertEqual(plan_result["environment"].get(ENV),
                                 "1" if enabled else None)

    def test_default_fail_fast(self):
        with patch.object(smoke, "one", side_effect=RuntimeError("failure")) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                report = smoke.run_trials(["large-int4","small-fp16"], 8010, self.folder, 10, pause=0)
        self.assertEqual(len(report), 1)
        self.assertFalse(report[0]["passed"])
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
