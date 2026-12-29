"""Dashboard benchmark lifecycle without a GPU or user history."""

import queue
import tempfile
import threading
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from glimmer import bench_center as bc
from glimmer.local_api import LocalServer
from glimmer.quality_cases import cases


class CenterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        rt = self.rt = Mock(
            engine=object(),
            model=self.store / "test",
            last_unload_reason=None,
            requests=["keep"],
            active_since=None,
            benchmarking=False,
        )
        rt.unload.side_effect = lambda **kw: (
            setattr(rt, "engine", None),
            rt.requests.clear(),
        )
        rt.load.side_effect = lambda: setattr(rt, "engine", object())
        self.board = Mock(runtime=rt, stop=threading.Event())
        self.board.telemetry.gpu = {"temp_c": 50}
        self.center = bc.Center(self.board, self.store)
        self.center.available = lambda: None
        self.center.owner = SimpleNamespace(
            runtime=rt,
            queue_lock=threading.Lock(),
            closing=False,
            pending=queue.Queue(),
        )

    def start(self):
        status, result = self.center.start("quick")
        self.assertEqual(status, 202)
        self.assertTrue(self.rt.benchmarking)
        return result["id"]

    def test_reservation(self):
        c = self.center
        self.assertEqual(c.start([])[0], 400)
        c.owner.pending.put(1)
        self.assertEqual(c.start("quick")[0], 409)
        c.owner.pending.get()
        ident = self.start()
        self.assertEqual(c.start("quick")[0], 409)
        self.assertEqual(c.cancel("stale")[0], 409)
        with self.assertRaises(CancelledError):
            LocalServer.submit_chat(c.owner, None, None)
        self.assertEqual(
            bc.Center(self.board, self.store).records()[0]["phase"], "interrupted"
        )
        self.assertEqual(c.cancel(ident)[0], 202)
        c.run()
        self.rt.unload.assert_not_called()
        self.assertFalse(self.rt.benchmarking)
        self.assertEqual(c.records()[0]["phase"], "cancelled")
        with self.assertRaises(ValueError):
            c.detail(ident)

    def test_cancel_restores_and_keeps_history(self):
        c = self.center
        ident = self.start()

        def execute(args, progress):
            case = next(cases("quick"))
            progress("running", "qalt", case)
            progress(
                "completed",
                "qalt",
                case,
                {
                    "prompt": 20,
                    "first_s": 0.1,
                    "end_s": 0.5,
                    "generated": 8,
                    "stop": False,
                },
            )
            self.assertEqual(c.status()["job"]["done"], 1)
            self.assertEqual(c.status()["job"]["scores"]["qalt"]["passed"], 0)
            self.assertEqual(c.cancel(ident)[0], 202)
            progress("running", "qalt", case)

        with patch.object(bc.quality500, "run", execute):
            c.run()
        self.assertEqual(c.job["phase"], "cancelled")
        self.assertTrue(c.job["restored"])
        self.rt.load.assert_called_once()
        self.assertEqual(self.rt.requests, ["keep"])
        self.assertFalse(self.rt.benchmarking)

    def test_standby_and_durable_result(self):
        c = self.center
        self.rt.engine = None
        ident = self.start()
        data = {
            "versions": {"qalt": "test"},
            "scores": {"qalt": {"overall": {"n": 50}}},
        }
        bc.write(self.store / ident / "details.json", data)
        with (
            patch.object(bc.quality500, "run"),
            patch.object(bc.quality_report, "report", return_value=data),
        ):
            c.run()
        self.rt.load.assert_not_called()
        self.assertTrue(c.job["restored"])
        self.assertIsNone(self.rt.engine)
        result = bc.Center(self.board, self.store).detail(ident)
        self.assertEqual(result["run"]["phase"], "complete")
        self.assertEqual(result["run"]["scores"]["qalt"]["n"], 50)

    def test_run_failure(self):
        self.start()
        with (
            patch.object(bc.quality500, "run", side_effect=RuntimeError),
            patch.object(bc.traceback, "print_exc"),
        ):
            self.center.run()
        self.assertEqual(self.center.job["phase"], "failed")
        self.assertTrue(self.center.job["restored"])
        self.assertFalse(self.rt.benchmarking)
        self.rt.load.assert_called_once()
