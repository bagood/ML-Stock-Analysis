"""Container ownership and shutdown checks without starting Docker."""

import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch


from fetchForeignFlowAndNonRegularData.novnc_initialization import helper, main as entrypoint


class ContainerOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.profile = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, {"IDX_PROFILE_DIR": str(self.profile)}))
        self.stack.enter_context(patch.object(entrypoint.sys, "argv", ["main.py", "container", "supervisord", "-c", "/opt/idx/supervisord.conf"]))
        self.child = Mock()
        self.child.wait.return_value = 0
        self.child.poll.return_value = None
        self.launch = self.stack.enter_context(patch.object(entrypoint.subprocess, "Popen", return_value=self.child))
        self.signals = self.stack.enter_context(patch.object(entrypoint.signal, "signal"))
        (self.profile / "SingletonLock").symlink_to("old-container-123")
        (self.profile / "Preferences").write_text("retained browser state")

    def test_competing_container_cannot_launch_or_delete_live_lock_files(self):
        with (self.profile / ".container.lock").open("a") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(SystemExit, "already owned"):
                entrypoint.main(entrypoint.sys.argv[1:])
        self.launch.assert_not_called()
        self.assertTrue((self.profile / "SingletonLock").is_symlink())

    def test_owned_startup_cleans_singletons_keeps_profile_and_releases_ownership(self):
        with self.assertRaises(SystemExit) as result:
            entrypoint.main(entrypoint.sys.argv[1:])
        self.assertEqual(result.exception.code, 0)
        self.assertFalse(os.path.lexists(self.profile / "SingletonLock"))
        self.assertEqual((self.profile / "Preferences").read_text(), "retained browser state")
        self.launch.assert_called_once_with(["supervisord", "-c", "/opt/idx/supervisord.conf"])
        with (self.profile / ".container.lock").open("a") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_signals_reach_supervisor_and_terminated_child_status_is_preserved(self):
        self.child.wait.return_value = -signal.SIGTERM
        with self.assertRaises(SystemExit) as result:
            entrypoint.main(entrypoint.sys.argv[1:])
        self.assertEqual(result.exception.code, 128 + signal.SIGTERM)
        handlers = {call.args[0]: call.args[1] for call in self.signals.call_args_list}
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        self.child.send_signal.assert_called_once_with(signal.SIGTERM)


    def one_off(self, exit_code=0):
        self.stack.enter_context(patch.object(entrypoint.sys, "argv", [
            "main.py", "container", "python3", "-m", "entrypoints.daily_forecasts", "--with_docker", "--start_step", "1",
        ]))
        self.supervisor = Mock()
        self.supervisor.poll.return_value = None
        self.supervisor.wait.return_value = 0
        self.child.poll.return_value = exit_code
        self.child.wait.return_value = exit_code
        self.launch.side_effect = [self.supervisor, self.child]
        return self.stack.enter_context(patch.object(entrypoint, "_wait_for_desktop"))

    def test_one_off_command_starts_only_after_desktop_and_preserves_exit_status(self):
        desktop = self.one_off(exit_code=7)
        def ready(supervisor, cancelled):
            self.assertIs(supervisor, self.supervisor)
            self.assertFalse(cancelled())
            self.assertEqual(self.launch.call_count, 1)
        desktop.side_effect = ready
        with self.assertRaises(SystemExit) as result:
            entrypoint.main(entrypoint.sys.argv[1:])
        self.assertEqual(result.exception.code, 7)
        self.assertEqual(self.launch.call_args_list[0].args[0], entrypoint.SUPERVISOR_COMMAND)
        self.assertEqual(self.launch.call_args_list[1].args[0], [
            "python3", "-m", "entrypoints.daily_forecasts", "--with_docker", "--start_step", "1",
        ])
        self.assertTrue(self.launch.call_args_list[1].kwargs["start_new_session"])
        self.supervisor.terminate.assert_called_once()
        self.supervisor.wait.assert_called_once_with(timeout=30)

    def test_one_off_startup_failure_never_launches_pipeline(self):
        desktop = self.one_off()
        desktop.side_effect = RuntimeError("No X server")
        with self.assertRaises(SystemExit) as result:
            entrypoint.main(entrypoint.sys.argv[1:])
        self.assertEqual(result.exception.code, 1)
        self.assertEqual(self.launch.call_count, 1)
        self.supervisor.terminate.assert_called_once()

    def test_one_off_spawn_failure_stops_desktop(self):
        self.one_off()
        self.launch.side_effect = [self.supervisor, FileNotFoundError("python command missing")]
        with self.assertRaises(SystemExit) as result:
            entrypoint.main(entrypoint.sys.argv[1:])
        self.assertEqual(result.exception.code, 1)
        self.supervisor.terminate.assert_called_once()

    def test_one_off_signal_reaches_pipeline_process_group_and_returns_143(self):
        self.one_off()
        self.child.pid = 12345
        self.child.poll.return_value = None
        def interrupted_wait(**kwargs):
            if not kwargs:
                handlers = {call.args[0]: call.args[1] for call in self.signals.call_args_list}
                handlers[signal.SIGTERM](signal.SIGTERM, None)
            return -signal.SIGTERM
        self.child.wait.side_effect = interrupted_wait
        with patch.object(entrypoint.os, "killpg") as killpg, self.assertRaises(SystemExit) as result:
            entrypoint.main(entrypoint.sys.argv[1:])
        self.assertEqual(result.exception.code, 143)
        killpg.assert_any_call(12345, signal.SIGTERM)
        self.supervisor.send_signal.assert_called_once_with(signal.SIGTERM)


class DesktopReadinessTests(unittest.TestCase):
    def test_wait_retries_connection_errors_before_accepting_running_desktop(self):
        supervisor = Mock()
        supervisor.poll.return_value = None
        opener = Mock()
        opener.open.side_effect = [
            OSError("not started yet"), contextlib.nullcontext(None),
            contextlib.nullcontext(io.BytesIO(json.dumps({"webSocketDebuggerUrl": "ws://local"}).encode())),
        ]
        with patch.object(helper, "build_opener", return_value=opener), \
             patch.object(helper.Path, "exists", return_value=True), \
             patch.object(helper.time, "sleep") as sleep:
            helper._wait_for_desktop(supervisor, lambda: False)
        sleep.assert_called_once_with(0.2)

    def test_wait_stops_if_supervisor_exits(self):
        supervisor = Mock()
        supervisor.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "Supervisor exited"):
            helper._wait_for_desktop(supervisor, lambda: False)

    def test_wait_cancellation_prevents_worker_start(self):
        with self.assertRaises(InterruptedError):
            helper._wait_for_desktop(Mock(), lambda: True)

    def test_wait_timeout_is_bounded_and_reports_desktop_failure(self):
        with patch.object(helper.time, "monotonic", side_effect=[0, 1]):
            with self.assertRaisesRegex(RuntimeError, "desktop did not start"):
                helper._wait_for_desktop(Mock(), lambda: False, timeout=1)

    def test_shutdown_escalates_when_supervisor_does_not_stop(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("supervisord", 30), -9]
        helper._stop_process(process)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual([call.kwargs["timeout"] for call in process.wait.call_args_list], [30, 5])


if __name__ == "__main__":
    unittest.main()
