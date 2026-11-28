"""Expected desktop shutdown stays quiet; unexpected errors keep their status."""

import os
import signal
import unittest
from unittest.mock import Mock, patch


from fetchForeignFlowAndNonRegularData.novnc_initialization import helper, main


try:
    from websockify.websocketproxy import WebSocketProxy
except ModuleNotFoundError as exc:
    if exc.name != "websockify":
        raise
    WebSocketProxy = None


class VncShutdownTests(unittest.TestCase):
    def run_service(self, status, stop_signal=None):
        child = Mock()
        child.poll.return_value = None
        handlers = {}
        def register(signum, handler):
            handlers[signum] = handler
        def wait():
            if stop_signal:
                handlers[stop_signal](stop_signal, None)
            child.poll.return_value = status
            return status
        child.wait.side_effect = wait
        with patch.dict(os.environ, {"DISPLAY": ":99"}), \
             patch.object(main.subprocess, "Popen", return_value=child), \
             patch.object(main.signal, "signal", side_effect=register):
            result = main.main(["vnc"])
        if stop_signal:
            child.send_signal.assert_called_once_with(stop_signal)
        return result

    def test_requested_sigterm_with_x11vnc_status_two_exits_zero(self):
        self.assertEqual(self.run_service(2, signal.SIGTERM), 0)

    def test_requested_sigint_with_signal_exit_exits_zero(self):
        self.assertEqual(self.run_service(-signal.SIGINT, signal.SIGINT), 0)

    def test_unrequested_status_two_remains_failure(self):
        self.assertEqual(self.run_service(2), 2)

    def test_unrelated_failure_during_shutdown_remains_failure(self):
        self.assertEqual(self.run_service(1, signal.SIGTERM), 1)

    def test_unrequested_crash_preserves_signal_status(self):
        self.assertEqual(self.run_service(-signal.SIGSEGV), 128 + signal.SIGSEGV)


@unittest.skipIf(WebSocketProxy is None, "Run in the IDX image to test its Debian websockify package")
class NoVncShutdownTests(unittest.TestCase):
    def proxy(self, terminating):
        proxy = object.__new__(helper._novnc_proxy_class())
        proxy.terminating = terminating
        return proxy

    def test_requested_worker_termination_does_not_escape(self):
        proxy = self.proxy(True)
        with patch.object(WebSocketProxy, "top_new_client", side_effect=proxy.Terminate()):
            proxy.top_new_client(None, None)

    def test_unrequested_termination_is_not_hidden(self):
        proxy = self.proxy(False)
        with patch.object(WebSocketProxy, "top_new_client", side_effect=proxy.Terminate()):
            with self.assertRaises(proxy.Terminate):
                proxy.top_new_client(None, None)

    def test_unrelated_worker_exception_is_not_hidden(self):
        proxy = self.proxy(True)
        with patch.object(WebSocketProxy, "top_new_client", side_effect=RuntimeError("real failure")):
            with self.assertRaisesRegex(RuntimeError, "real failure"):
                proxy.top_new_client(None, None)


if __name__ == "__main__":
    unittest.main()
