from __future__ import annotations

import os
import json
import time
import signal
import subprocess
from pathlib import Path
from socket import socket
from types import FrameType
from typing import TYPE_CHECKING
from collections.abc import Callable
from urllib.request import ProxyHandler, build_opener

if TYPE_CHECKING:
    from websockify.websocketproxy import WebSocketProxy

from fetchForeignFlowAndNonRegularData.configuration import IDX_DEBUG_ADDRESS


def _remove_singleton_files(profile: Path) -> None:
    """
    (Internal Helper) Remove Chromium coordination files from an owned profile.

    The caller must hold the profile ownership lock before removing references
    to processes and sockets from the previous container.

    Args:
        profile (Path): Chromium profile directory protected by the lock.

    Returns:
        None: Removes coordination files that exist.
    """
    for name in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
        path = profile / name
        if path.is_symlink() or path.is_file():
            path.unlink()
            print(f"Removed stale Chromium coordination file: {name}", flush=True)


def _wait_for_desktop(
    supervisor: subprocess.Popen[bytes],
    cancelled: Callable[[], bool],
    timeout: float = 30,
) -> None:
    """
    (Internal Helper) Wait for Xvfb, noVNC, and Chromium's debug endpoint.

    Args:
        supervisor (subprocess.Popen[bytes]): Supervisor process to monitor.
        cancelled (Callable[[], bool]): Callback that reports a shutdown request.
        timeout (float): Maximum readiness polling time in seconds.

    Returns:
        None: Returns once all desktop readiness checks pass.
    """
    deadline = time.monotonic() + timeout
    opener = build_opener(ProxyHandler({}))

    while time.monotonic() < deadline:
        if cancelled():
            raise InterruptedError("Desktop startup interrupted")

        if supervisor.poll() is not None:
            raise RuntimeError("IDX desktop Supervisor exited before the worker could start.")

        try:
            with opener.open("http://127.0.0.1:7900/vnc.html", timeout=1):
                pass

            with opener.open(f"http://{IDX_DEBUG_ADDRESS}/json/version", timeout=1) as response:
                metadata = json.load(response)

            if (
                Path("/tmp/.X11-unix/X99").exists()
                and isinstance(metadata, dict)
                and metadata.get("webSocketDebuggerUrl")
            ):
                return
        except (OSError, ValueError):
            pass

        time.sleep(0.2)

    raise RuntimeError(
        "IDX desktop did not start within 30 seconds. Inspect the Xvfb/Chromium "
        "logs above; the requested pipeline command was not started."
    )


def _stop_process(process: subprocess.Popen[bytes] | None, *, group: bool = False) -> None:
    """
    (Internal Helper) Terminate a live process or process group.

    Sends SIGTERM first and escalates to SIGKILL if the process times out.

    Args:
        process (subprocess.Popen[bytes] | None): Child process to stop, if present.
        group (bool): Whether to signal the child's entire process group.

    Returns:
        None: Returns after cleanup or when the child has already exited.
    """
    if process is None or process.poll() is not None:
        return

    try:
        if group:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()

        process.wait(timeout=30)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        try:
            if group:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass

        process.wait(timeout=5)


def _wait_for_display() -> None:
    """
    (Internal Helper) Wait up to 30 seconds for the Xvfb socket.

    Args:
        None. Xvfb uses the socket for display :99.

    Returns:
        None: Returns when the display socket exists.
    """
    deadline = time.monotonic() + 30

    while not Path("/tmp/.X11-unix/X99").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("The IDX virtual display did not start within 30 seconds.")

        time.sleep(0.2)


class _ContainerSignals:
    """Track shutdown and forward stop signals to Supervisor and the worker group."""

    def __init__(self, supervisor: subprocess.Popen[bytes]) -> None:
        """
        (Internal Helper) Initialize signal tracking before the worker starts.

        Args:
            supervisor (subprocess.Popen[bytes]): Supervisor process to signal.

        Returns:
            None: Initializes process references and the shutdown exit code.
        """
        self.supervisor = supervisor
        self.worker: subprocess.Popen[bytes] | None = None
        self.exit_code: int | None = None

    def _interrupted(self) -> bool:
        """
        (Internal Helper) Report whether the container received a stop signal.

        Args:
            None.

        Returns:
            bool: True if a signal handler recorded a shutdown exit code.
        """
        return self.exit_code is not None

    def _forward(self, signum: int, _frame: FrameType | None) -> None:
        """
        (Internal Helper) Record the exit status and forward a stop signal.

        Args:
            signum (int): Signal number to forward to the active processes.
            _frame (FrameType | None): Python frame supplied by the signal handler.

        Returns:
            None: Records the exit code and signals Supervisor and the worker group.
        """
        self.exit_code = 128 + signum

        if self.worker is not None and self.worker.poll() is None:
            try:
                os.killpg(self.worker.pid, signum)
            except ProcessLookupError:
                pass

        if self.supervisor.poll() is None:
            self.supervisor.send_signal(signum)


class _VncSignals:
    """Track shutdown requests and forward signals to x11vnc."""

    def __init__(self, child: subprocess.Popen[bytes]) -> None:
        """
        (Internal Helper) Track x11vnc before installing the signal handler.

        Args:
            child (subprocess.Popen[bytes]): Running x11vnc process.

        Returns:
            None: Initializes the child reference and requested signal.
        """
        self.child = child
        self.requested_signal: int | None = None

    def _forward(self, signum: int, _frame: FrameType | None) -> None:
        """
        (Internal Helper) Record the requested signal and forward it to x11vnc.

        Args:
            signum (int): Signal number to forward if x11vnc is running.
            _frame (FrameType | None): Python frame supplied by the signal handler.

        Returns:
            None: Records the requested signal and forwards it to the active child.
        """
        self.requested_signal = signum

        if self.child.poll() is None:
            try:
                self.child.send_signal(signum)
            except ProcessLookupError:
                pass


def _novnc_proxy_class() -> type[WebSocketProxy]:
    """
    (Internal Helper) Load the websockify proxy for the noVNC service.

    Args:
        None.

    Returns:
        type[WebSocketProxy]: Proxy subclass that handles requested shutdown
            in connection workers.
    """
    from websockify.websocketproxy import WebSocketProxy

    class ShutdownAwareProxy(WebSocketProxy):
        def top_new_client(self, startsock: socket, address: tuple[str, int]) -> None:
            """
            (Internal Helper) Handle a connection and catch normal shutdown.

            Args:
                startsock (socket): Client socket accepted by websockify.
                address (tuple[str, int]): Client IP address and port.

            Returns:
                None: Returns after handling the connection or a requested
                    shutdown.
            """
            try:
                return super().top_new_client(startsock, address)
            except self.Terminate:
                if not self.terminating:
                    raise

    return ShutdownAwareProxy
