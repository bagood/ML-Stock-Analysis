"""Start the IDX container or one of its supervised desktop services."""

from __future__ import annotations

import os
import sys
import fcntl
import signal
import logging
import subprocess
from pathlib import Path
from typing import NoReturn

from fetchForeignFlowAndNonRegularData.configuration import IDX_DEBUG_ADDRESS, IDX_URL
from .helper import (
    _ContainerSignals,
    _VncSignals,
    _novnc_proxy_class,
    _remove_singleton_files,
    _stop_process,
    _wait_for_desktop,
    _wait_for_display,
)


SUPERVISOR_COMMAND: list[str] = ["supervisord", "-c", "/opt/idx/supervisord.conf"]


def run_container(command: list[str]) -> NoReturn:
    """
    Own the profile and run Supervisor or a one-off command.

    A one-off command starts after the supervised desktop is ready and returns
    its exit status to Docker.

    Args:
        command (list[str]): Executable and arguments. An empty list starts the
            default Supervisor command.

    Returns:
        NoReturn: Exits with the command's status or a startup failure status.
    """
    command = command or SUPERVISOR_COMMAND
    persistent = Path(command[0]).name == "supervisord"
    profile = Path(os.environ["IDX_PROFILE_DIR"])
    profile.mkdir(parents=True, exist_ok=True)

    with (profile / ".container.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(
                "IDX profile is already owned by another container. Use "
                "docker compose exec pipeline-service <command> to reuse it, "
                "or stop its owner before starting a one-off container."
            )

        _remove_singleton_files(profile)
        supervisor: subprocess.Popen[bytes] | None = None
        shutdown: _ContainerSignals | None = None
        result = 1

        try:
            supervisor = subprocess.Popen(command if persistent else SUPERVISOR_COMMAND)
            shutdown = _ContainerSignals(supervisor)
            signal.signal(signal.SIGTERM, shutdown._forward)
            signal.signal(signal.SIGINT, shutdown._forward)

            if persistent:
                result = supervisor.wait()
            else:
                _wait_for_desktop(supervisor, shutdown._interrupted)

                if not shutdown._interrupted():
                    print("IDX desktop ready; starting the requested command.", flush=True)
                    print(
                        "For verification with compose run, publish the desktop using --service-ports.",
                        flush=True,
                    )
                    shutdown.worker = subprocess.Popen(command, start_new_session=True)
                    result = shutdown.worker.wait()
        except InterruptedError:
            if shutdown is None or not shutdown._interrupted():
                raise
        except (OSError, RuntimeError) as exc:
            print(f"IDX container startup failed: {exc}", file=sys.stderr, flush=True)
        finally:
            try:
                _stop_process(shutdown.worker if shutdown is not None else None, group=True)
            finally:
                _stop_process(supervisor)

        if shutdown is not None and shutdown.exit_code is not None:
            sys.exit(shutdown.exit_code)

        sys.exit(result if result >= 0 else 128 - result)


def run_browser() -> NoReturn:
    """
    Open the IDX Stock Summary in Chromium on the virtual display.

    Args:
        None. Chromium settings come from environment variables.

    Returns:
        NoReturn: Replaces the current process with Chromium on success.
    """
    _wait_for_display()

    binary = os.environ["CHROME_BINARY"]
    host, port = IDX_DEBUG_ADDRESS.split(":")
    arguments = [
        binary,
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={os.environ['IDX_PROFILE_DIR']}",
        f"--remote-debugging-port={port}",
        f"--remote-debugging-address={host}",
        "--window-size=1920,1080",
    ]

    if os.environ.get("CHROME_DISABLE_SANDBOX") == "1":
        arguments.append("--no-sandbox")

    arguments.append(IDX_URL)
    print("IDX Chrome desktop: http://127.0.0.1:7900/vnc.html", flush=True)
    os.execv(binary, arguments)


def run_vnc() -> int:
    """
    Run x11vnc and preserve its exit status.

    x11vnc can exit with status 2 after cleaning up its display resources.
    Treat that status as successful only after this process receives a stop signal.

    Args:
        None. The display is read from the DISPLAY environment variable.

    Returns:
        int: The x11vnc exit status, with a normal requested shutdown reported
            as 0 and a signal exit reported as 128 plus the signal number.
    """
    child = subprocess.Popen([
        "x11vnc",
        "-display", os.environ["DISPLAY"],
        "-forever",
        "-shared",
        "-nopw",
        "-localhost",
        "-rfbport", "5900",
    ])
    shutdown = _VncSignals(child)
    previous = {
        signum: signal.signal(signum, shutdown._forward)
        for signum in (signal.SIGTERM, signal.SIGINT)
    }

    try:
        result = child.wait()
    finally:
        try:
            if child.poll() is None:
                child.terminate()

                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    if shutdown.requested_signal is not None and result in (0, 2, -shutdown.requested_signal):
        return 0

    return result if result >= 0 else 128 - result


def run_novnc() -> None:
    """
    Serve noVNC and suppress the expected exception during requested shutdown.

    Args:
        None. The proxy listens on port 7900 and forwards to local x11vnc.

    Returns:
        None: Returns when the proxy stops normally.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    proxy_class = _novnc_proxy_class()
    proxy = proxy_class(
        listen_host="0.0.0.0",
        listen_port=7900,
        target_host="127.0.0.1",
        target_port=5900,
        web="/usr/share/novnc",
    )

    try:
        proxy.start_server()
    except proxy.Terminate:
        if not proxy.terminating:
            raise


def main(arguments: list[str]) -> int:
    """
    Dispatch the container entrypoint or a desktop service started by Supervisor.

    Args:
        arguments (list[str]): The mode (container, browser, vnc, or novnc).
            In container mode, remaining arguments specify the command to run.

    Returns:
        int: The VNC exit status or 0 after a normal noVNC shutdown. The
            container and browser modes exit or replace the current process.
    """
    if arguments and arguments[0] == "container":
        run_container(arguments[1:])

    if arguments == ["browser"]:
        run_browser()

    if arguments == ["vnc"]:
        return run_vnc()

    if arguments == ["novnc"]:
        run_novnc()
        return 0

    sys.exit("Usage: python -m idx.main {container [command ...]|browser|vnc|novnc}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
