"""Browser lifecycle checks; no live browser or IDX requests are made.

Run with: python -m unittest discover -s tests -p 'test_idx_browser.py' -v
"""
import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

from fetchForeignFlowAndNonRegularData import helper, main


def target(identifier="idx", title="Stock Summary", url=helper.IDX_URL):
    return {"id": identifier, "type": "page", "title": title, "url": url}


class BrowserLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.profile = self.root / "profile"
        self.binary = self.root / "Chrome.app/Contents/MacOS/Google Chrome"
        self.binary.parent.mkdir(parents=True)
        self.binary.touch()
        self.stack.enter_context(patch.dict(os.environ, {
            "IDX_PROFILE_DIR": str(self.profile), "CHROME_BINARY": str(self.binary),
            "CHROMEDRIVER_PATH": "/configured/chromedriver", "DISPLAY": ":99",
        }, clear=True))
        self.events = []
        self.launch = self.mock("_launch_idx_browser", side_effect=lambda *a: self.events.append("launch"))
        self.endpoint = self.mock("_wait_for_debug_browser", side_effect=lambda *a: self.events.append("endpoint"))
        self.ready = self.mock("_wait_for_idx_tab", side_effect=lambda **k: self.events.append("ready"))
        self.controls = self.mock("_wait_for_stock_summary_controls")
        self.metadata = self.mock("_browser_metadata", return_value=[target()])
        self.mock("platform.system", return_value="Darwin")
        self.service = Mock()
        self.service_factory = self.mock("Service", return_value=self.service)
        self.driver = Mock(service=self.service, window_handles=["other", "stock"])
        self.urls = {"other": "https://www.idx.co.id/en", "stock": helper.IDX_URL + "?date=20261030#summary"}
        self.driver.switch_to.window.side_effect = lambda handle: setattr(self.driver, "current_url", self.urls[handle])
        self.chrome = self.mock("webdriver.Chrome", side_effect=lambda **k: self.attach())
        self.probe = MagicMock()
        self.probe.__enter__.return_value.connect_ex.return_value = 0
        self.mock("socket.socket", return_value=self.probe)
        self.mock("paths.get_raw_foreign_flow_non_regular_dir", return_value=self.root / "downloads")
        self.acquired = []
        self.addCleanup(self.release_acquired)

    def mock(self, name, **kwargs):
        return self.stack.enter_context(patch(f"{helper.__name__}.{name}", **kwargs))

    def attach(self):
        self.events.append("attach")
        return self.driver

    def initialize(self, docker=False):
        driver = helper._initialize_driver(docker)
        self.acquired.append(driver)
        return driver

    def release_acquired(self):
        for driver in self.acquired:
            if not driver._idx_run_lock.closed:
                helper._release_driver(driver)

    def assert_browser_retained(self):
        self.driver.get.assert_not_called()
        self.driver.refresh.assert_not_called()
        self.driver.close.assert_not_called()
        self.driver.quit.assert_not_called()
        self.driver.maximize_window.assert_not_called()

    def test_warm_reuse_selects_exact_page_and_sets_download_destination(self):
        driver = self.initialize()
        self.launch.assert_not_called()
        self.assertEqual(self.events, ["endpoint", "ready", "attach"])
        self.ready.assert_called_once_with(timeout=180)
        self.assertEqual(driver.current_url, self.urls["stock"])
        options = self.chrome.call_args.kwargs["options"]
        self.assertEqual(options.debugger_address, "127.0.0.1:9222")
        self.assertEqual(options.arguments, [])
        self.service_factory.assert_called_once_with(executable_path="/configured/chromedriver")
        self.driver.execute_cdp_cmd.assert_called_once_with("Browser.setDownloadBehavior", {
            "behavior": "allow", "downloadPath": str((self.root / "downloads").resolve()),
        })
        self.assertTrue((self.root / "downloads").is_dir())
        self.assert_browser_retained()

    def test_cold_start_happens_before_attachment(self):
        self.probe.__enter__.return_value.connect_ex.return_value = 1
        self.initialize(docker=True)
        self.assertEqual(self.events, ["launch", "endpoint", "ready", "attach"])
        self.ready.assert_called_once_with(timeout=300)
        self.assert_browser_retained()

    def test_managed_browser_without_stock_tab_opens_page_externally(self):
        self.metadata.return_value = [target(url="https://www.idx.co.id/en")]
        self.initialize()
        self.assertEqual(self.events, ["endpoint", "launch", "endpoint", "ready", "attach"])
        self.assert_browser_retained()

    def test_locked_profile_without_endpoint_does_not_launch(self):
        self.probe.__enter__.return_value.connect_ex.return_value = 1
        self.profile.mkdir()
        (self.profile / "SingletonLock").symlink_to("host-12345")
        self.endpoint.side_effect = RuntimeError("Chrome debugging did not become available")
        with self.assertRaisesRegex(RuntimeError, "debugging did not become available"):
            self.initialize()
        self.launch.assert_not_called()
        self.chrome.assert_not_called()
        self.assertTrue((self.profile / "SingletonLock").is_symlink())

    def test_starting_browser_with_profile_lock_waits_for_endpoint(self):
        self.probe.__enter__.return_value.connect_ex.return_value = 1
        self.profile.mkdir()
        (self.profile / "SingletonLock").symlink_to("container-12345")
        self.initialize(docker=True)
        self.launch.assert_not_called()
        self.assertEqual(self.events, ["endpoint", "ready", "attach"])

    def test_run_lock_prevents_concurrent_worker_and_releases_after_stop(self):
        driver = self.initialize()
        with self.assertRaisesRegex(RuntimeError, "Another IDX worker"):
            self.initialize()
        self.assertEqual(self.chrome.call_count, 1)
        helper._release_driver(driver)
        self.service.stop.assert_called_once()
        self.assertTrue(driver._idx_run_lock.closed)
        self.initialize()
        self.assertEqual(self.chrome.call_count, 2)
        self.assert_browser_retained()

    def test_endpoint_conflict_does_not_launch_or_attach(self):
        self.endpoint.side_effect = RuntimeError("Port belongs to another profile")
        with self.assertRaisesRegex(RuntimeError, "another profile"):
            self.initialize()
        self.launch.assert_not_called()
        self.chrome.assert_not_called()

    def test_readiness_failure_does_not_attach_and_releases_lock(self):
        self.ready.side_effect = RuntimeError("verification unresolved")
        with self.assertRaisesRegex(RuntimeError, "verification unresolved"):
            self.initialize()
        self.chrome.assert_not_called()
        self.ready.side_effect = None
        self.initialize()

    def test_attachment_failure_stops_service_and_releases_lock(self):
        self.chrome.side_effect = RuntimeError("driver mismatch")
        with self.assertRaisesRegex(RuntimeError, "driver mismatch"):
            self.initialize()
        self.service.stop.assert_called_once()
        self.chrome.side_effect = lambda **k: self.attach()
        self.initialize()

    def test_block_after_attachment_stops_service_and_retains_browser(self):
        self.controls.side_effect = RuntimeError("IDX blocked")
        with self.assertRaisesRegex(RuntimeError, "IDX blocked"):
            self.initialize()
        self.service.stop.assert_called_once()
        self.assert_browser_retained()
        self.controls.side_effect = None
        self.initialize()

    def test_missing_or_ambiguous_attached_tab_fails_without_navigation(self):
        for url in ("https://www.idx.co.id/en", helper.IDX_URL):
            with self.subTest(url=url):
                self.urls["other"] = self.urls["stock"] = url
                with self.assertRaisesRegex(RuntimeError, "exactly one"):
                    self.initialize()
                self.assert_browser_retained()
        self.assertEqual(self.service.stop.call_count, 2)

    def test_main_stops_service_on_success_and_interrupt(self):
        for error in (None, KeyboardInterrupt()):
            with self.subTest(error=error), patch.object(main, "_initialize_driver", return_value=self.initialize()), \
                 patch.object(main, "_select_year_month_on_web", side_effect=error), \
                 patch.object(main, "_select_and_download_specific_date_on_web", return_value=False):
                if error:
                    with self.assertRaises(KeyboardInterrupt):
                        main.fetch_foreign_flow_and_non_regular_ticker_data(["2026-10-30"], False)
                else:
                    main.fetch_foreign_flow_and_non_regular_ticker_data(["2026-10-30"], False)
                self.assertTrue(self.driver._idx_run_lock.closed)
                self.assert_browser_retained()


class MetadataAndLauncherTests(unittest.TestCase):
    def test_exact_page_matching_ignores_query_fragment_and_trailing_slash(self):
        for suffix in ("", "/", "?date=20261030", "/?date=20261030#table"):
            self.assertTrue(helper._is_stock_summary_url(helper.IDX_URL + suffix))
        for url in (helper.IDX_URL.replace("https:", "http:"), helper.IDX_URL + "/other",
                    "https://www.idx.co.id.evil.test/en/market-data/trading-summary/stock-summary",
                    "https://www.idx.co.id/en", helper.IDX_URL.replace("www.idx", "idx")):
            self.assertFalse(helper._is_stock_summary_url(url))
        with self.assertRaisesRegex(RuntimeError, "Multiple"):
            helper._stock_summary_target([target(), target("second")])

    def test_stable_readiness_resets_on_tab_change_challenge_and_metadata_error(self):
        now = [0.0]
        snapshots = [[target()], [target("second")], [target(title="Just a moment...")],
                     OSError("temporary disconnect"), [target("third")]]
        def metadata(_):
            snapshot = snapshots.pop(0) if len(snapshots) > 1 else snapshots[0]
            if isinstance(snapshot, Exception):
                raise snapshot
            return snapshot
        with patch.object(helper, "_browser_metadata", side_effect=metadata), \
             patch.object(helper.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(helper.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)):
            result = helper._wait_for_idx_tab(timeout=10, settle=1)
        self.assertEqual(result["id"], "third")
        self.assertEqual(now[0], 3.0)

    def test_readiness_timeout_is_bounded(self):
        with patch.object(helper, "_browser_metadata", return_value=[target(title="Just a moment...")]), \
             patch.object(helper.time, "monotonic", side_effect=[0, 0, 1]), \
             patch.object(helper.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "before attachment"):
                helper._wait_for_idx_tab(timeout=1)

    def test_debug_endpoint_retries_transient_errors_before_ownership_check(self):
        with patch.object(helper, "_browser_metadata", side_effect=[OSError(), {"webSocketDebuggerUrl": "ws://local"}]), \
             patch.object(helper, "_verify_browser_profile") as verify, patch.object(helper.time, "sleep"):
            helper._wait_for_debug_browser(Path("/profile"), Path("/usr/bin/chromium"))
        verify.assert_called_once()

    def test_profile_ownership_handles_debian_wrapper_and_rejects_other_profile(self):
        command = "/usr/lib/chromium/chromium --user-data-dir=/home/idx/chrome-profile --remote-debugging-port=9222"
        with patch.object(helper, "_debug_browser_command", return_value=command):
            helper._verify_browser_profile(Path("/home/idx/chrome-profile"), Path("/usr/bin/chromium"))
            with self.assertRaisesRegex(RuntimeError, "different browser/profile"):
                helper._verify_browser_profile(Path("/other"), Path("/usr/bin/chromium"))

    def test_macos_listener_identity_uses_lsof_then_process_command(self):
        with patch.object(helper.platform, "system", return_value="Darwin"), \
             patch.object(helper.subprocess, "run", side_effect=[Mock(stdout="123\n"), Mock(stdout="/Chrome --user-data-dir=/profile\n")]) as run:
            self.assertEqual(helper._debug_browser_command(), "/Chrome --user-data-dir=/profile")
            self.assertIn("-iTCP@127.0.0.1:9222", run.call_args_list[0].args[0])
            self.assertIn("123", run.call_args_list[1].args[0])

    def test_linux_listener_identity_resolves_socket_inode_to_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "net").mkdir()
            (root / "net/tcp").write_text(
                "header\n0: 0100007F:2406 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 98765\n"
            )
            (root / "123/fd").mkdir(parents=True)
            (root / "123/fd/5").symlink_to("socket:[98765]")
            command = "/usr/lib/chromium/chromium --user-data-dir=/profile --remote-debugging-port=9222"
            (root / "123/cmdline").write_bytes(command.replace(" ", "\0").encode())
            with patch.object(helper.platform, "system", return_value="Linux"), \
                 patch.object(helper, "Path", side_effect=lambda value: root / str(value).removeprefix("/proc").lstrip("/")):
                self.assertEqual(helper._debug_browser_command(), command)

    def test_platform_launchers_keep_visible_browser_outside_selenium(self):
        binary = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        with patch.object(Path, "is_file", return_value=True), patch.object(helper.platform, "system", return_value="Darwin"), \
             patch.object(helper.subprocess, "run") as run:
            helper._launch_idx_browser(binary, Path("/profile"), False)
            args = run.call_args.args[0]
            self.assertEqual(args[:4], ["open", "-n", "-a", "/Applications/Google Chrome.app"])
            self.assertIn("--remote-debugging-address=127.0.0.1", args)
            self.assertEqual(args[-1], helper.IDX_URL)
        with patch.object(Path, "is_file", return_value=True), patch.object(helper.platform, "system", return_value="Linux"), \
             patch.dict(os.environ, {"DISPLAY": ":99", "CHROME_DISABLE_SANDBOX": "1"}), \
             patch.object(helper.subprocess, "Popen") as popen:
            helper._launch_idx_browser(Path("/usr/bin/chromium"), Path("/profile"), True)
            args = popen.call_args.args[0]
            self.assertIn("--no-sandbox", args)
            self.assertFalse(any("headless" in arg for arg in args))
            self.assertNotIn("--disable-blink-features=AutomationControlled", args)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
        with patch.object(Path, "is_file", return_value=True), patch.object(helper.platform, "system", return_value="Linux"), \
             patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "DISPLAY/Xvfb"):
                helper._launch_idx_browser(Path("/usr/bin/chromium"), Path("/profile"), True)

    def test_content_requires_rows_and_checks_blocks_before_data(self):
        driver = Mock(current_url=helper.IDX_URL, title="Stock Summary")
        driver.find_element.return_value.text = "Stock Summary"
        row = Mock(text="1 BBCA Bank Central Asia")
        row.find_elements.return_value = [Mock(), Mock(), Mock()]
        driver.find_elements.side_effect = lambda by, selector: {
            ".mx-input-wrapper": [Mock()], "button.btn-download": [Mock()],
            "table thead": [Mock(text="No Stock Code Stock Name")], "table tbody tr": [row],
        }[selector]
        helper._wait_for_stock_summary_controls(driver, timeout=0)
        driver.find_element.return_value.text = "Sorry, you have been blocked"
        with self.assertRaisesRegex(RuntimeError, "verification/block"):
            helper._wait_for_stock_summary_controls(driver, timeout=0)
        driver.find_element.return_value.text = "Stock Summary"
        row.text = "No data available"
        row.find_elements.return_value = [Mock()]
        with self.assertRaisesRegex(RuntimeError, "without usable"):
            helper._wait_for_stock_summary_controls(driver, timeout=0)


if __name__ == "__main__":
    unittest.main()
