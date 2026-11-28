from __future__ import annotations

import os
import json
import time
import shutil
import socket
import platform
import subprocess
import pandas as pd
from typing import Any
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import StaleElementReferenceException, TimeoutException

from utils import paths
from fetchForeignFlowAndNonRegularData.configuration import (
    IDX_URL,
    IDX_DEBUG_HOST,
    IDX_DEBUG_PORT,
    IDX_DEBUG_ADDRESS,
)


def _get_all_active_market_date() -> list[str]:
    """
    (Internal Helper) Collect market dates from the stored OHLCV files.

    Args:
        None.

    Returns:
        list[str]: Market dates sorted in ascending order.
    """
    all_ohlcv_data_path = list(paths.get_ohlcv_dir().rglob("*.csv"))

    all_dates = set()
    for ohlcv_data_path in all_ohlcv_data_path:
        acquired_dates = set(
            (
                pd.read_csv(ohlcv_data_path, usecols=['Date'])['Date']
                    .unique()
                    .tolist()
            )
        )
        all_dates.update(acquired_dates)

    all_dates = list(acquired_dates)
    all_dates.sort()

    return all_dates


def _get_all_active_market_date_to_backfill(active_market_dates: list[str]) -> list[str]:
    """
    (Internal Helper) Identify market dates missing from the raw IDX CSV directory.

    Args:
        active_market_dates (list[str]): Market dates in YYYY-MM-DD format.

    Returns:
        list[str]: Market dates without a corresponding CSV file.
    """
    fetched_active_market_dates = {
        datetime.strptime(path.stem, "%Y%m%d").strftime("%Y-%m-%d")
        for path in paths.get_raw_foreign_flow_non_regular_dir().iterdir()
        if path.is_file() and path.suffix == ".csv"
    }

    backfill_active_market_dates = list(set(active_market_dates) - fetched_active_market_dates)

    return backfill_active_market_dates


def _wait_before_click(
    driver: webdriver.Chrome,
    tag: str,
    attr_name: str,
    attr_val: str | int,
) -> bool:
    """
    (Internal Helper) Wait for a clickable element and click it by XPath.

    Args:
        driver (webdriver.Chrome): Chrome session controlling the IDX tab.
        tag (str): HTML tag of the target element.
        attr_name (str): HTML attribute used to match the element.
        attr_val (str | int): Expected value of the attribute.

    Returns:
        bool: True if the click succeeded.
    """
    wait = WebDriverWait(driver, 5)
    element = f"//{tag}[@{attr_name}='{attr_val}']"

    try:
        _ = wait.until(EC.element_to_be_clickable((By.XPATH, element)))
        if not driver.find_element(By.XPATH, element).is_enabled():
            error_msg = "The button is being disabled"
            print(error_msg)

            return False

        driver.find_element(By.XPATH, element).click()

    except TimeoutException:
        error_msg = "Error: Operation timed out. The button was not ready within 10 seconds."
        print(error_msg)

        return False

    except Exception as e:
        error_msg = f"Error: An unexpected issue occurred while clicking: {e}"
        print(error_msg)

        return False

    return True


def _is_stock_summary_url(url: str) -> bool:
    """
    (Internal Helper) Match the configured Stock Summary URL by scheme, host, and path.

    Args:
        url (str): URL to check.

    Returns:
        bool: True if the URL matches, allowing queries and fragments.
    """
    target = urlsplit(url)
    expected = urlsplit(IDX_URL)
    return (
        target.scheme == expected.scheme
        and target.netloc == expected.netloc
        and target.path.rstrip("/") == expected.path
    )


def _browser_metadata(endpoint: str) -> Any:

    """
    (Internal Helper) Read JSON from the local Chromium debugging endpoint directly, bypassing HTTP proxies.

    Args:
        endpoint (str): Chrome endpoint name, such as version or list.

    Returns:
        Any: Decoded JSON returned by Chromium.
    """
    with build_opener(ProxyHandler({})).open(
        f"http://{IDX_DEBUG_ADDRESS}/json/{endpoint}", timeout=1
    ) as response:
        return json.load(response)


def _stock_summary_target(targets: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    (Internal Helper) Find the unique Stock Summary page among the Chromium targets.

    Args:
        targets (list[dict[str, Any]]): Target metadata from Chromium.

    Returns:
        dict[str, Any] | None: Matching target, or None when no tab matches.
    """
    matches = [
        target
        for target in targets
        if target.get("type") == "page" and _is_stock_summary_url(target.get("url", ""))
    ]

    if len(matches) > 1:
        raise RuntimeError("Multiple Stock Summary tabs are open; leave only one and rerun.")

    return matches[0] if matches else None


def _debug_browser_command() -> str:
    """
    (Internal Helper) Find the command of the process listening on the configured debug socket.

    Use lsof on macOS and procfs on Linux, where lsof may be unavailable.

    Args:
        None.

    Returns:
        str: Command line of the process that owns the socket.
    """
    if platform.system() == "Darwin":
        listeners = subprocess.run(
            ["/usr/sbin/lsof", "-nP", f"-iTCP@{IDX_DEBUG_ADDRESS}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        ).stdout.split()

        if len(set(listeners)) == 1:
            return subprocess.run(
                ["ps", "-ww", "-p", listeners[0], "-o", "command="],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
    else:
        address_hex = socket.inet_aton(IDX_DEBUG_HOST)[::-1].hex().upper()
        listener_address = f"{address_hex}:{IDX_DEBUG_PORT:04X}"
        inodes = set()
        for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[1] == listener_address and fields[3] == "0A":
                inodes.add(fields[9])

        sockets = {f"socket:[{inode}]" for inode in inodes}
        for process in Path("/proc").iterdir():
            if not process.name.isdigit():
                continue
            try:
                if any(
                    fd.readlink().as_posix() in sockets for fd in (process / "fd").iterdir()
                ):
                    return (process / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
            except (OSError, ValueError):
                continue

    raise RuntimeError(
        f"Cannot identify the local browser listening on {IDX_DEBUG_ADDRESS}; refusing attachment."
    )


def _verify_browser_profile(profile: Path, binary: Path) -> None:
    """
    (Internal Helper) Verify that the debug socket belongs to the expected browser and profile.

    Match complete flag values to support paths with spaces. Linux Chromium
    launchers can resolve to an executable with a different basename.

    Args:
        profile (Path): Expected Chromium profile directory.
        binary (Path): Configured browser executable.

    Returns:
        None: Returns once the browser identity has been verified.
    """
    command = _debug_browser_command()
    padded = command + " "
    executable = Path(command.split(" --", 1)[0]).name.lower()


    if (
        executable not in {binary.name.lower(), "chromium", "chrome"}
        or f"--user-data-dir={profile} " not in padded
        or f"--remote-debugging-port={IDX_DEBUG_PORT} " not in padded
    ):
        raise RuntimeError(
            f"Debug address {IDX_DEBUG_ADDRESS} belongs to a different browser/profile; "
            f"expected {profile}. "
            "Resolve the port conflict before retrying."
        )


def _launch_idx_browser(binary: Path, profile: Path, with_docker: bool) -> None:
    """
    (Internal Helper) Open the Stock Summary in a visible browser using the dedicated profile.

    Args:
        binary (Path): Executable for Chrome or Chromium.
        profile (Path): User data directory to pass to the browser.
        with_docker (bool): Whether to require a configured Xvfb display.

    Returns:
        None: Returns after issuing the browser launch command.
    """
    if not binary.is_file():
        raise FileNotFoundError(f"Chrome was not found at {binary}; set CHROME_BINARY.")

    arguments = [
        f"--user-data-dir={profile}",
        f"--remote-debugging-port={IDX_DEBUG_PORT}",
        f"--remote-debugging-address={IDX_DEBUG_HOST}",
        "--window-size=1920,1080",
        IDX_URL,
    ]

    if platform.system() == "Darwin":
        subprocess.run(
            ["open", "-n", "-a", str(binary.parents[2]), "--args", *arguments],
            check=True,
        )
    else:
        if with_docker and not os.environ.get("DISPLAY"):
            raise RuntimeError("IDX needs headed Chromium: configure DISPLAY/Xvfb (see debugIDX).")
        extra = ["--no-first-run", "--no-default-browser-check", "--disable-dev-shm-usage"]
        if os.environ.get("CHROME_DISABLE_SANDBOX") == "1":
            extra.append("--no-sandbox")
        subprocess.Popen(
            [str(binary), *extra, *arguments],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
        )


def _wait_for_debug_browser(profile: Path, binary: Path, timeout: float = 15) -> None:
    """
    (Internal Helper) Wait for a Chrome debugging endpoint owned by the expected browser.

    Args:
        profile (Path): Expected browser profile directory.
        binary (Path): Configured browser executable.
        timeout (float): Startup timeout in seconds.

    Returns:
        None: Returns when Chromium responds and its identity is verified.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            metadata = _browser_metadata("version")
            if not isinstance(metadata, dict) or not metadata.get("webSocketDebuggerUrl"):
                raise ValueError("Not a Chrome debugging endpoint")
        except (OSError, ValueError):
            time.sleep(0.5)
            continue
        _verify_browser_profile(profile, binary)
        return
    raise RuntimeError(
        f"Chrome debugging did not become available for {profile} on {IDX_DEBUG_ADDRESS}. "
        "Check browser logs, profile ownership and the port. Close any dedicated profile "
        "opened without debugging, then rerun; Chrome remains open for inspection."
    )


def _wait_for_idx_tab(timeout: float, settle: float = 10) -> dict[str, Any]:
    """
    (Internal Helper) Wait for a stable Stock Summary tab before attaching WebDriver.

    Args:
        timeout (float): Maximum wait in seconds.
        settle (float): Time in seconds the tab and title must stay stable.

    Returns:
        dict[str, Any]: Metadata for the ready Stock Summary tab.
    """
    deadline = time.monotonic() + timeout
    stable_key = None
    ready_since = None
    while time.monotonic() < deadline:
        try:
            target = _stock_summary_target(_browser_metadata("list"))
        except (OSError, ValueError):
            target = None
        title = target.get("title", "").strip().lower() if target else ""
        key = (target.get("id"), title) if target else None
        if target and ("stock summary" in title or title == "pt bursa efek indonesia"):
            if key != stable_key:
                ready_since = time.monotonic()
                stable_key = key
            if time.monotonic() - ready_since >= settle:
                return target
        else:
            stable_key = ready_since = None
        time.sleep(0.5)
    raise RuntimeError(
        "Stock Summary did not become ready before attachment. Chrome remains open; "
        "complete verification or inspect the block, then rerun."
    )


def _stock_summary_controls_ready(current: webdriver.Chrome) -> bool:
    """
    (Internal Helper) Check that the Stock Summary table and download controls are usable.

    Args:
        current (webdriver.Chrome): Browser session positioned on the IDX tab.

    Returns:
        bool: True when the date picker, enabled download button, and data are present.
    """
    body = current.find_element(By.TAG_NAME, "body").text.lower()
    verification_markers = (
        "sorry, you have been blocked",
        "verify you are human",
        "performing security verification",
    )
    if (
        any(marker in body for marker in verification_markers)
        or current.title.lower() in {"just a moment...", "attention required! | cloudflare"}
    ):
        raise RuntimeError("IDX verification/block is present; inspect the open Chrome tab.")

    if not _is_stock_summary_url(current.current_url):
        raise RuntimeError("The selected tab left the Stock Summary page.")

    date_controls = current.find_elements(By.CSS_SELECTOR, ".mx-input-wrapper")
    downloads = current.find_elements(By.CSS_SELECTOR, "button.btn-download")
    headers = current.find_elements(By.CSS_SELECTOR, "table thead")
    rows = current.find_elements(By.CSS_SELECTOR, "table tbody tr")

    return (
        any(control.is_displayed() for control in date_controls)
        and any(button.is_displayed() and button.is_enabled() for button in downloads)
        and any("stock code" in header.text.lower() for header in headers)
        and any(
            row.is_displayed()
            and len(row.find_elements(By.CSS_SELECTOR, "td")) > 1
            and row.text.strip()
            and "no data" not in row.text.lower()
            for row in rows
        )
    )


def _wait_for_stock_summary_controls(driver: webdriver.Chrome, timeout: float = 30) -> None:
    """
    (Internal Helper) Wait for the controls and stock rows needed to download data.

    Args:
        driver (webdriver.Chrome): Browser session positioned on the IDX tab.
        timeout (float): Maximum wait in seconds.

    Returns:
        None: Returns when the page is ready to use.
    """
    try:
        WebDriverWait(
            driver,
            timeout,
            ignored_exceptions=(StaleElementReferenceException,),
        ).until(_stock_summary_controls_ready)
    except TimeoutException as exc:
        raise RuntimeError(
            "IDX loaded without usable Stock Summary data/download controls."
        ) from exc


def _release_driver(driver: webdriver.Chrome) -> None:
    """
    (Internal Helper) Stop ChromeDriver and release the profile lock while leaving Chrome open.

    Args:
        driver (webdriver.Chrome): Attached session holding the profile lock.

    Returns:
        None: Releases resources owned by the worker.
    """
    try:
        driver.service.stop()
    finally:
        driver._idx_run_lock.close()


def _initialize_driver(with_docker: bool) -> webdriver.Chrome:
    """
    (Internal Helper) Attach Selenium to a visible IDX browser after verifying the profile and tab.

    Wait for a starting browser when the profile is already locked. After
    attachment, set the download directory through Chrome's debugging protocol.
    Use _release_driver to stop automation and leave the browser open.

    Args:
        with_docker (bool): Whether to use the Docker browser defaults.

    Returns:
        webdriver.Chrome: Attached session holding the profile run lock.
    """
    import fcntl

    system = platform.system()
    binary = Path(os.environ.get("CHROME_BINARY") or (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" if system == "Darwin"
        else "/usr/bin/chromium" if with_docker
        else shutil.which("chromium") or shutil.which("google-chrome") or "/usr/bin/chromium"
    )).expanduser().resolve()
    profile = Path(os.environ.get("IDX_PROFILE_DIR") or (
        "/home/idx/chrome-profile" if with_docker
        else str(Path(__file__).resolve().parents[1] / ".idx-chrome-profile")
    )).expanduser().resolve()
    profile.mkdir(parents=True, exist_ok=True)
    run_lock = (profile / ".run.lock").open("a")
    service: Service | None = None

    try:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another IDX worker owns this profile; wait for it to finish."
            ) from exc

        with socket.socket() as probe:
            probe.settimeout(1)
            listening = probe.connect_ex((IDX_DEBUG_HOST, IDX_DEBUG_PORT)) == 0

        profile_locked = any(
            os.path.lexists(profile / name)
            for name in ("SingletonLock", "SingletonSocket", "SingletonCookie")
        )
        if listening or profile_locked:
            _wait_for_debug_browser(profile, binary)
            existing = _stock_summary_target(_browser_metadata("list"))
        else:
            existing = None

        if not existing:
            _launch_idx_browser(binary, profile, with_docker)
            _wait_for_debug_browser(profile, binary)

        print(
            "Waiting for IDX before Selenium attachment. Complete any verification in Chrome.",
            flush=True,
        )
        _wait_for_idx_tab(timeout=300 if with_docker else 180)

        chrome_options = Options()
        chrome_options.debugger_address = IDX_DEBUG_ADDRESS
        chrome_options.binary_location = str(binary)
        driver_path = os.environ.get("CHROMEDRIVER_PATH") or (
            "/usr/bin/chromedriver" if with_docker else None
        )
        service = Service(executable_path=driver_path) if driver_path else Service()
        driver = webdriver.Chrome(service=service, options=chrome_options)

        matches = []
        for handle in driver.window_handles:
            driver.switch_to.window(handle)
            if _is_stock_summary_url(driver.current_url):
                matches.append(handle)

        if len(matches) != 1:
            raise RuntimeError("Expected exactly one Stock Summary tab after attachment.")
        driver.switch_to.window(matches[0])

        download_dir = paths.get_raw_foreign_flow_non_regular_dir().resolve()
        download_dir.mkdir(parents=True, exist_ok=True)

        driver.execute_cdp_cmd(
            "Browser.setDownloadBehavior",
            {"behavior": "allow", "downloadPath": str(download_dir)},
        )
        _wait_for_stock_summary_controls(driver)
        driver._idx_run_lock = run_lock
        return driver
    except BaseException:
        try:
            if service is not None:
                service.stop()
        finally:
            run_lock.close()
        raise


def _check_if_download_completion(weekday_dt: str, timeout: int = 10) -> None:
    """
    (Internal Helper) Poll the download directory for the date's Stock Summary workbook.

    Args:
        weekday_dt (str): Market date in YYYY-MM-DD format.
        timeout (int): Maximum wait in seconds.

    Returns:
        None: Returns when the workbook appears or the wait expires.
    """
    filename = f"Stock Summary-{weekday_dt.replace('-', '')}.xlsx"
    end_time = time.time() + timeout

    while time.time() < end_time:
        full_path = paths.get_raw_foreign_flow_non_regular_dir() / filename

        if full_path.is_file():
            return
        else:
            time.sleep(1)

    return


def _wait_for_page_stability(
    driver: webdriver.Chrome,
    timeout: int = 30,
    check_interval: float = 0.5,
) -> bool:
    """
    (Internal Helper) Wait for consecutive checks to observe identical HTML.

    Args:
        driver (webdriver.Chrome): Browser session positioned on the IDX tab.
        timeout (int): Maximum wait in seconds.
        check_interval (float): Time between checks in seconds.

    Returns:
        bool: True if the page stopped changing before the timeout.
    """
    end_time = time.time() + timeout
    previous_source = ""

    while time.time() < end_time:
        current_source = driver.page_source

        if current_source == previous_source:
            return True

        previous_source = current_source
        time.sleep(check_interval)

    print("Warning: Page kept changing until timeout.")
    return False


def _select_year_month_on_web(driver: webdriver.Chrome, year: int, month: int) -> None:
    """
    (Internal Helper) Open the date picker and select the year and month.

    Args:
        driver (webdriver.Chrome): Browser session positioned on the IDX tab.
        year (int): Calendar year to select.
        month (int): Calendar month from 1 to 12.

    Returns:
        None: Issues the date picker clicks.
    """
    _ = _wait_before_click(driver, 'div', 'class', 'mx-input-wrapper')

    _ = _wait_before_click(driver, 'button', 'class', 'mx-btn mx-btn-text mx-btn-current-year')

    _ = _wait_before_click(driver, 'td', 'data-year', year)

    _ = _wait_before_click(driver, 'td', 'data-month', month - 1)

    return


def _select_and_download_specific_date_on_web(driver: webdriver.Chrome, weekday_dt: str) -> bool:
    """
    (Internal Helper) Select a market date, wait for the page, and request its workbook.

    Args:
        driver (webdriver.Chrome): Browser session positioned on the IDX tab.
        weekday_dt (str): Market date in YYYY-MM-DD format.

    Returns:
        bool: True if the download button was clicked.
    """
    _ = _wait_before_click(driver, 'div', 'class', 'mx-input-wrapper')

    _ = _wait_before_click(driver, 'td', 'title', weekday_dt)

    _ = _wait_for_page_stability(driver)

    check_data_bool = _wait_before_click(
        driver,
        "button",
        "class",
        "btn-filter-input mb-8 btn-download text-center",
    )

    if check_data_bool:
        _check_if_download_completion(weekday_dt)

        return True

    return False


def _parse_indo_date(date_str: str) -> str:
    """
    (Internal Helper) Normalize Indonesian month abbreviations and format the trading date.

    Args:
        date_str (str): Trading date in day, abbreviated month, year order.

    Returns:
        str: Trading date in YYYY-MM-DD format.
    """
    indo_months = {
        'Mei': 'May',
        'Agt': 'Aug',
        'Okt': 'Oct',
        'Des': 'Dec'
    }

    for indo, eng in indo_months.items():
        if indo in date_str:
            date_str = date_str.replace(indo, eng)
            break

    return datetime.strptime(date_str, '%d %b %Y').strftime('%Y-%m-%d')


def _clean_downloaded_data(weekday_dt: str) -> None:
    """
    (Internal Helper) Convert the downloaded workbook to a CSV with normalized dates.

    Args:
        weekday_dt (str): Market date in YYYY-MM-DD format used to find the workbook.

    Returns:
        None: Writes the cleaned CSV and removes the workbook.
    """
    filename = f"Stock Summary-{weekday_dt.replace('-', '')}.xlsx"
    full_path = paths.get_raw_foreign_flow_non_regular_dir() / filename

    selected_columns = [
        'Stock Code',
        'Last Trading Date',
        'Foreign Sell',
        'Foreign Buy',
        'Non Regular Volume',
        'Non Regular Value',
        'Non Regular Frequency'
    ]

    data = pd.read_excel(full_path, usecols=selected_columns)
    data['Last Trading Date'] = data['Last Trading Date'].apply(lambda val: _parse_indo_date(val))

    full_path.unlink()

    save_filename = f"{data['Last Trading Date'].unique()[0].replace('-', '')}.csv"
    save_full_path = paths.get_raw_foreign_flow_non_regular_dir() / save_filename

    data.to_csv(save_full_path, index=False)

    return
