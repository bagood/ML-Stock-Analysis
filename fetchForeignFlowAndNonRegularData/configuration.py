"""Load the browser settings shared by the fetch worker and the Docker desktop."""

import yaml
from pathlib import Path
from ipaddress import IPv4Address


with Path(__file__).with_name("browser_config.yaml").open(encoding="utf-8") as config_file:
    _browser_config = yaml.safe_load(config_file)

IDX_URL: str = _browser_config["url"]
IDX_DEBUG_ADDRESS: str = _browser_config["debug_address"]
IDX_DEBUG_HOST, _, _debug_port = IDX_DEBUG_ADDRESS.rpartition(":")
IDX_DEBUG_PORT = int(_debug_port)

if not IPv4Address(IDX_DEBUG_HOST).is_loopback or not 1 <= IDX_DEBUG_PORT <= 65535:
    raise ValueError("IDX debug_address must use an IPv4 loopback address and a valid port.")
