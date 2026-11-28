from pathlib import Path
from typing import NoReturn

from utils import paths
from app.errors.technical import FeatureFilterUnavailable, InvalidModelMetadata


def _reject_json_constant(value: str) -> NoReturn:
    """
    (Internal Helper) Reject nonstandard numeric tokens while decoding model metadata.

    Args:
        value (str): JSON token NaN, Infinity, or -Infinity.

    Returns:
        NoReturn: This callback always raises ValueError.
    """
    raise ValueError("Nonstandard JSON constant")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """
    (Internal Helper) Build a JSON object while rejecting duplicate keys.

    Args:
        pairs (list[tuple[str, object]]): Decoded object entries in source order.

    Returns:
        dict[str, object]: Object containing the decoded key-value pairs.
    """
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _metadata_path(ticker: str, label_type: str, window: str) -> Path:
    """
    (Internal Helper) Resolve the model-v1 metadata artifact path.

    Args:
        ticker (str): IDX ticker symbol as four ASCII letters.
        label_type (str): Model label such as median_loss or median_gain.
        window (str): Training window identifier, such as 5dd.

    Returns:
        Path: Path to the model's metadata JSON file.
    """
    return paths.get_model_artifact_path(
        1, label_type, ticker, window, "metadata", "json"
    )


def _revision(path: Path) -> tuple[int, int, int, int, int]:
    """
    (Internal Helper) Read file identity, size, and timestamps for a metadata snapshot.

    Args:
        path (Path): Path to the model metadata artifact.

    Returns:
        tuple[int, int, int, int, int]: Device, inode, size, modification time, and change time,
            in order.
    """
    try:
        stat = path.stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
    except FileNotFoundError as exc:
        raise FeatureFilterUnavailable() from exc
    except OSError as exc:
        raise InvalidModelMetadata() from exc
