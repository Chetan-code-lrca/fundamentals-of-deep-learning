"""Side-effect-safe helpers for caching downloaded dataset subsets."""

import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory


def ensure_dataset_available(
    dataset_name: str,
    source_subdirectory: str | Path,
    destination_folder: str | Path,
    *,
    downloader: Callable[[str], str | Path],
) -> Path:
    """Copy one subdirectory from a downloaded dataset into a local data folder.

    A non-empty destination is treated as an existing cache and left untouched.
    The source inside KaggleHub's cache is copied, never moved or deleted. The
    destination is published only after the full copy succeeds.
    """
    destination = Path(destination_folder).expanduser()
    if destination.exists():
        if not destination.is_dir():
            raise NotADirectoryError(f"Dataset destination is not a directory: {destination}")
        if any(destination.iterdir()):
            return destination

    relative_source = Path(source_subdirectory)
    if relative_source.is_absolute() or not relative_source.parts or ".." in relative_source.parts:
        raise ValueError("source_subdirectory must be a non-empty relative path inside the dataset")

    downloaded_root = Path(downloader(dataset_name)).expanduser().resolve()
    source = (downloaded_root / relative_source).resolve()
    try:
        source.relative_to(downloaded_root)
    except ValueError as exc:
        raise ValueError("source_subdirectory must stay within the downloaded dataset") from exc

    if not source.is_dir():
        raise FileNotFoundError(
            f"Dataset subdirectory {relative_source!s} was not found under {downloaded_root}"
        )

    resolved_destination = destination.resolve()
    try:
        resolved_destination.relative_to(source)
    except ValueError:
        pass
    else:
        raise ValueError("destination_folder must not be inside the downloaded source directory")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}.tmp-", dir=destination.parent) as temp_dir:
        staged_copy = Path(temp_dir) / destination.name
        shutil.copytree(source, staged_copy)

        if destination.exists():
            if not destination.is_dir():
                raise NotADirectoryError(f"Dataset destination is not a directory: {destination}")
            if any(destination.iterdir()):
                return destination
            destination.rmdir()

        staged_copy.rename(destination)

    return destination
