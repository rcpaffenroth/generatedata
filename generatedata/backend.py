"""The one place that knows where dataset files physically live.

Every loader in `load_data` asks this module the same question -- *give me a
local filesystem path to the file named X* -- and then just reads that path.
Because the answer is always a `pathlib.Path`, `load_data.py` contains no
branch on local-vs-remote and no knowledge of the Hub at all.

Two sources, one return type:

===========  ===========================================================
``local``    a directory of files you generated yourself
remote       a pinned revision of the HuggingFace dataset repo
===========  ===========================================================

The remote source is content-immutable -- a commit hash promises the bytes never
change -- so a file, once downloaded, is cached and reused without ever
contacting the network again.

That caching is also why remote ``.npy`` arrays can be memory-mapped.  A
several-hundred-megabyte array of MLP weights costs no RAM until rows are
actually touched, which was previously true only for locally generated data.
"""

import pathlib
from pathlib import Path

from huggingface_hub import hf_hub_download

import generatedata
import generatedata.config


def fetch(filename: str, local: bool = False, data_dir: Path | str | None = None) -> Path:
    """Return a local path to ``filename``, downloading it first if need be.

    Args:
        filename: A file's name within a dataset snapshot, e.g. ``"info.json"``
            or ``"whest_w8_d8_weights.npy"``.  Snapshots are flat, so this is a
            bare name, not a path.
        local: If True, read a locally generated snapshot instead of a remote one.
        data_dir: Override the local snapshot directory.  Only meaningful with
            ``local``; the remote has exactly one location.

    Returns:
        Path to the file on disk.
    """
    if local:
        return _resolve_data_dir(data_dir) / filename
    return _fetch_hf(filename)


def _resolve_data_dir(data_dir: Path | str | None) -> Path:
    """The local processed-data directory, defaulting to the one in the package."""
    if data_dir is not None:
        return pathlib.Path(data_dir)
    base_dir = pathlib.Path(generatedata.__path__[0])
    return base_dir / "../data/processed"


def _fetch_hf(filename: str) -> Path:
    """Download one file from the pinned revision of the HuggingFace repo.

    `hf_hub_download` handles the cache, resumption and (for a private repo) the
    token.  When ``HF_REVISION`` is a full commit hash the cache lookup needs no
    network round trip at all, because a hash can never point at new bytes; a
    branch name such as ``"main"`` costs one HTTP request per call to revalidate.
    """
    return Path(
        hf_hub_download(
            repo_id=generatedata.config.HF_REPO_ID,
            revision=generatedata.config.HF_REVISION,
            filename=filename,
            repo_type="dataset",
        )
    )

