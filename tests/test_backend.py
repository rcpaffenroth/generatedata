"""The storage backend: does the Hub deliver files to local disk as promised?

There is deliberately no test that the Hub's bytes equal a freshly generated
`data/processed`.  The generators are unseeded (`generate_circle` calls
`np.random.uniform` with no seed), so every run of `generate_all` draws fresh
numbers, and such a test passes only if nothing was regenerated since the last
upload.  That is a property of the *generators*, not of the storage.
"""

import json

import numpy as np

from generatedata import backend, config, load_data


def test_config_pins_the_hub_snapshot():
    # The pin must survive whatever the upload script does to config.py.
    assert isinstance(config.HF_REPO_ID, str) and "/" in config.HF_REPO_ID
    assert isinstance(config.HF_REVISION, str) and config.HF_REVISION


def test_fetch_returns_a_readable_local_path():
    # The whole point of the seam: the remote puts bytes on local disk, so no
    # caller ever has to know whether it was local or remote.
    path = backend.fetch("info.json")
    assert path.is_file()
    assert isinstance(json.loads(path.read_text()), dict)


def test_hf_serves_memory_mapped_npy_datasets():
    # whest_w8_d8 is the smallest .npy family at 20 MB; it is cached after the
    # first run.
    X_seq, labels = load_data.load_data_as_sequence("whest_w8_d8")
    assert X_seq.shape[0] == labels.shape[0]
    # Memory-mapped, not read into RAM: a reshape of a memmap is a view of one.
    # Under the old code this array arrived through io.BytesIO and cost full RAM.
    assert isinstance(X_seq.base, np.memmap)
