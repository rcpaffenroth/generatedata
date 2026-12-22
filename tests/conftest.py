import pathlib

import pytest

import generatedata
from generatedata.data_generators import generate_all


# Not autouse: building every dataset is the expensive part of the suite, so
# only tests that ask for this fixture pay for it.  The notebooks (collected
# with --nbmake) also read data/processed; they are named test_zzz_* so they
# run after test_load_data.py has requested this fixture.
@pytest.fixture(scope="session")
def generatedata_local_data() -> pathlib.Path:
    base_dir = pathlib.Path(generatedata.__path__[0])
    data_dir = (base_dir / "../data/processed").resolve()
    generate_all(data_dir, all=False)
    return data_dir
