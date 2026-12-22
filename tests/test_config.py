"""
Unit tests for generatedata.config
"""
from generatedata import config

def test_load_config():
    # Assert that config.py defines the HuggingFace pin
    assert isinstance(config.HF_REPO_ID, str)
    assert isinstance(config.HF_REVISION, str)
