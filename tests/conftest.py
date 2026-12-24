"""Shared pytest fixtures and configuration."""
import os
import sys
from pathlib import Path

import pytest

# The tests run on the CPU, as in CI: on a machine with a GPU they would compete with whatever
# trains there (and fail when its memory is full). Before anything imports torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Ensure project root is in PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(autouse=True)
def _no_machine_profile(monkeypatch):
    """Tests never pick up a machine profile from the host they run on (``none`` disables it)."""
    monkeypatch.setenv("PARAVIT_MACHINE", "none")
    from src.data import hf_store            # nor the datasets of Hugging Face it may have
    monkeypatch.setattr(hf_store, "root_folder", lambda: None)
