import gc

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from dllm.models import load


@pytest.fixture(scope="module")
def checkpoint(request: pytest.FixtureRequest) -> tuple:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for model parity")
    try:
        loaded = load(getattr(request, "param", "dllm"), local_only=True)
    except (LocalEntryNotFoundError, OSError):
        pytest.skip("Download the model checkpoint before running model parity tests")
    try:
        yield loaded
    finally:
        del loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
