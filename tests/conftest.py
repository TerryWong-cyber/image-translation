# Mandatory File Service test adapter; existing processing fixtures are retained.
import os
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from image_translation.clients.file_service_client import FileServiceClient, FileServiceError
from tests import host_test_environment
from tests.fake_files import install


def pytest_configure(config):
    # The API reads settings at import time during test collection.
    stack = ExitStack()
    config.add_cleanup(stack.close)
    model_dir = stack.enter_context(TemporaryDirectory())
    stack.enter_context(patch.dict(os.environ, host_test_environment(model_dir)))


@pytest.fixture(autouse=True)
def file_service(monkeypatch):
    return install(monkeypatch, FileServiceClient, FileServiceError, "image")
