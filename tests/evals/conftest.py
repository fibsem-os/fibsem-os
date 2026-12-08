import pytest

from fibsem.ai.evals.core import folders


@pytest.fixture(autouse=True)
def _own_folder_list(tmp_path, monkeypatch):
    """Each test's own folder list, so a server built here never reads the
    folders saved on this computer."""
    monkeypatch.setenv(folders.ENV, str(tmp_path / "folders.yaml"))
