"""Keep the test process separate from any real model accounts in the shell."""
import pytest


@pytest.fixture(autouse=True)
def isolated_model_settings(monkeypatch):
    for name in ('TSM_PROVIDER', 'TSM_API_KEY', 'TSM_MODEL', 'TSM_BASE_URL', 'TSM_MAX_IMAGES',
                 'DASHSCOPE_API_KEY', 'DASHSCOPE_BASE_URL', 'OPENAI_API_KEY', 'OPENAI_BASE_URL',
                 'OPENAI_ORG_ID', 'OPENAI_PROJECT_ID'):
        monkeypatch.delenv(name, raising=False)
    # Transport tests opt in only after installing local stand-ins.
    monkeypatch.setenv('TSM_OFFLINE', '1')


@pytest.fixture(autouse=True)
def isolated_workbench_storage(request, tmp_path, monkeypatch):
    """A test server must never access a developer's library, uploads or jobs."""
    if request.node.name == 'test_local_storage_and_port':
        return
    from core import config, jobs, library
    from server import app
    for module in (config, jobs, library, app):
        monkeypatch.setattr(module, 'DATA', tmp_path/'data')
    for module in (config, jobs):
        monkeypatch.setattr(module, 'OUTPUT', tmp_path/'outputs')
