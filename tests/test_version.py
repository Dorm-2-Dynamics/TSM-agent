"""V14 must not open another workbench or import its jobs or uploads."""
import os

import httpx
import pytest

from core import config, jobs, library
from main import workbench_ready
from server import app as api


def test_only_match_v14_server():
    def server(request):
        return httpx.Response(200, json=health)

    health = api.health()
    assert health['version'] == 'V14' and health['event_review'] is True
    assert health['split_review'] is True
    assert health['split_review_rounds'] == config.CFG['split_review_rounds']
    assert health['split_review_max_frames'] == config.CFG['split_review_max_frames']
    assert health['mode_review'] is True
    assert health['mode_review_rounds'] == config.CFG['mode_review_rounds']
    assert health['global_review'] is True
    assert health['global_review_rounds'] == config.CFG['global_review_rounds']
    assert health['global_review_max_frames'] == config.CFG['global_review_max_frames']
    assert 0 < health['event_review_max_frames'] <= 250
    with httpx.Client(base_url='http://testserver', transport=httpx.MockTransport(server)) as client:
        assert workbench_ready(client)
        del health['temporary_uploads']
        assert not workbench_ready(client)
        health['temporary_uploads'] = True
        del health['multi_provider']
        assert not workbench_ready(client)
        health['multi_provider'] = True
        del health['session_credentials']
        assert not workbench_ready(client)  # Older V14 servers still read shared key files.
        health['session_credentials'] = True
        del health['split_review']
        assert not workbench_ready(client)
        health['split_review'] = True
        del health['global_review']
        assert not workbench_ready(client)
        health['global_review'] = True
        del health['mode_review']
        assert not workbench_ready(client)
        health['mode_review'] = True
        del health['version']
        assert not workbench_ready(client)
        for old in ('V6', 'V7', 'V8', 'V9', 'V10', 'V11', 'V12', 'V13'):
            health['version'] = old
            assert not workbench_ready(client)


def test_local_storage_and_port():
    assert config.DEFAULT_PORT == 8734
    assert config.DATA == jobs.DATA == library.DATA == api.DATA == config.ROOT/'data'
    assert config.OUTPUT == jobs.OUTPUT == config.ROOT/'outputs'


def test_review_limit_visible_in_workbench(monkeypatch):
    monkeypatch.setattr(api, 'credentials', lambda: config.make_access(config.PROVIDERS, provider='qwen', key='test'))
    monkeypatch.setattr(api, 'library', lambda: [])
    monkeypatch.setattr(api, 'list_jobs', lambda: [])
    for local, shared in ((0, 1), (1, 0), (3, 8)):
        monkeypatch.setitem(config.CFG, 'split_review_rounds', local)
        monkeypatch.setitem(config.CFG, 'mode_review_rounds', local)
        monkeypatch.setitem(config.CFG, 'global_review_rounds', shared)
        assert api.get_library()['split_review_rounds'] == api.health()['split_review_rounds'] == local
        assert api.get_library()['split_review_max_frames'] == api.health()['split_review_max_frames']
        assert api.get_library()['mode_review_rounds'] == api.health()['mode_review_rounds'] == local
        assert api.get_library()['global_review_rounds'] == api.health()['global_review_rounds'] == shared


@pytest.mark.parametrize('role,max_rounds,min_frames', [('split_review', 3, 8), ('mode_review', 8, 4), ('global_review', 8, 4)])
def test_validate_review_limits(role, max_rounds, min_frames):
    for suffix, low, high in [('rounds', 0, max_rounds), ('max_frames', min_frames, 250)]:
        field = f'{role}_{suffix}'
        for value in (low, high):
            config.validate_review_limits({**config.CFG, field: value})
        for value in (low-1, high+1, None, True, str(low), float(high)):
            with pytest.raises(ValueError, match=field):
                config.validate_review_limits({**config.CFG, field: value})


@pytest.mark.parametrize('name', ['event_review.json', 'split_review.json', 'mode_review.json', 'global_review.json'])
def test_review_download(tmp_path, monkeypatch, name):
    job = dict(status='completed', id='aabbccddeeff', revision=1)
    monkeypatch.setattr(api, 'read_job', lambda jid: job)
    monkeypatch.setattr(jobs, 'OUTPUT', tmp_path)
    path = tmp_path/job['id']/'rev1'/name
    library.save(path.parent.parent/path.name, {'old': True})
    library.save(path, {})
    assert api.files(job['id'], name).path == path.resolve()
    with pytest.raises(api.HTTPException) as exc:
        api.files(job['id'], '../'+name)
    assert exc.value.status_code == 404


def test_ignore_legacy_credentials_and_keep_inputs_separate(tmp_path, monkeypatch):
    root = tmp_path / 'V14'
    root.mkdir()
    monkeypatch.setattr(config, 'ROOT', root)
    monkeypatch.setattr(library, 'ROOT', root)
    monkeypatch.setattr(library, 'DATA', root / 'data')
    monkeypatch.delenv('DASHSCOPE_API_KEY', raising=False)
    monkeypatch.delenv('DASHSCOPE_BASE_URL', raising=False)
    (tmp_path/'QWENapi.csv').write_text('apiKey,fake-key', encoding='utf-8')
    with pytest.raises(ValueError, match='DASHSCOPE_API_KEY'):
        config.credentials()
    (root/'QWENapi.csv').write_text('apiKey,local-key', encoding='utf-8')
    with pytest.raises(ValueError, match='DASHSCOPE_API_KEY'):
        config.credentials()
    for base in (tmp_path, tmp_path/'V1', tmp_path/'V7', tmp_path/'V8', tmp_path/'V9', tmp_path/'V10', tmp_path/'V11', tmp_path/'V12', tmp_path/'V13', root):
        folder = base/'Sample 1'
        folder.mkdir(parents=True)
        (folder/'a.mp4').touch()
    seen = []
    monkeypatch.setattr(library, 'register', lambda path: seen.append(path))
    assert library.library() == []
    assert seen == []
    assert list(library.sample_videos()) == [root/'Sample 1'/'a.mp4']


@pytest.mark.skipif(os.name!='nt', reason='Windows file sharing')
def test_save_retries_brief_sharing_violation(tmp_path, monkeypatch):
    target = tmp_path / 'state.json'
    library.save(target, {'status':'queued'})
    replace = os.replace
    attempts = []

    def flaky(src, dst):
        attempts.append(src)
        if len(attempts) == 1:
            assert library.load(dst)['status'] == 'queued'
            raise PermissionError('File is being read')
        return replace(src, dst)

    monkeypatch.setattr(os, 'replace', flaky)
    library.save(target, {'status':'running'})
    assert len(attempts) == 2
    assert library.load(target)['status'] == 'running'
    assert not list(tmp_path.glob('*.tmp'))

