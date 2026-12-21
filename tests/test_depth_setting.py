"""Per-task depth survives retries and revisions without changing the process default."""
import asyncio

from fastapi.testclient import TestClient
import pytest

from core import config, jobs
from server import app as api


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setenv('TSM_OFFLINE', '1')
    monkeypatch.setattr(config, 'DATA', tmp_path/'data')
    monkeypatch.setattr(jobs, 'DATA', tmp_path/'data')
    monkeypatch.setattr(jobs, 'OUTPUT', tmp_path/'outputs')
    monkeypatch.setattr(jobs, 'lookup', lambda vid: ({'video': dict(id=vid, duration=1)}, tmp_path/'v.mp4'))
    monkeypatch.setattr(api, 'credentials', lambda: config.make_access(config.PROVIDERS, provider='qwen', key='test'))
    monkeypatch.setattr(api, 'library', lambda: [])
    monkeypatch.setattr(api, 'schedule', lambda job: job)


def test_library_depth_and_retry_are_isolated(local, monkeypatch):
    with TestClient(api.app) as client:
        library = client.get('/api/library').json()
        assert library['max_depth'] == config.CFG['max_depth']
        assert library['max_depth_limit'] == 16

        def create(**params):
            response = client.post('/api/jobs', json=dict(video_ids=['v'], **params))
            assert response.status_code == 200
            return response.json()

        first = create(max_depth=16)
        second = create()
        assert first['max_depth'] == 16
        assert second['max_depth'] == library['max_depth']
        for strategy in ('lite', 'baseline'):
            assert create(strategy=strategy, max_depth=12)['max_depth'] == 1
        first['status'] = 'failed'
        jobs.persist(first)
        monkeypatch.setitem(config.CFG, 'max_depth', 2)
        retry = client.post(f"/api/jobs/{first['id']}/retry").json()
        assert retry['max_depth'] == jobs.load_job(first['id'])['max_depth'] == 16
        assert jobs.load_job(second['id'])['max_depth'] == library['max_depth']
        assert client.get('/api/library').json()['max_depth'] == create()['max_depth'] == 2
        assert config.depth_for({'strategy': 'full'}) == 2
        assert config.depth_for({'strategy': 'lite'}) == 1


def test_invalid_depth_creates_no_job(local, monkeypatch):
    monkeypatch.setattr(api, 'credentials', lambda: pytest.fail('unexpected credential lookup'))
    with TestClient(api.app) as client:
        for value in (0, -1, 17, True, False, '2', 2.0, 1.5, None):
            response = client.post('/api/jobs', json=dict(video_ids=['v'], max_depth=value))
            assert response.status_code == 422
            assert 'max_depth' in response.json()['detail']
            with pytest.raises(ValueError, match='max_depth'):
                jobs.new_job('Depth validation', ['v'], max_depth=value)
        assert jobs.list_jobs() == []


def test_one_level_rejects_rebuild_without_scheduling(local, monkeypatch):
    job = jobs.new_job('One level', ['v'], max_depth=1)
    job['status'] = 'completed'
    jobs.persist(job)
    monkeypatch.setattr(api, 'credentials', lambda: pytest.fail('unexpected credential lookup'))
    with TestClient(api.app) as client:
        response = client.post(f"/api/jobs/{job['id']}/hierarchy")
        assert response.status_code == 400 and 'Maximum depth' in response.json()['detail']
    with pytest.raises(ValueError, match='Maximum depth'):
        jobs.prepare(job, 'hierarchy')
    assert jobs.load_job(job['id'])['status'] == 'completed'


def test_rebuild_uses_saved_depth_and_exports_it(local, monkeypatch):
    async def analyze(model, sources, videos, job, log):
        return {'events': {'v': [dict(start=0, end=1)]}}

    received = []

    async def rebuild(model, result, evidence, think, *, max_depth):
        received.append((result['max_depth'], max_depth, think))
        return 1

    monkeypatch.setattr(jobs, 'analyze', analyze)
    monkeypatch.setattr(jobs, 'sample_windows', lambda *args: [])
    monkeypatch.setattr(jobs, 'rebuild', rebuild)
    monkeypatch.setattr(jobs, 'export_bundle', lambda *args: None)
    job = jobs.new_job('Custom depth', ['v'], max_depth=13)
    asyncio.run(jobs.run(job))
    assert job['status'] == 'completed', job['error']
    original = jobs.directory(job)/'tsm.json'
    monkeypatch.setitem(config.CFG, 'max_depth', 3)
    saved = jobs.load_job(job['id'])
    jobs.prepare(saved, 'hierarchy')
    asyncio.run(jobs.run(saved))
    assert saved['revision'] == 1 and not saved['error']
    assert received == [(13, 13, True)]
    assert jobs.load(original)['max_depth'] == jobs.detail(saved)['result']['max_depth'] == 13
