"""Exercise key setup, job isolation and shutdown without a network connection."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import openai
import pytest

from core import config, jobs, qwen_client
from server import app as api


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'cli-only-test-value')
    monkeypatch.setenv('DASHSCOPE_BASE_URL', 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1')
    monkeypatch.setattr(api, 'library', lambda: [])
    monkeypatch.setattr(jobs, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(jobs, 'OUTPUT', tmp_path / 'outputs')
    monkeypatch.setattr(jobs, 'lookup', lambda vid: ({'video': dict(id=vid, duration=1)}, tmp_path/'video.mp4'))
    return tmp_path


def test_workbench_starts_empty_replaces_clears_and_forgets(workspace, caplog):
    url = '/api/credentials'
    first, second = 'temporary-test-value', 'second-test-value'
    empty = dict(configured=False, endpoint=config.DEFAULT_ENDPOINT, provider='qwen', model=config.CFG['model'], max_images=250)
    with TestClient(api.app) as client:
        assert client.get(url).json() == empty
        assert not client.get('/api/library').json()['configured']
        assert client.post('/api/jobs', json={'video_ids':['v']}).status_code == 400
        assert not jobs.list_jobs()
        endpoint = 'https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'
        response = client.post(url, json={'api_key':first, 'endpoint':endpoint})
        assert response.json() == {**empty, 'configured':True, 'endpoint':endpoint}
        assert api.credentials().api_key.get_secret_value() == first and api.credentials().endpoint == endpoint
        assert first not in repr(api.app.state.model_access)
        for path in (url, '/api/jobs', '/api/library', '/api/health', '/openapi.json'):
            response = client.get(path)
            assert response.status_code == 200
            assert response.headers['cache-control'] == 'no-store'
            assert first not in response.text and 'cli-only-test-value' not in response.text
        assert client.post(url, json={'api_key':second}).json() == {**empty, 'configured':True}
        assert api.credentials().api_key.get_secret_value() == second and api.credentials().endpoint == config.DEFAULT_ENDPOINT
        assert client.delete(url).json() == empty
        assert client.get(url).json() == empty
        assert client.post(url, json={'api_key':first}).status_code == 200
    with TestClient(api.app) as restarted:
        assert restarted.get(url).json() == empty
    assert config.credentials().api_key.get_secret_value() == 'cli-only-test-value'
    assert not list(workspace.iterdir())
    assert first not in caplog.text and second not in caplog.text


def test_rejected_changes_leave_the_previous_key_intact(workspace):
    url = '/api/credentials'
    marker = 'rejected-test-value'
    with TestClient(api.app) as client:
        assert client.post(url, json={'api_key':'previous-value'}).status_code == 200
        for settings in [
                {}, {'api_key':None}, {'api_key':' '}, {'api_key':{'key':marker}},
                {'api_key':'Bearer ' + marker}, {'api_key':marker + '\r\nfield'},
                {'api_key':marker, 'unexpected':marker},
                {'api_key':marker, 'endpoint':'http://dashscope.aliyuncs.com/compatible-mode/v1'},
                {'api_key':marker, 'endpoint':'https://dashscope.aliyuncs.com.example.org/compatible-mode/v1'},
                {'api_key':marker, 'endpoint':f'https://{marker}.maas.aliyuncs.com/compatible-mode/v1'},
                {'api_key':marker, 'endpoint':config.DEFAULT_ENDPOINT + '?key=' + marker}]:
            result = client.post(url, json=settings)
            assert result.status_code in (400, 422)
            assert marker not in result.text
        for headers in ({'Origin':'https://example.org'}, {'Sec-Fetch-Site':'cross-site'}):
            assert client.post(url, json={'api_key':marker}, headers=headers).status_code == 403
            assert client.delete(url, headers=headers).status_code == 403
        assert api.credentials().api_key.get_secret_value() == 'previous-value'


def test_request_id_cannot_echo_the_key():
    marker = 'abcde0f123456789'
    response = httpx.Response(400, request=httpx.Request('POST', 'https://example.invalid'),
                              headers={'x-request-id': marker})
    error = openai.BadRequestError(marker, response=response, body={'code':marker})
    assert marker not in str(qwen_client._status_error(error, 'observer', 0, marker))


def test_job_uses_only_session_key_and_never_serializes_it(workspace, monkeypatch):
    marker = 'job-private-test-value'
    calls = []
    entered, release = threading.Event(), threading.Event()
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    monkeypatch.setattr(qwen_client, 'credentials', lambda: pytest.fail('Read CLI credentials from a web job'))

    def client_factory(**options):
        calls.append((options['api_key'], options['base_url']))

        async def create(**request):
            assert marker not in json.dumps(request)
            entered.set()
            while not release.is_set():
                await asyncio.sleep(.01)
            response = httpx.Response(401, request=httpx.Request('POST', 'https://example.invalid'))
            raise openai.AuthenticationError(marker, response=response, body={'code':marker})

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                               close=options['http_client'].aclose)

    async def analyze(model, *args):
        await model.ask('observer', {})

    monkeypatch.setattr(qwen_client.openai, 'AsyncOpenAI', client_factory)
    monkeypatch.setattr(jobs, 'analyze', analyze)
    with TestClient(api.app) as client:
        assert client.post('/api/credentials', json={'api_key':marker}).status_code == 200
        result = client.post('/api/jobs', json={'video_ids':['v']})
        assert result.status_code == 200 and marker not in result.text
        path = '/api/jobs/' + result.json()['id']
        try:
            assert entered.wait(5)
            assert client.post('/api/credentials', json={'api_key':'next-value'}).status_code == 409
            assert client.delete('/api/credentials').status_code == 409
        finally:
            release.set()
        for _ in range(100):
            state = client.get(path)
            if state.json()['status'] == 'failed' and client.delete('/api/credentials').status_code == 200:
                break
            time.sleep(.02)
        else:
            pytest.fail('The simulated job did not finish.')
        assert '401' in state.json()['error'] and marker not in state.text
        assert client.post(path+'/retry').status_code == 400
        assert calls == [(marker, config.DEFAULT_ENDPOINT)]
    files = [p for p in workspace.rglob('*') if p.is_file()]
    assert files and all(marker.encode() not in path.read_bytes() for path in files)
