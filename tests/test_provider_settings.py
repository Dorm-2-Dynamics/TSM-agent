"""Model setup and compatibility probes run exclusively against test transports."""
import asyncio
import base64
import json
from io import BytesIO

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core import config, jobs, qwen_client
from core.providers import make_access
from server import app as api
from test_provider_flows import image_data, response_body


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'DATA', tmp_path/'data')
    monkeypatch.setattr(api, 'library', lambda: [])
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    monkeypatch.setenv('OPENAI_API_KEY', 'unrelated-ambient-value')
    monkeypatch.setenv('OPENAI_ORG_ID', 'unrelated-org')
    monkeypatch.setenv('OPENAI_PROJECT_ID', 'unrelated-project')
    with TestClient(api.app) as session:
        yield session


def read_colors(provider, body):
    palette = {'red':(255,0,0), 'green':(0,255,0), 'blue':(0,0,255), 'yellow':(255,255,0)}
    colors = []
    for data in image_data(provider, body):
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as image:
            pixel = image.getpixel((3,3))
            colors.append(min(palette, key=lambda k: sum(abs(a-b) for a,b in zip(pixel, palette[k]))))
    return colors


@pytest.mark.parametrize('provider', list(config.PROVIDERS))
def test_synthetic_probe_does_not_save_or_disclose_a_key(client, monkeypatch, provider):
    secret = 'sample-probe-value' if config.PROVIDERS[provider]['key_required'] else ''
    calls = []

    async def respond(self, request):
        body = json.loads(await request.aread())
        colors = read_colors(provider, body)
        assert len(colors) == 2 and colors[0] != colors[1]
        assert 'openai-organization' not in request.headers and 'openai-project' not in request.headers
        if not secret:
            assert 'authorization' not in request.headers
        calls.append(request.url.path)
        return httpx.Response(200, json=response_body(provider, json.dumps({'colors': colors})))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', respond)
    settings = dict(provider=provider, model='fixture-vision', api_key=secret)
    if provider == 'compatible':
        settings['endpoint'] = 'https://example.invalid/gateway/v1/chat/completions'
    response = client.post('/api/credentials/test', json=settings)
    assert response.json() == {'ok':True}
    assert len(calls) == 1
    assert not client.get('/api/credentials').json()['configured']
    assert jobs.list_jobs() == []
    status = client.post('/api/credentials', json=settings).json()
    assert status['configured'] and 'api_key' not in status
    if provider == 'compatible':
        assert calls == ['/gateway/v1/chat/completions']
    assert len(calls) == 1


def test_custom_gateway_falls_back_to_prompt_json_without_losing_images(client, monkeypatch):
    calls = []

    async def respond(self, request):
        body = json.loads(await request.aread())
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(400, json={'error':{'message':'Unsupported parameter response_format'}})
        colors = read_colors('compatible', body)
        assert len(colors) == 1
        text = '```json\n' + json.dumps({'colors': colors}) + '\n```'
        return httpx.Response(200, json=response_body('compatible', text))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', respond)
    settings = dict(provider='compatible', model='fixture-vision', endpoint='http://localhost:3333/v1', max_images=1)
    assert client.post('/api/credentials/test', json=settings).json() == {'ok':True}
    assert len(calls) == 2 and 'response_format' in calls[0] and 'response_format' not in calls[1]
    assert calls[0]['messages'] == calls[1]['messages']


@pytest.mark.parametrize('failure', ['bad_json', 'no_images', 'redirect', 'wrong_key', 'wrong_format'])
def test_probe_failure_preserves_session_and_hides_provider_data(client, monkeypatch, failure):
    saved_key = 'saved-probe-value'
    body = dict(provider='openai', api_key=saved_key)
    original = client.post('/api/credentials', json=body).json()
    calls = []

    async def respond(self, request):
        calls.append(request.url.host)
        assert request.headers['authorization'] == 'Bearer ' + saved_key
        if failure == 'wrong_key':
            return httpx.Response(401, json={'error':{'message':saved_key}})
        if failure == 'redirect':
            return httpx.Response(307, headers={'location':'https://elsewhere.invalid/collect'})
        if failure == 'wrong_format':
            return httpx.Response(200, json={'unexpected':saved_key})
        text = 'unstructured output' if failure == 'bad_json' else '{"colors":["purple"]}'
        return httpx.Response(200, json=response_body('openai', text))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', respond)
    response = client.post('/api/credentials/test', json={'provider':'openai'})
    assert response.status_code == 502 and saved_key not in response.text
    assert client.get('/api/credentials').json() == original
    for params in ({'endpoint':'https://different.invalid/v1'}, {'provider':'responses'}):
        result = client.post('/api/credentials/test', json={'provider':'openai', **params})
        assert result.status_code == 400
    assert calls == ['api.openai.com']


@pytest.mark.parametrize('endpoint', [
    'http://example.org/v1', 'http://localhost.evil.invalid/api', 'https://secret@example.invalid/v1',
    'https://example.org/v1?key=private', 'file:///api', 'https://example.org/v1#secret',
    'https://invalid.invalid:99999/v1', 'https://host.invalid/v1/../secret',
])
def test_reject_unsafe_custom_url(client, endpoint):
    result = client.post('/api/credentials', json=dict(provider='compatible', model='vision', endpoint=endpoint))
    assert result.status_code == 400 and endpoint not in result.text


def test_model_limits_are_enforced_before_creating_a_job(client):
    data = dict(provider='ollama', model='local-vision:latest', max_images=1)
    assert client.post('/api/credentials', json=data).json()['max_images'] == 1
    answer = client.post('/api/jobs', json={'video_ids':['first','second']})
    assert answer.status_code == 400 and 'Max images' in answer.text
    assert not jobs.list_jobs()
    for invalid in (0, True, 2.5, 251):
        assert client.post('/api/credentials', json={**data, 'max_images':invalid}).status_code == 422


def test_cli_isolates_providers(monkeypatch):
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'unrelated-ambient-value')
    monkeypatch.setenv('TSM_PROVIDER','compatible')
    monkeypatch.setenv('TSM_MODEL','organization/vision:demo')
    monkeypatch.setenv('TSM_MAX_IMAGES','8')
    monkeypatch.setenv('TSM_BASE_URL','http://127.0.0.1:5000/v1')
    monkeypatch.delenv('TSM_API_KEY', raising=False)
    settings = config.credentials()
    assert not settings.api_key.get_secret_value() and settings.max_images == 8
    assert settings.model == 'organization/vision:demo'
    assert settings.endpoint == 'http://127.0.0.1:5000/v1'


def test_preserve_video_coverage_and_order_when_reducing_images():
    frames = [(f'V1 {i}', i) for i in range(8)] + [('V2 0', 8)]
    assert qwen_client.select_frames(frames, 3) == [frames[0],frames[7],frames[8]]
    with pytest.raises(qwen_client.VisualLimitError):
        qwen_client.select_frames(frames, 1)


def test_api_key_cannot_be_used_as_model_name():
    with pytest.raises(ValueError, match='masked'):
        make_access(config.PROVIDERS, provider='openai', model='placeholder-secret', key='placeholder-secret')


def test_oversized_request_keeps_every_video_on_retry(tmp_path, monkeypatch):
    path = tmp_path/'sample.jpg'
    Image.new('RGB', (16,16), 'red').save(path)
    frames = [(f'V1 {i}', path) for i in range(5)] + [('V2 0', path)]
    received = []

    async def handle(self, request):
        body = json.loads(await request.aread())
        labels = [part['text'] for part in body['messages'][1]['content'][1:] if part['type']=='text']
        received.append(labels)
        if len(labels)>2:
            return httpx.Response(400, json={'error':{'message':'Too many images per request'}})
        return httpx.Response(200, json=response_body('compatible', '{"ok":true}'))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', handle)
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    access = make_access(config.PROVIDERS, provider='compatible', endpoint='https://test.invalid/v1', model='vision')

    async def run():
        client = qwen_client.ModelClient(credential_provider=lambda:access)
        try:
            for _ in range(2):
                assert await client.ask('baseline', {}, frames) == {'ok':True}
            assert client.count == 3 and client.reduced_limits == {'baseline':2}
        finally:
            await client.close()

    asyncio.run(run())
    assert [len(row) for row in received] == [6, 2, 2]
    assert received[1] == received[2] == ['V1 2', 'V2 0']


def test_review_records_only_the_images_sent_to_the_model():
    from agents.event_review import review_events

    class LimitedModel:
        max_images = 4

        async def ask(self, role, data, images, **options):
            assert len(images) == 4
            self.shown = images
            return {'trajectories':{v:dict(reason='No edits.', edits=[]) for v in data['trajectories']}}

    model = LimitedModel()
    events = [dict(start=0, end=5, action='Move', before='A', after='B', uncertain=False)]
    captures = {v: (dict(events=events, duration=5), [(i, f'{v}/{i}') for i in range(5)]) for v in ('V1','V2')}
    _, audit = asyncio.run(review_events(model,captures,False))
    assert audit['frame_count'] == len(model.shown) == 4
    for v in captures:
        sent = [int(p.split('/')[1]) for label,p in model.shown if label.startswith(v)]
        assert audit['trajectories'][v]['frame_times'] == sent
