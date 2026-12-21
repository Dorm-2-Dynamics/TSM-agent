"""Run uploads, sampling, analysis and exports with only the HTTP transport replaced."""
import base64
from io import BytesIO
import json

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest

from core import config, jobs, library
from server import app as api
from test_app import generated_video, wait


MODEL = 'fixture-vision-01'
SECRET = 'wire-test-value-only'


def scripted_answers():
    group = [dict(name='Straight', description='Move vertically.', ids=['V1'])]
    stages = [dict(name='Lift', goal='Raise the object.'),
              dict(name='Lower', goal='Return the object.')]
    direct = [dict(s, ends={'V1':i}, modes=group) for i, s in enumerate(stages, 1)]
    aligned = [dict(s, through={'V1':f'E{i}'}) for i, s in enumerate(stages, 1)]
    task = dict(name='Move an object', description='Lift and lower the object.')
    events = [dict(start=i, end=i+1, action=s['name'], before='Before', after='After',
                   uncertain=False) for i, s in enumerate(stages)]
    return dict(
        baseline=dict(tasks=[dict(task, stages=direct)]),
        observer=dict(task=task['name'], events=events),
        stage=dict(tasks=[dict(task, stages=aligned)]),
        mode=dict(groups={'S1':group, 'S2':group}),
        verifier=dict(reviews=[], warnings=[], revision=''),
        split_review=dict(summary='All changes are represented.', proposals=[]),
        mode_review=dict(summary='The movements have opposite directions.', proposals=[]),
        mode_profile=dict(profiles={mid:dict(progress_before='Before', progress_after='After',
                          functional_goal='Move', dynamics='Vertical', prerequisites=[], effects=[],
                          constraints=[], remaining_goals=[], uncertainty='') for mid in ('M1','M2')}),
        global_candidates=dict(summary='The effects differ.', groups=[]),
    )


def response_body(provider, text):
    if provider == 'gemini':
        return dict(candidates=[dict(content=dict(parts=[dict(text=text)]), finishReason='STOP')])
    if provider == 'anthropic':
        return dict(content=[dict(type='text', text=text)], stop_reason='end_turn')
    if provider == 'responses':
        return dict(status='completed', output=[dict(type='message', role='assistant',
                    content=[dict(type='output_text', text=text)])])
    if provider == 'ollama':
        return dict(message=dict(content=text, role='assistant'), done=True)
    return dict(id='fixture-response', object='chat.completion', created=0, model=MODEL,
                choices=[dict(index=0, finish_reason='stop', message=dict(role='assistant', content=text))])


def image_data(provider, body):
    """Extract the original JPEG from each wire protocol."""
    if provider == 'gemini':
        return [p['inlineData']['data'] for p in body['contents'][0]['parts'] if 'inlineData' in p]
    if provider == 'anthropic':
        return [p['source']['data'] for p in body['messages'][0]['content'] if p['type'] == 'image']
    if provider == 'ollama':
        return [jpeg for msg in body['messages'] for jpeg in msg.get('images', [])]
    if provider == 'responses':
        urls = [p['image_url'] for p in body['input'][0]['content'] if p['type'] == 'input_image']
    else:
        urls = [p['image_url']['url'] for p in body['messages'][-1]['content'] if p['type'] == 'image_url']
    assert all(url.startswith('data:image/jpeg;base64,') for url in urls)
    return [url.split(',', 1)[1] for url in urls]


@pytest.mark.parametrize('provider', list(config.PROVIDERS))
@pytest.mark.parametrize('strategy', ['baseline', 'lite', 'full'])
def test_provider_upload_to_report(tmp_path, monkeypatch, provider, strategy):
    for module in (config, jobs, library, api):
        monkeypatch.setattr(module, 'DATA', tmp_path/'data')
    monkeypatch.setattr(jobs, 'OUTPUT', tmp_path/'results')
    monkeypatch.setattr(library, 'ROOT', tmp_path)
    answers = scripted_answers()
    prompts = {role:(config.ROOT/'prompts'/f'{role}.md').read_text('utf-8').strip() for role in answers}
    sent = []

    async def respond(self, request):
        body = json.loads(await request.aread())
        serialized = json.dumps(body, ensure_ascii=False)
        role, = [r for r, prompt in prompts.items() if json.dumps(prompt, ensure_ascii=False)[1:-1] in serialized]
        sent.append((role, request, body))
        return httpx.Response(200, json=response_body(provider, json.dumps(answers[role])))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', respond)
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    settings = dict(provider=provider, model=MODEL, api_key=SECRET)
    if provider == 'compatible':
        settings['endpoint'] = 'https://example.invalid/v1'
    with TestClient(api.app) as client:
        saved = client.post('/api/credentials', json=settings)
        assert saved.status_code == 200 and SECRET not in saved.text
        status = saved.json()
        assert status['provider'] == provider and status['model'] == MODEL
        assert not sent  # Saving settings must never initiate inference.
        video = generated_video(tmp_path/'input.mp4')
        upload = client.post('/api/upload', files={'files':('private-input.mp4', video, 'video/mp4')})
        vid = upload.json()['videos'][0]['id']
        started = client.post('/api/jobs', json=dict(video_ids=[vid], strategy=strategy))
        assert started.status_code == 200
        jid = started.json()['id']
        job = wait(client, jid)
        assert job['result']['model'] == MODEL
        assert len(job['result']['tasks'][0]['stages']) == 2
        expected = {
            'baseline': {'baseline'},
            'lite': {'observer', 'stage', 'mode'},
            'full': set(answers) - {'baseline'},
        }[strategy]
        assert job['result']['provider'] == provider
        assert {role for role, _, _ in sent} == expected
        assert job['usage']['calls'] == len(sent) == len(expected)
        assert SECRET not in json.dumps(job)
        for name in ('usage.json', 'tsm.json', 'report.html', 'segments.csv'):
            download = client.get(f'/api/jobs/{jid}/files/{name}')
            assert download.status_code == 200
            assert SECRET not in download.text
            assert 'cost_cny' not in download.text and 'Estimated cost' not in download.text
            if name in ('tsm.json', 'report.html'):
                assert MODEL in download.text

    for role, request, body in sent:
        assert request.method == 'POST'
        assert str(request.url).startswith(status['endpoint'].rstrip('/') + '/')
        if provider == 'gemini':
            assert request.headers['x-goog-api-key'] == SECRET
            assert request.url.path.endswith(f'/models/{MODEL}:generateContent')
        else:
            assert body['model'] == MODEL
            if provider == 'anthropic':
                assert request.headers['x-api-key'] == SECRET
            else:
                assert request.headers['authorization'] == 'Bearer ' + SECRET
            suffix = {'responses':'/responses', 'anthropic':'/messages', 'ollama':'/chat'}
            assert request.url.path.endswith(suffix.get(provider, '/chat/completions'))
        if provider == 'compatible':
            assert request.url.host == 'example.invalid'
        serialized = json.dumps(body)
        assert SECRET not in serialized and SECRET not in str(request.url)
        assert 'private-input.mp4' not in serialized
        if provider != 'qwen':
            assert 'enable_thinking' not in serialized and 'thinking_budget' not in serialized
        if role in {'baseline', 'observer', 'stage', 'mode', 'verifier'}:
            images = image_data(provider, body)
            assert images
            with Image.open(BytesIO(base64.b64decode(images[0], validate=True))) as sample:
                assert sample.format == 'JPEG'
                sample.verify()
    assert all(SECRET.encode() not in path.read_bytes() for path in tmp_path.rglob('*') if path.is_file())
