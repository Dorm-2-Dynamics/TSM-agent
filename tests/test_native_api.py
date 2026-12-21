"""Wire formats for native vision APIs, using no SDK, provider or user data."""
import json

import pytest

from core.native_api import build_request, parse_reply


BASE = 'https://api.example.invalid/v1'
SYSTEM = 'Return JSON.'
KEY = 'temporary-header-value'
PAYLOAD = [
    {'type': 'text', 'text': 'V1 at 1 s'},
    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,YQ=='}},
    {'type': 'text', 'text': 'V2 at 2 s'},
    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,Yg=='}},
    {'type': 'text', 'text': 'Correct the JSON.'},
]
PROVIDERS = ('gemini', 'anthropic', 'ollama', 'responses')


@pytest.mark.parametrize('provider', PROVIDERS)
def test_native_images_keep_evidence_order_and_headers_private(provider):
    model = 'models/vision-1.5' if provider == 'gemini' else 'vision-1.5'
    url, headers, body = build_request(provider, BASE, model, KEY, SYSTEM, PAYLOAD)
    assert KEY not in url and KEY not in json.dumps(body)
    assert headers['Content-Type'] == 'application/json'
    if provider == 'gemini':
        assert url == BASE + '/models/vision-1.5:generateContent'
        assert headers['x-goog-api-key'] == KEY
        assert body['systemInstruction']['parts'][0]['text'] == SYSTEM
        assert body['generationConfig']['responseMimeType'] == 'application/json'
        parts = body['contents'][0]['parts']
        assert parts[1]['inlineData'] == {'mimeType':'image/jpeg', 'data':'YQ=='}
        assert parts[3]['inlineData']['data'] == 'Yg=='
    elif provider == 'anthropic':
        assert url == BASE + '/messages' and headers['x-api-key'] == KEY
        assert headers['anthropic-version'] == '2023-06-01'
        assert body['system'] == SYSTEM and body['max_tokens'] > 0
        parts = body['messages'][0]['content']
        assert parts[1]['source'] == {'type':'base64', 'media_type':'image/jpeg', 'data':'YQ=='}
        assert parts[3]['source']['data'] == 'Yg=='
    elif provider == 'ollama':
        assert url == BASE + '/chat' and headers['Authorization'] == 'Bearer ' + KEY
        assert body['stream'] is False and body['format'] == 'json'
        assert body['messages'][0] == {'role':'system', 'content':SYSTEM}
        user = body['messages'][1]
        assert user['images'] == ['YQ==', 'Yg==']
        assert user['content'].splitlines() == ['V1 at 1 s', '[Image 1]', 'V2 at 2 s', '[Image 2]', 'Correct the JSON.']
        return
    else:
        assert url == BASE + '/responses' and headers['Authorization'] == 'Bearer ' + KEY
        assert body['store'] is False and body['instructions'] == SYSTEM
        assert body['text']['format'] == {'type':'json_object'}
        parts = body['input'][0]['content']
        assert parts[1] == {'type':'input_image', 'image_url':PAYLOAD[1]['image_url']['url']}
        assert parts[3]['image_url'] == PAYLOAD[3]['image_url']['url']
    assert [part['text'] for part in parts[::2]] == [part['text'] for part in PAYLOAD[::2]]


@pytest.mark.parametrize('provider', PROVIDERS)
def test_plain_text_fallback_without_key(provider):
    _, headers, body = build_request(provider, BASE, 'vision', '', SYSTEM, PAYLOAD[:1], json_mode=False)
    assert {'Authorization', 'x-api-key', 'x-goog-api-key'}.isdisjoint(headers)
    assert {'format', 'generationConfig', 'text'}.isdisjoint(body)
    assert 'V1 at 1 s' in json.dumps(body)
    if provider == 'ollama':
        assert 'images' not in body['messages'][1]


@pytest.mark.parametrize('model', ['../anything', 'models/', 'model?key=value', 'models/x:other', 'secret#data'])
def test_gemini_model_is_a_single_path_segment(model):
    with pytest.raises(ValueError, match='model ID'):
        build_request('gemini', BASE, model, KEY, SYSTEM, PAYLOAD)


@pytest.mark.parametrize('provider,reply', [
    ('gemini', {'candidates':[{'finishReason':'STOP', 'content':{'parts':[
        {'thought':True, 'text':'private'}, {'text':'{'}, {'text':'}'}]}}],
        'usageMetadata':{'promptTokenCount':22, 'candidatesTokenCount':3}}),
    ('anthropic', {'stop_reason':'end_turn', 'content':[
        {'type':'thinking', 'thinking':'private'}, {'type':'text', 'text':'{}'}],
        'usage':{'input_tokens':22, 'output_tokens':3}}),
    ('ollama', {'done':True, 'done_reason':'stop', 'message':{'content':'{}', 'thinking':'private'},
                'prompt_eval_count':22, 'eval_count':3}),
    ('responses', {'status':'completed', 'output':[
        {'type':'reasoning', 'summary':'private'},
        {'type':'message', 'phase':'commentary', 'content':[{'type':'output_text', 'text':'private'}]},
        {'type':'message', 'role':'assistant', 'content':[{'type':'output_text', 'text':'{}'}]}],
        'usage':{'input_tokens':22, 'output_tokens':3}}),
])
def test_only_final_text_is_returned(provider, reply):
    assert parse_reply(provider, reply) == ('{}', 22, 3)
    minimal = {k:v for k,v in reply.items() if k not in ('usage', 'usageMetadata', 'prompt_eval_count', 'eval_count')}
    assert parse_reply(provider, minimal) == ('{}', 0, 0)


@pytest.mark.parametrize('provider,reply', [
    ('gemini', {'promptFeedback':{'blockReason':'private'}}),
    ('gemini', {'candidates':[{'finishReason':'MAX_TOKENS', 'content':{'parts':[{'text':'private'}]}}]}),
    ('gemini', {'candidates':[{'content':{'parts':[{'text':'private', 'thought':True}]}}]}),
    ('anthropic', {'stop_reason':'refusal', 'content':[{'type':'text', 'text':'private'}]}),
    ('anthropic', {'stop_reason':'max_tokens', 'content':[{'type':'text', 'text':'private'}]}),
    ('ollama', {'done':False, 'message':{'content':'private'}}),
    ('ollama', {'done_reason':'length', 'message':{'content':'private'}}),
    ('responses', {'status':'incomplete', 'output':[{'type':'message', 'content':[{'type':'output_text','text':'private'}]}]}),
    ('responses', {'output':[{'type':'message', 'content':[{'type':'refusal','refusal':'private'}]}]}),
    ('responses', {'output':[{'type':'message', 'content':None}]}),
    ('responses', {'error':{'message':'private'}}),
])
def test_invalid_output_never_echoes_remote_data(provider, reply):
    with pytest.raises(ValueError) as err:
        parse_reply(provider, reply)
    assert 'private' not in str(err.value)
