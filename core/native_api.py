"""Translate ordered text and image inputs without touching the network or disk."""

import re


def _parts(payload):
    """Keep evidence labels and their images in the order selected by the sampler."""
    for item in payload:
        if item['type'] == 'text':
            yield 'text', item['text']
        elif item['type'] == 'image_url':
            url = item['image_url']['url']
            match = re.fullmatch(r'data:(image/(?:jpeg|png|webp));base64,(.+)', url)
            if not match:
                raise ValueError('Expected an inline JPEG, PNG or WebP image.')
            yield 'image', (match[1], match[2])
        else:
            raise ValueError('Unsupported model input format.')


def build_request(provider: str, endpoint: str, model: str, key: str, system: str,
                  payload: list, *, json_mode: bool = True) -> tuple[str, dict, dict]:
    """Build a non-streaming request for a validated base URL."""
    headers = {'Content-Type': 'application/json'}
    if provider == 'gemini':
        name = model.removeprefix('models/')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
            raise ValueError('Use a Gemini model ID without a URL or additional path.')
        if key:
            headers['x-goog-api-key'] = key
        parts = [{'text': value} if kind == 'text' else
                 {'inlineData': {'mimeType': value[0], 'data': value[1]}}
                 for kind, value in _parts(payload)]
        body = {'systemInstruction': {'parts': [{'text': system}]},
                'contents': [{'role': 'user', 'parts': parts}]}
        if json_mode:
            body['generationConfig'] = {'responseMimeType': 'application/json'}
        return f'{endpoint}/models/{name}:generateContent', headers, body

    if provider == 'anthropic':
        headers['anthropic-version'] = '2023-06-01'
        if key:
            headers['x-api-key'] = key
        content = [{'type': 'text', 'text': value} if kind == 'text' else
                   {'type': 'image', 'source': {'type': 'base64', 'media_type': value[0], 'data': value[1]}}
                   for kind, value in _parts(payload)]
        # Messages requires an output limit. The role prompt specifies the JSON shape.
        body = {'model': model, 'max_tokens': 8192, 'system': system,
                'messages': [{'role': 'user', 'content': content}]}
        return f'{endpoint}/messages', headers, body

    if key:
        headers['Authorization'] = f'Bearer {key}'
    if provider == 'ollama':
        # Ollama keeps images separate from text. Number the references to preserve
        # the link between each timestamp and its position in the images array.
        lines, images = [], []
        for kind, value in _parts(payload):
            if kind == 'text':
                lines.append(value)
            else:
                images.append(value[1])
                lines.append(f'[Image {len(images)}]')
        user = {'role': 'user', 'content': '\n'.join(lines)}
        if images:
            user['images'] = images
        body = {'model': model, 'stream': False,
                'messages': [{'role': 'system', 'content': system}, user]}
        if json_mode:
            body['format'] = 'json'
        return f'{endpoint}/chat', headers, body

    if provider == 'responses':
        content = [{'type': 'input_text', 'text': value} if kind == 'text' else
                   {'type': 'input_image', 'image_url': f'data:{value[0]};base64,{value[1]}'}
                   for kind, value in _parts(payload)]
        body = {'model': model, 'store': False, 'instructions': system,
                'input': [{'role': 'user', 'content': content}]}
        if json_mode:
            body['text'] = {'format': {'type': 'json_object'}}
        return f'{endpoint}/responses', headers, body

    raise ValueError('Unsupported native model API.')


def _check_finish(value, *allowed):
    if value in ('MAX_TOKENS', 'max_tokens', 'length', 'model_context_window_exceeded'):
        raise ValueError('The model reached its token limit. Try fewer frames or a larger model context.')
    if value is not None and value not in allowed:
        raise ValueError('The provider blocked the request or returned an incomplete response.')


def _tokens(value):
    return value if type(value) is int and value >= 0 else 0


def parse_reply(provider: str, data: dict) -> tuple[str, int, int]:
    """Extract visible assistant text and token counts without exposing error bodies."""
    if not isinstance(data, dict) or data.get('error'):
        raise ValueError('The provider did not return a valid model response.')
    try:
        usage = data.get('usage') or {}
        counts = (usage.get('input_tokens'), usage.get('output_tokens'))
        if provider == 'gemini':
            if (data.get('promptFeedback') or {}).get('blockReason'):
                raise ValueError('Gemini blocked the input. Check the request and model settings.')
            candidate = data['candidates'][0]
            _check_finish(candidate.get('finishReason'), 'STOP')
            text = ''.join(part['text'] for part in candidate['content']['parts']
                           if not part.get('thought') and 'text' in part)
            usage = data.get('usageMetadata') or {}
            counts = (usage.get('promptTokenCount'), usage.get('candidatesTokenCount'))
        elif provider == 'anthropic':
            _check_finish(data.get('stop_reason'), 'end_turn', 'stop_sequence')
            _check_finish(data.get('role'), 'assistant')
            text = ''.join(part['text'] for part in data['content'] if part['type'] == 'text')
        elif provider == 'ollama':
            _check_finish(data.get('done_reason'), 'stop')
            if data.get('done', True) is not True:
                raise ValueError('Ollama returned an incomplete response.')
            _check_finish(data['message'].get('role'), 'assistant')
            text = data['message']['content']
            counts = (data.get('prompt_eval_count'), data.get('eval_count'))
        elif provider == 'responses':
            _check_finish(data.get('status'), 'completed')
            pieces = []
            for item in data['output']:
                if item['type'] != 'message' or item.get('phase') == 'commentary':
                    continue
                _check_finish(item.get('status'), 'completed')
                _check_finish(item.get('role'), 'assistant')
                for part in item['content']:
                    if part['type'] == 'refusal':
                        raise ValueError('The model declined the request.')
                    if part['type'] == 'output_text':
                        pieces.append(part['text'])
            text = ''.join(pieces)
        else:
            raise ValueError('Unsupported native model API.')
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ValueError('Unexpected model response. Check the selected provider and API format.') from None
    if not isinstance(text, str) or not text.strip():
        raise ValueError('The model returned no visible text. Check the model and output settings.')
    return text, _tokens(counts[0]), _tokens(counts[1])
