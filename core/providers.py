"""Session-only configuration for cloud and local multimodal endpoints."""
from dataclasses import dataclass, field
import re
from urllib.parse import urlsplit

from pydantic import SecretStr

DEFAULT_ENDPOINT = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
MAX_IMAGES = 250
CHAT = frozenset({'qwen', 'openai', 'compatible', 'openrouter'})


def catalog(default_model):
    """Presets are editable starting points. No keys or account identifiers here."""
    presets = [
        ('qwen', 'Qwen · Model Studio', DEFAULT_ENDPOINT, default_model),
        ('openai', 'OpenAI · Chat Completions', 'https://api.openai.com/v1', 'gpt-5.4-mini'),
        ('responses', 'OpenAI · Responses', 'https://api.openai.com/v1', 'gpt-5.4-mini'),
        ('openrouter', 'OpenRouter', 'https://openrouter.ai/api/v1', 'openai/gpt-5.4-mini'),
        ('gemini', 'Google Gemini', 'https://generativelanguage.googleapis.com/v1beta', 'gemini-3.6-flash'),
        ('anthropic', 'Anthropic · Claude', 'https://api.anthropic.com/v1', 'claude-sonnet-4-6'),
        ('ollama', 'Ollama', 'http://127.0.0.1:11434/api', 'gemma4'),
        ('compatible', 'Custom · OpenAI-compatible', '', ''),
    ]
    return {pid: dict(id=pid, name=name, endpoint=url, model=model,
                      key_required=pid not in {'ollama', 'compatible'})
            for pid, name, url, model in presets}


@dataclass(frozen=True, slots=True)
class ModelAccess:
    provider: str
    endpoint: str
    model: str
    api_key: SecretStr = field(repr=False)
    max_images: int = MAX_IMAGES

    def public(self):
        return dict(configured=True, provider=self.provider, model=self.model,
                    endpoint=self.endpoint, max_images=self.max_images)


def normalize_endpoint(provider, value):
    url = value.strip().rstrip('/')
    invalid = 'Enter an HTTPS base URL without credentials, query parameters or a fragment. HTTP is allowed only on localhost.'
    if len(url) > 512 or not re.fullmatch(r'[!-~]+', url) or any(c in url for c in '\\?#@%'):
        raise ValueError(invalid)
    try:
        parsed = urlsplit(url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        raise ValueError(invalid) from None
    if not host or port == 0 or parsed.netloc.endswith(':') or parsed.scheme not in ('http', 'https'):
        raise ValueError(invalid)
    if not re.fullmatch(r'[a-z0-9.-]+', host) and host != '::1':
        raise ValueError(invalid)
    if parsed.scheme == 'http' and host not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError(invalid)
    if any(part in ('.', '..') for part in parsed.path.split('/')):
        raise ValueError(invalid)
    # Also accept the full operation URL copied from a provider's example.
    suffix = {'responses':'/responses', 'anthropic':'/messages', 'ollama':'/chat',
              'gemini':'/models'}.get(provider, '/chat/completions')
    url = url.removesuffix(suffix).rstrip('/')
    if provider == 'ollama' and not urlsplit(url).path:
        url += '/api'
    if provider == 'qwen' and not re.fullmatch(
            r'https://(?:[a-z0-9-]+\.)*(?:maas|dashscope|dashscope-intl|dashscope-us)\.aliyuncs\.com/compatible-mode/v1', url):
        raise ValueError('Use an official Model Studio endpoint for Qwen. For a different host, select Custom · OpenAI-compatible.')
    return url


def make_access(presets, *, provider, key='', endpoint=None, model=None, max_images=MAX_IMAGES,
                test_session=None):
    preset = presets.get(provider)
    if not preset:
        raise ValueError('Choose a supported API format.')
    name = (preset['model'] if model is None else model).strip()
    url = normalize_endpoint(provider, preset['endpoint'] if endpoint is None else endpoint)
    if not re.fullmatch(r'[\w][\w./:+@-]{0,255}', name, re.ASCII):
        raise ValueError('Enter the model ID from your provider without spaces or URL parameters.')
    if provider == 'gemini' and not re.fullmatch(r'(?:models/)?[a-zA-Z0-9][a-zA-Z0-9._-]*', name):
        raise ValueError('Enter the Gemini model ID without a URL or additional path.')
    if type(max_images) is not int or not 1 <= max_images <= MAX_IMAGES:
        raise ValueError('Max images per request must be a whole number from 1 to 250.')
    key = key.strip()
    # Tests can use the active session only at the same destination and with
    # the same wire protocol. Saving a different destination never copies a key.
    if not key and test_session and (test_session.provider, test_session.endpoint) == (provider, url):
        key = test_session.api_key.get_secret_value()
    if key and not re.fullmatch(r'[!-~]{1,4096}', key):
        raise ValueError('Enter the API key alone, without spaces or a Bearer prefix.')
    if not key and preset['key_required']:
        raise ValueError('Enter an API key for the selected provider.')
    for value in (url, name):
        if (key and key.casefold() in value.casefold()) or re.search(r'(?i)(?:^|[/.])(?:sk-|AIza[\w-]{15})', value):
            raise ValueError('Enter the API key only in the masked field.')
    return ModelAccess(provider, url, name, SecretStr(key), max_images)
