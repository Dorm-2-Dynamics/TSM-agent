"""Language and data-boundary checks for the distributed English workbench."""
import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import library, qwen_client


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('role', sorted(p.stem for p in (ROOT / 'prompts').glob('*.md')))
def test_sdk_requests_english_text_without_rewriting_input(role, monkeypatch):
    """Inspect both SDK attempts, including the message appended after a malformed reply."""
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    model = qwen_client.Qwen()
    attempts = []
    evidence = {'id': 'V1', 'annotation': 'pièce A / boîte B'}

    async def create(**request):
        system, user = request['messages']
        assert system['role'] == 'system' and user['role'] == 'user'
        template = (ROOT / 'prompts' / f'{role}.md').read_text(encoding='utf-8')
        assert system['content'].startswith(template)
        assert 'in English' in system['content'][len(template):]
        assert 'identifiers' in system['content'][len(template):]
        assert json.loads(user['content'][0]['text']) == evidence
        attempts.append(len(user['content']))
        if len(attempts) == 2:
            assert 'validation failed' in user['content'][1]['text']
            assert 'JSON object' in user['content'][1]['text']
        reply = '[]' if len(attempts) == 1 else '{"ok":true}'
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert asyncio.run(model.ask(role, evidence)) == {'ok': True}
    assert attempts == [1, 2]


@pytest.mark.parametrize('layout', ['Sample/{}', 'Sample {}'])
def test_samples_are_only_discovered_on_explicit_request(monkeypatch, tmp_path, layout):
    monkeypatch.setattr(library, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(library, 'ROOT', tmp_path)
    monkeypatch.setattr(library, 'probe', lambda _: pytest.fail('Web library opened a sample video'))
    for number in (1, 2):
        folder = tmp_path / layout.format(number)
        folder.mkdir(parents=True)
        (folder / 'input.mp4').touch()
        (folder / 'unrelated.txt').touch()
    assert library.library() == []
    assert not (tmp_path/'data'/'library').exists()
    assert list(library.sample_videos()) == [tmp_path/layout.format(n)/'input.mp4' for n in (1, 2)]


def test_sample_discovery_stays_in_numbered_project_folders(monkeypatch, tmp_path):
    root = tmp_path / 'V14'
    monkeypatch.setattr(library, 'ROOT', root)
    for folder in ('Sample/1', 'Sample 1', 'V14/Sample/Private', 'V14/Sample/2/Other',
                   'V14/Sample/1-backup', 'V14/Sample 1 old', 'V14/Sample'):
        path = tmp_path / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / 'private.mp4').touch()
    assert not list(library.sample_videos())


def test_observe_batch_handles_missing_samples(monkeypatch, tmp_path, capsys):
    from core import config
    from tools import observe_batch

    monkeypatch.setattr(config, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(library, 'ROOT', tmp_path)
    monkeypatch.setattr(observe_batch, 'Qwen', lambda: pytest.fail('Unexpected model client'))
    assert asyncio.run(observe_batch.run()) == 1
    assert 'No sample videos found' in capsys.readouterr().err


def test_shipped_interface_and_report_templates_use_english():
    paths = [
        ROOT / 'frontend/index.html',
        ROOT / 'frontend/dist/index.html',
        ROOT / 'tools/flow.html',
        ROOT / 'tools/exporter.py',
        ROOT / 'frontend/dist/app.js',
        *sorted((ROOT / 'frontend/src').glob('*.tsx')),
    ]
    for path in paths:
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'[\u3400-\u9fff]|zh[-_]CN', text, re.IGNORECASE), path.name
        if path.suffix == '.html':
            assert '<html lang="en">' in text
    bundle = (ROOT / 'frontend/dist/app.js').read_text(encoding='utf-8')
    assert 'Start analysis' in bundle and 'Delete job' in bundle
