"""Playback metadata must not accidentally publish an uploaded recording."""
import json
from zipfile import ZipFile

import av
from PIL import Image
import pytest

from core import config
from test_exporter import example
from tools import media, pack_flows
from tools.exporter import export_bundle
from tools.refresh_flows import upgrade_upload_reports


def make_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=10)
        stream.width, stream.height, stream.pix_fmt = 160, 96, 'yuv420p'
        for i in range(20):
            frame = av.VideoFrame.from_image(Image.new('RGB', (160, 96), (10*i, 50, 90)))
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    return path


def payload(page, name):
    marker = 'dataset' if name == 'flow.html' else 'data'
    raw = page.split(f'<script type="application/json" id="{marker}">')[1].split('</script>')[0]
    return json.loads(raw)


@pytest.mark.parametrize('clips', [False, True])
def test_upload_omits_source_paths_and_full_previews(tmp_path, monkeypatch, clips):
    monkeypatch.setattr(config, 'DATA', tmp_path/'data')
    source = make_video(config.DATA/'uploads'/'internal-id.mkv')
    monkeypatch.setattr(media, 'browser_video', lambda *_: pytest.fail('Preview retained after upload'))
    out = tmp_path/'report'
    export_bundle(example(), out, {'v1':source}, clips=clips)
    for name in ('flow.html', 'report.html'):
        page = (out/name).read_text('utf-8')
        assert source.name not in page and '/uploads/' not in page
        assert 'select the original videos' in page and 'sources_available' in page
        assert 'if (clip) return clip;' in page
        data = payload(page, name)
        assert data['sources'] == ['']
        assert all(bool(row['clip']) == clips for row in data.get('segments', data.get('rows')))
    assert not (out/'flows'/'media').exists()
    assert len(list(out.rglob('*.mp4'))) == (4 if clips else 0)
    assert not list(out.rglob('*.mkv'))
    assert source.is_file()


def test_pack_does_not_bundle_reattached_uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA', tmp_path/'data')
    source = make_video(config.DATA/'uploads'/'internal-id.mkv')
    monkeypatch.setattr(pack_flows, 'lookup', lambda _: ({}, source))
    target = pack_flows.pack([example()], tmp_path/'snapshot.zip', 'Snapshots')
    with ZipFile(target) as archive:
        assert not any(name.endswith(('.mp4', '.mkv')) for name in archive.namelist())
        assert payload(archive.read('flow.html').decode(), 'flow.html')['sources'] == ['']
    assert not (config.DATA/'previews').exists()


def test_release_preserves_evidence_and_refuses_unrecognized_templates(tmp_path):
    source = make_video(tmp_path/'input.mp4')
    out = tmp_path/'report'
    export_bundle(example(), out, {'v1':source})
    original = {p.name:p.read_bytes() for p in out.glob('*.html')}
    saved = {p:p.read_bytes() for p in out.rglob('*.json')}
    assert set(upgrade_upload_reports(out, ['v1'])) == set(original)
    page = out/'flow.html'
    page.write_bytes(original[page.name] + b'<!-- custom -->')
    with pytest.raises(ValueError, match='Unrecognized'):
        upgrade_upload_reports(out, ['v1'], write=True)
    assert (out/'report.html').read_bytes() == original['report.html']
    page.write_bytes(original[page.name])
    with pytest.raises(ValueError, match='identifiers'):
        upgrade_upload_reports(out, ['another-video'], write=True)
    assert set(upgrade_upload_reports(out, ['v1'], write=True)) == set(original)
    assert not upgrade_upload_reports(out, ['v1'])
    for name, before in original.items():
        after = payload((out/name).read_text('utf-8'), name)
        assert after == dict(payload(before.decode(), name), sources=[''])
    assert all(p.read_bytes() == value for p, value in saved.items())
