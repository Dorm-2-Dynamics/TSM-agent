"""A selection is a temporary input, independent of the result's lifetime."""
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core import config, library, uploads
from server import app as api
from test_app import generated_video


def staged(store, raw, filename='video.mp4'):
    items = store.stage([SimpleNamespace(filename=filename, file=BytesIO(raw))])
    store.install(items)
    return items[0]


def test_abandonment_heartbeat_and_job_claim(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=1)
    monkeypatch.setattr(uploads, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    store = uploads.UploadStore(config.DATA)
    raw = generated_video(tmp_path/'original.mp4')
    abandoned, kept, running = [staged(store, raw) for _ in range(3)]
    claim = store.claim([running.video['id']])
    clock.now += uploads.IDLE_SECONDS - 1
    store.touch([kept.video['id']])
    clock.now += 2
    store.sweep()
    assert not abandoned.folder.exists() and kept.folder.is_dir() and running.folder.is_dir()
    clock.now += uploads.IDLE_SECONDS
    store.sweep()
    assert not kept.folder.exists() and running.folder.is_dir()
    store.finish(claim)
    assert not running.folder.exists()
    assert (tmp_path/'original.mp4').read_bytes() == raw


def test_last_reader_releases_the_directory(tmp_path):
    store = uploads.UploadStore(config.DATA)
    item = staged(store, generated_video(tmp_path/'raw.mp4'))
    vid = item.video['id']
    readers = [store.begin_read(vid) for _ in range(2)]
    store.release([vid])
    assert store.begin_read(vid) is None
    with pytest.raises(ValueError):
        library.lookup(vid)
    store.end_read(readers[0])
    assert item.folder.exists()
    store.end_read(readers[1])
    assert not item.folder.exists()


def test_server_shutdown_clears_drafts_but_keeps_cli_sources(tmp_path):
    original = tmp_path/'source.mp4'
    raw = generated_video(original)
    cli = library.register(original)
    with TestClient(api.app) as client:
        answer = client.post('/api/upload', files={'files': ('selection.mp4', raw)})
        vid = answer.json()['videos'][0]['id']
        path = library.lookup(vid)[1]
        assert path.is_file()
        assert client.post('/api/uploads/keepalive', json={'video_ids':[vid]}).is_success
        assert client.post('/api/uploads/release', json={'video_ids':[cli['id']]}).is_success
        assert client.get('/api/library').json()['groups'] == []
    assert not path.exists() and original.read_bytes() == raw
    assert library.lookup(cli['id'])[1] == original
    with TestClient(api.app) as restarted:
        assert restarted.get(f'/api/videos/{vid}/play').status_code == 400
        assert restarted.get('/api/library').json()['groups'] == []


def test_restart_only_reaps_private_staging_files_from_exited_owners(tmp_path):
    root = config.DATA/'uploads'
    dead = root / ('upload-8001-' + 'a'*32)
    active = root / ('upload-8002-' + 'c'*32)
    other = root / 'user-files'
    dead_frames = config.DATA / 'frames-8001-a1b2c3d4'
    for folder in (dead, active, other):
        folder.mkdir(parents=True)
        (folder/'source.mp4').write_bytes(b'example')
    chunk = dead_frames/('d'*24)
    chunk.mkdir(parents=True)
    (chunk/'000001.jpg').touch()
    (chunk/'times.json').touch()
    (dead/'cover.jpg').touch()
    (dead/('1'*24+'.mp4')).touch()
    store = uploads.UploadStore(config.DATA)
    store.recover(lambda info: info['owner_pid'] == 8002)
    assert not dead.exists() and not dead_frames.exists()
    assert (active/'source.mp4').is_file() and (other/'source.mp4').is_file()


@pytest.mark.parametrize('name',['broken.mp4','bad.txt'])
def test_failed_import_removes_the_entire_unpublished_batch(tmp_path, name):
    raw = generated_video(tmp_path/'source.mp4')
    with TestClient(api.app) as client:
        response = client.post('/api/upload', files=[
            ('files', ('first.mp4', raw)), ('files', (name, b'invalid'))])
        assert response.status_code == 400
        assert not api.app.state.uploads.items
        assert not list((config.DATA/'uploads').iterdir())
        assert not (config.DATA/'library').exists()
        assert (tmp_path/'source.mp4').read_bytes() == raw
