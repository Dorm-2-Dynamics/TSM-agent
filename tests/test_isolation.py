"""Job boundaries under real asyncio cancellation, without network access."""
import asyncio
import threading
from types import SimpleNamespace

import av
import pytest
from PIL import Image

from agents import sampling
from core import config, jobs, qwen_client
from tools import media


def test_parallel_jobs_on_same_video_have_separate_frames_and_clients(tmp_path, monkeypatch):
    path = tmp_path/'same.mp4'
    path.touch()
    for module in (config, jobs):
        monkeypatch.setattr(module, 'DATA', tmp_path/'data')
        monkeypatch.setattr(module, 'OUTPUT', tmp_path/'outputs')
    monkeypatch.setattr(jobs, 'lookup', lambda vid: ({'video': dict(id=vid, duration=1)}, path))
    monkeypatch.setattr(jobs, 'export_bundle', lambda *args: None)
    monkeypatch.setattr(media, 'probe', lambda p: dict(duration=1, rotation=0))
    decoding = threading.Barrier(2, timeout=5)

    def decode(*args):
        # Both samplers must be able to decode even with identical inputs.
        decoding.wait()
        yield 0, av.VideoFrame.from_image(Image.new('RGB', (64, 64)))

    monkeypatch.setattr(media, '_decode', decode)
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    monkeypatch.setattr(qwen_client, 'credentials', lambda: config.make_access(config.PROVIDERS, provider='compatible', model='demo-vision', endpoint='https://example.invalid/v1', key='test'))
    clients, requests = [], []

    async def run():
        ready, finish = asyncio.Event(), asyncio.Event()

        def client(**kwargs):
            http = kwargs['http_client']
            clients.append(http)

            async def create(**args):
                requests.append(args['messages'])
                if len(requests) == 2:
                    ready.set()
                await finish.wait()
                message = SimpleNamespace(content=(
                    '{"tasks":[{"name":"Move objects","description":"Move objects","stages":['
                    '{"name":"Pick up","goal":"Pick up","ends":{"V1":1},"modes":['
                    '{"name":"One hand","description":"One hand","ids":["V1"]}]}]}]}'))
                return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=message)])

            chat = SimpleNamespace(completions=SimpleNamespace(create=create))
            return SimpleNamespace(chat=chat, close=http.aclose)

        monkeypatch.setattr(qwen_client.openai, 'AsyncOpenAI', client)
        first, second = [asyncio.create_task(jobs.run(jobs.new_job(name, ['v'], strategy='baseline')))
                         for name in ['Task A', 'Task B']]
        try:
            await asyncio.wait_for(ready.wait(), timeout=10)
            assert len(clients) == 2 and clients[0] is not clients[1]
            assert len(requests) == 2 and requests[0] == requests[1]
            assert [m['role'] for m in requests[0]] == ['system', 'user']
            assert len(list(config.DATA.glob('frames-*/*/*.jpg'))) == 2
            first.cancel()
            assert (await first)['status'] == 'cancelled'
            assert sum(http.is_closed for http in clients) == 1
            assert len(list(config.DATA.glob('frames-*/*/*.jpg'))) == 1
        finally:
            finish.set()
        completed = await second
        assert completed['status'] == 'completed', completed['error']
        assert completed['usage']['calls'] == 1
        assert all(http.is_closed for http in clients)
        assert not list(config.DATA.glob('frames-*'))

    asyncio.run(run())


def test_repeated_cancellation_drains_decoder_before_workspace_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    started, release = threading.Event(), threading.Event()
    written = []

    def decode(path, folder, *args):
        started.set()
        assert release.wait(timeout=5)
        frame = folder/'late.jpg'
        frame.write_bytes(b'frame')
        written.append(frame)

    monkeypatch.setattr(sampling, 'sample_frames', decode)

    @sampling.temporary_frames
    async def capture(*, frame_dir):
        await sampling.sample('input.mp4', frame_dir, 0, 1, 1, 64)

    async def run():
        task = asyncio.create_task(capture())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(written) == 1 and not written[0].parent.exists()

    asyncio.run(run())
