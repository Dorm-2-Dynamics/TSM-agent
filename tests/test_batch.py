"""The CLI runs separate inputs concurrently unless --combine is explicit."""
import asyncio
import sys
from types import SimpleNamespace

import pytest

import core.jobs
import main


@pytest.mark.parametrize("combine", [False, True])
def test_batch_parallel_limit_and_combine(tmp_path, monkeypatch, combine):
    inputs = [tmp_path / f"case{i}.mp4" for i in range(4)]
    for video in inputs:
        video.touch()
    monkeypatch.setitem(main.CFG, 'max_parallel_jobs', 2)
    monkeypatch.setattr(main, 'register', lambda p: {'id': p.stem})
    monkeypatch.setattr(core.jobs, 'DATA', tmp_path/'data')
    monkeypatch.setattr(core.jobs, 'lookup', lambda vid: None)
    monkeypatch.setattr(main, 'directory', lambda job: tmp_path)
    live = peak = 0
    seen = []

    async def run(job, cancelled, verbose=False):
        nonlocal live, peak
        assert len(core.jobs.list_jobs()) == (1 if combine else 4)
        assert not cancelled()
        seen.append(job['video_ids'])
        live += 1
        peak = max(live, peak)
        await asyncio.sleep(0)
        live -= 1
        job['status'] = 'completed'
        core.jobs.persist(job)

    monkeypatch.setattr(main, 'run', run)
    args = SimpleNamespace(input=inputs, combine=combine, quality='standard', strategy='full', clips=False)
    assert asyncio.run(main.batch(args)) == 0
    assert peak == (1 if combine else 2)
    assert seen == ([[v.stem for v in inputs]] if combine else [[v.stem] for v in inputs])
    assert all('cli_stop_token' not in job for job in core.jobs.list_jobs())
    assert all(job['max_depth'] == main.CFG['max_depth'] for job in core.jobs.list_jobs())


@pytest.mark.parametrize('strategy,expected', [('full', 16), ('lite', 1), ('baseline', 1)])
def test_max_depth_for_every_input(tmp_path, monkeypatch, strategy, expected):
    paths = [tmp_path/'left.mp4', tmp_path/'right.mp4']
    for path in paths:
        path.touch()
    monkeypatch.setattr(sys, 'argv', ['main.py', '--input', *map(str, paths),
                                      '--strategy', strategy, '--max-depth', '16'])
    monkeypatch.setattr(main, 'register', lambda path: {'id': path.stem})
    monkeypatch.setattr(core.jobs, 'DATA', tmp_path/'data')
    monkeypatch.setattr(core.jobs, 'lookup', lambda vid: None)

    async def run(job, **kwargs):
        assert job['max_depth'] == expected
        job['status'] = 'completed'
        core.jobs.persist(job)

    monkeypatch.setattr(main, 'run', run)
    assert main.main() == 0
    assert [job['max_depth'] for job in core.jobs.list_jobs()] == [expected, expected]


@pytest.mark.parametrize('invalid', ['0', '17', '2.0', 'true'])
def test_max_depth_rejected_before_registration(monkeypatch, invalid):
    monkeypatch.setattr(sys, 'argv', ['main.py', '--input', 'unused.mp4', '--max-depth', invalid])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 2

