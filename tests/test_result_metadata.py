"""Model provenance for both single-task and mixed-task analysis."""
import asyncio
from types import SimpleNamespace

import pytest

from agents import orchestrator
from core import config


@pytest.mark.parametrize("video_count", [1, 2])
def test_analysis_reports_active_client(monkeypatch, tmp_path, video_count):
    monkeypatch.setattr(config, "DATA", tmp_path)

    async def observe(*_):
        return dict(events=[dict(start=0, end=1, action="Move", before="At rest",
                                 after="At target", uncertain=False)]), [(0, "frame.jpg")]

    async def ask(role, data, frames, **kwargs):
        if role == "event_review":
            return dict(trajectories={v: dict(reason="Keep", edits=[]) for v in data["trajectories"]})
        if role == "stage":
            return dict(tasks=[dict(name=v, description="Movement", stages=[
                dict(name="Move", goal="Reach the target", through={v: "E1"})])
                for v in data["observations"]])
        assert role == "mode"
        return dict(groups={"S1": [dict(name="Move", description="Direct movement", ids=["V1"])]})

    monkeypatch.setattr(orchestrator, "observe", observe)
    client = SimpleNamespace(provider="custom", model_name="demo/vision-v2", ask=ask, usage={})
    videos = [dict(id=str(i), duration=1) for i in range(video_count)]
    job = dict(id="id", name="Demo", strategy="lite", quality="standard")
    result = asyncio.run(orchestrator.analyze(client, {v["id"]: None for v in videos}, videos, job, lambda *_: None))
    assert len(result["tasks"]) == video_count
    assert result["model"] == client.model_name
    assert result["provider"] == client.provider


def test_legacy_client_uses_defaults():
    assert orchestrator._model_metadata(SimpleNamespace()) == dict(model=config.CFG["model"], provider="qwen")
