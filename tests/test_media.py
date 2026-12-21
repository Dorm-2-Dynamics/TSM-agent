"""Small local video fixtures; no user data, models or network needed."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import av
import imageio_ffmpeg
import pytest
from PIL import Image

from tools.media import browser_video, export_clip, mode_frames, probe, sample_frames, thumbnail, thumbnails


def _ffmpeg(*args):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-y",
                    *map(str, args)], check=True)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "Test video – sample.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=16:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-c:a", "aac", path)
    return path


def test_sample_with_rotation_and_crop(source, tmp_path):
    rotated = tmp_path / "rotate.mp4"
    _ffmpeg("-display_rotation:v:0", "90", "-i", source, "-c", "copy", rotated)
    info = probe(rotated)
    assert (info["width"], info["height"], abs(info["rotation"])) == (96, 160, 90)
    frames = sample_frames(rotated, tmp_path, .5, 1.5, 4, 80)
    assert [t for t, _ in frames] == [.5, .75, 1., 1.25]
    with Image.open(frames[0][1]) as image:
        assert image.size == (48, 80)
    crop = sample_frames(rotated, tmp_path, .5, 1.5, 4, 80, [0, 0, .5, 1])
    with Image.open(crop[0][1]) as image:
        assert image.size == (24, 80)
    with pytest.raises(ValueError):
        sample_frames(rotated, tmp_path, .5, 1.5, 4, 80, [1, 0, .5, 1])


@pytest.fixture
def variable(tmp_path):
    path = tmp_path / "variable.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=100)
        stream.codec_context.max_b_frames = 0  # Keep this fixture's DTS and PTS identical.
        stream.width, stream.height = 64, 32
        stream.pix_fmt = "yuv420p"
        for t in [0, 10, 26, 37, 59, 86, 100]:
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 32), (t, 0, 0)))
            frame.pts, frame.time_base = t, Fraction(1, 100)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def test_use_pts_for_variable_frame_rate(variable, tmp_path):
    frames = sample_frames(variable, tmp_path, 0, 1, 4, 128)
    assert [t for t, _ in frames] == pytest.approx([0, .26, .59, .86])
    frames = sample_frames(variable, tmp_path, .2, .4, 30, 128)
    assert [t for t, _ in frames] == pytest.approx([.26, .37])


def test_mode_frames_vfr_nested_and_unsorted(variable, tmp_path, monkeypatch):
    expected = dict(sample_frames(variable, tmp_path, 0, 1.01, 100, 128))
    spans = [(.26, .86), (0., .26), (0., 1.01), (.26, .37), (.37, .86),
             (.3, .36), (.59, 1.), (.59, 1.), (.111, .999), (1.001, 1.009)]
    targets = [(a, b, tmp_path / f"{i}_first.jpg", tmp_path / f"{i}_last.jpg")
               for i, (a, b) in enumerate(spans)]
    # This includes exact cuts, repeated intervals, gaps and a tail past the final PTS.
    opened = []
    original_open = av.open

    def counted_open(*args, **kwargs):
        opened.append(args[0])
        return original_open(*args, **kwargs)

    monkeypatch.setattr(av, "open", counted_open)
    result = mode_frames(variable, targets, 128)
    assert len(opened) == 1
    assert result == [(.26, .59), (0., .10), (0., 1.), (.26, .26), (.37, .59),
                      (.26, .26), (.59, .86), (.59, .86), (.26, .86), (1., 1.)]
    for (_, _, first, last), (a, b) in zip(targets, result):
        assert first.read_bytes() == expected[a].read_bytes()
        assert last.read_bytes() == expected[b].read_bytes()


def test_mode_frames_rotated_and_no_new_pts(source, tmp_path):
    rotated = tmp_path / "rotate.mp4"
    _ffmpeg("-display_rotation:v:0", "90", "-i", source, "-c", "copy", rotated)
    first, last = tmp_path / "a.jpg", tmp_path / "b.jpg"
    # 1.061 is closer to the *next* frame, but 1.0 is the one still visible.
    assert mode_frames(rotated, [(1.061, 1.0625, first, last)], 80) == [(1., 1.)]
    assert first.read_bytes() == last.read_bytes()
    with Image.open(first) as image:
        assert image.size == (48, 80) and image.format == "JPEG"
    assert mode_frames(rotated, [(1.0625, 2., first, last)]) == [(1.0625, 1.9375)]
    assert first.read_bytes() != last.read_bytes()


def test_mode_frames_validate_batch_before_writing(source, tmp_path):
    first, last = tmp_path / "a.jpg", tmp_path / "b.jpg"
    assert mode_frames(source, []) == []
    for bad in [(-1, 0), (0, 0), (.1, .05), (.2, float("inf")), (float("nan"), 1)]:
        with pytest.raises(ValueError):
            mode_frames(source, [(0., .25, first, last), (*bad, first, last)])
    with pytest.raises(ValueError):
        mode_frames(source, [(0., .1, source, last)])
    assert not first.exists() and not last.exists()


def test_cache_and_thumbnails(source, tmp_path):
    def read():
        return sample_frames(source, tmp_path, 0, 2, 2, 128)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(lambda _: read(), range(2)))
    assert a == b
    stamp = a[0][1].stat().st_mtime_ns
    assert read() == a and a[0][1].stat().st_mtime_ns == stamp
    a[0][1].unlink()
    assert read() == a and a[0][1].is_file()
    shots = [(t, tmp_path / f"{i}.jpg") for i, t in enumerate([1.5, .5, .5001, 2])]
    thumbnails(source, shots, 128)
    assert shots[1][1].read_bytes() == shots[2][1].read_bytes() == a[1][1].read_bytes()
    assert shots[0][1].read_bytes() == a[3][1].read_bytes()
    final = thumbnail(source, tmp_path / "end.jpg", 2., 128)
    assert final.read_bytes() == shots[3][1].read_bytes()


def test_export_and_browser(source, tmp_path):
    assert browser_video(source, tmp_path) == source
    converted = tmp_path / "convert.mov"
    _ffmpeg("-i", source, "-c:v", "mpeg4", "-c:a", "copy", converted)
    preview = browser_video(converted, tmp_path)
    assert preview != converted and probe(preview)["codec"] == "h264"
    stamp = preview.stat().st_mtime_ns
    assert browser_video(converted, tmp_path).stat().st_mtime_ns == stamp
    clip = export_clip(source, tmp_path / "Video clip – sample.mp4", .5, 1.25)
    info = probe(clip)
    assert info["duration"] == pytest.approx(.75, abs=.063)
    assert info["codec"] == "h264" and info["audio_codec"] == "aac"
    assert (info["width"], info["height"]) == (160, 96)
    with pytest.raises(ValueError):
        export_clip(source, source, 0, .5)
    with pytest.raises(ValueError):
        export_clip(source, clip, 1.5, .5)
    assert probe(source)["duration"] == pytest.approx(2)
