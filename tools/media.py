"""Local-only video I/O. All times are seconds on the source presentation timeline."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import threading
from contextlib import contextmanager
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from weakref import WeakValueDictionary

import av
import imageio_ffmpeg

from core import config

# Refuse playlists and remote protocols, including URLs embedded in an upload.
_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,asf,ogg"
_OPTIONS = {"protocol_whitelist": "file", "format_whitelist": _FORMATS}
_LOCKS = WeakValueDictionary()
_LOCKS_GUARD = threading.Lock()


def is_upload(path: Path) -> bool:
    """Temporary workbench inputs must never become offline playback sources."""
    return Path(path).resolve().is_relative_to((config.DATA / "uploads").resolve())


def _cache_lock(destination: Path):
    """Only writers to the same destination compete, even for identical input videos."""
    key = destination.resolve()
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _key(path: Path, *args) -> str:
    stat = path.stat()
    spec = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, *args)
    return hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:24]


@contextmanager
def _atomic(dest: Path):
    """Never serve partial clips/JPEGs, even across interruption and retry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{uuid4().hex}{dest.suffix}")
    try:
        yield temp
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def _stream(container):
    if not container.streams.video:
        raise ValueError("The file does not contain a video track.")
    stream = container.streams.video[0]
    stream.thread_count = 3
    return stream


@lru_cache(maxsize=256)
def _inspect(path: Path, key: str) -> dict:
    with av.open(str(path), options=_OPTIONS) as container:
        stream = _stream(container)
        first = next(container.decode(stream), None)
        if first is None:
            raise ValueError("Could not decode the video.")
        w, h = first.width, first.height
        rotation = getattr(first, "rotation", None)
        if rotation is None:
            rotation = int(stream.metadata.get("rotate", 0))
        if rotation % 180:
            w, h = h, w
        duration = (float(stream.duration * stream.time_base) if stream.duration
                    else (container.duration or 0) / av.time_base)
        if duration <= 0:
            raise ValueError("Could not determine the video duration.")
        audio = container.streams.audio
        return dict(width=w, height=h, rotation=rotation, duration=duration,
                    codec=stream.codec_context.name, pixel_format=first.format.name,
                    fps=float(stream.average_rate or stream.guessed_rate or 0),
                    audio_codec=audio[0].codec_context.name if audio else None)


def probe(path: Path) -> dict:
    path = Path(path)
    return _inspect(path, _key(path)).copy()


def _decode(path, start, end, fps=None):
    """Use the first available PTS at or after each target, without frame duplication."""
    with av.open(str(path), options=_OPTIONS) as container:
        stream = _stream(container)
        origin = stream.start_time or 0
        if start > 0:
            try:
                container.seek(origin + int(start / stream.time_base), stream=stream,
                               backward=True, any_frame=False)
            except av.FFmpegError:
                # Some unindexed containers must be decoded from the beginning.
                container.seek(0)
        target = start
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - origin) * stream.time_base)
            if t >= end:
                break
            if fps is not None and t + 1e-8 < target:
                continue
            yield t, frame
            # Advance on the original grid so timestamp jitter cannot accumulate.
            if fps is not None:
                target = start + (math.floor((t - start) * fps + 1e-6) + 1) / fps


def _image(frame, width, rotation, crop=None):
    if crop:
        image = frame.to_image().rotate(rotation, expand=True)
        w, h = image.size
        x1, y1, x2, y2 = crop
        image = image.crop((int(x1 * w), int(y1 * h), math.ceil(x2 * w), math.ceil(y2 * h)))
        image.thumbnail((width, width))
    else:
        ratio = min(1.0, width / max(frame.width, frame.height))
        image = frame.to_image(width=max(1, round(frame.width * ratio)),
                               height=max(1, round(frame.height * ratio)))
        if rotation:
            image = image.rotate(rotation, expand=True)
    return image


def _save(frame, dest, width, rotation, crop=None):
    image = _image(frame, width, rotation, crop)
    with _atomic(dest) as tmp:
        image.save(tmp, "JPEG", quality=85)


def sample_frames(path: Path, cache_dir: Path, start: float, end: float,
                  fps: float, width: int, crop=None) -> list[tuple[float, Path]]:
    """Return real PTS and JPEG paths for [start, end). Crop is normalized after rotation."""
    path = Path(path)
    info = probe(path)
    if not all(map(math.isfinite, (start, end, fps))) or fps <= 0 or width < 1:
        raise ValueError("Invalid frame sampling parameters.")
    end = min(end, info["duration"])
    if not 0 <= start < end:
        raise ValueError("The sampling interval falls outside the video.")
    if crop is not None:
        x1, y1, x2, y2 = map(float, crop)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Specify the crop using normalized coordinates for its top-left and bottom-right corners.")
        crop = (x1, y1, x2, y2)
    key = _key(path, "frames-v1", start, end, fps, width, crop)
    folder = Path(cache_dir) / key
    index = folder / "times.json"
    with _cache_lock(index):
        if index.is_file():
            try:
                times = json.loads(index.read_text(encoding="utf-8"))
                hits = [(float(t), folder / f"{i:06}.jpg") for i, t in enumerate(times)]
                if hits and all(p.is_file() and p.stat().st_size for _, p in hits):
                    return hits
            except (OSError, TypeError, ValueError):
                pass
        result = []
        for t, frame in _decode(path, start, end, fps):
            dest = folder / f"{len(result):06}.jpg"
            _save(frame, dest, width, info["rotation"], crop)
            result.append((t, dest))
        if not result:
            raise ValueError("No frames are available in this interval.")
        with _atomic(index) as tmp:
            tmp.write_text(json.dumps([t for t, _ in result]), encoding="utf-8")
        return result


def thumbnail(path: Path, dest: Path, at: float = 0.0, width: int = 480) -> Path:
    """Extract a single frame. At the end of the video use the last available frame."""
    thumbnails(path, [(at, dest)], width)
    return Path(dest)


def thumbnails(path: Path, targets: list[tuple[float, Path]], width: int = 480) -> None:
    """Write evidence JPEGs in one forward decoding pass per video."""
    if not targets:
        return
    path = Path(path)
    info = probe(path)
    pending = sorted(((t, Path(p)) for t, p in targets), key=lambda v: v[0], reverse=True)
    for t, dest in pending:
        if not math.isfinite(t) or t < 0 or width < 1 or path.resolve() == dest.resolve():
            raise ValueError("Invalid thumbnail parameters.")
    start = min(pending[-1][0], info["duration"])
    previous = None
    previous_time = -math.inf
    for t, frame in _decode(path, max(0, start - 0.5), math.inf):
        while pending and t >= pending[-1][0] - 1e-8:
            at, dest = pending.pop()
            # Millisecond timestamps in model output can round slightly past the original PTS.
            nearest = previous if at - previous_time < t - at else frame
            _save(nearest, dest, width, info["rotation"])
        if not pending:
            return
        previous, previous_time = frame, t
    if previous is None:
        raise ValueError("Could not extract the thumbnail.")
    for _, dest in pending:
        _save(previous, dest, width, info["rotation"])


def mode_frames(path: Path, targets: list[tuple[float, float, Path, Path]],
                width: int = 560) -> list[tuple[float, float]]:
    """Save the first and last presented frames in each [start, end), in one pass.

    Return their actual timestamps in input order. An interval entirely between
    two frames uses the still-visible previous frame twice, retaining its PTS.
    """
    if not targets:
        return []
    path = Path(path).resolve()
    pending = []
    times = [[0.0, 0.0] for _ in targets]
    for i, (start, end, first, last) in enumerate(targets):
        if not 0 <= start < end or not math.isfinite(end) or width < 1:
            raise ValueError("Invalid mode interval or image dimensions.")
        for side, (at, dest) in enumerate(((start, first), (end, last))):
            dest = Path(dest)
            if dest.resolve() == path:
                raise ValueError("Choose a different output path to avoid overwriting the source video.")
            pending.append((at, i, side, dest))
    pending.sort(reverse=True)

    # Multiple nested or overlapping intervals may reference the same frame.
    # Only two decoded frames are ever needed to resolve a boundary.
    @lru_cache(maxsize=2)
    def encode(frame):
        rotation = getattr(frame, "rotation", None)
        if rotation is None:
            rotation = probe(path)["rotation"]
        buf = BytesIO()
        _image(frame, width, rotation).save(buf, "JPEG", quality=85)
        return buf.getvalue()

    def emit(index, side, dest, sample):
        stamp, frame = sample
        with _atomic(dest) as tmp:
            tmp.write_bytes(encode(frame))
        times[index][side] = stamp

    previous = None
    for current in _decode(path, pending[-1][0], math.inf):
        t = current[0]
        while pending and pending[-1][0] <= t:
            _, i, side, dest = pending.pop()
            # At an exact cut the new frame opens the next interval and
            # its predecessor closes the old one. Never round the source PTS.
            use_previous = side == 1 or t >= targets[i][1]
            emit(i, side, dest, previous if use_previous and previous else current)
        if not pending:
            break
        previous = current
    if pending and previous is None:
        raise ValueError("Could not extract the frames at the mode boundaries.")
    for _, i, side, dest in pending:
        emit(i, side, dest, previous)
    return [(first, last) for first, last in times]


def _transcode(path, dest, start, end, preview=False):
    if path.resolve() == dest.resolve():
        raise ValueError("Choose a different output path to avoid overwriting the source video.")
    vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    if preview:
        vf = "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease," + vf
    with _atomic(dest) as tmp:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
            "-protocol_whitelist", "file", "-format_whitelist", _FORMATS,
            "-threads", "3", "-ss", f"{start:.8f}", "-i", str(path.resolve()),
            "-t", f"{end-start:.8f}", "-map", "0:v:0", "-map", "0:a:0?",
            "-map_metadata", "-1", "-map_chapters", "-1", "-vf", vf,
            "-c:v", "libx264", "-threads", "3", "-pix_fmt", "yuv420p",
            "-preset", "veryfast", "-crf", "24" if preview else "18",
            "-fps_mode", "vfr", "-enc_time_base:v", "demux", "-c:a", "aac",
            "-movflags", "+faststart",
            "-f", "mp4", str(tmp.resolve()),
        ]
        result = subprocess.run(command, capture_output=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            error = result.stderr.decode("utf-8", "replace")[-600:]
            raise ValueError(f"Video transcoding failed. {error}")
        probe(tmp)  # ffmpeg can return success for a range containing zero frames.
    return dest


def export_clip(path: Path, dest: Path, start: float, end: float) -> Path:
    path, dest = Path(path), Path(dest)
    duration = probe(path)["duration"]
    if not math.isfinite(end) or not 0 <= start < min(end, duration):
        raise ValueError("Invalid clip interval.")
    return _transcode(path, dest, start, min(end, duration))


def browser_video(path: Path, cache_dir: Path) -> Path:
    path = Path(path)
    info = probe(path)
    if (path.suffix.lower() == ".mp4" and info["codec"] == "h264"
            and info["pixel_format"] in ("yuv420p", "yuvj420p")
            and info["audio_codec"] in (None, "aac", "mp3")):
        return path
    key = _key(path, "preview-v2")
    dest = Path(cache_dir) / f"{key}.mp4"
    with _cache_lock(dest):
        if not dest.is_file() or not dest.stat().st_size:
            _transcode(path, dest, 0, info["duration"], preview=True)
    return dest
