from hashlib import sha256
from pathlib import Path
import json
import os
import time
from uuid import uuid4
from tools.media import probe
from core.config import DATA, ROOT
from core.uploads import EXT, temporary_row


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.'+uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')
        # On Windows the other process may be reading this record for the sidebar.
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if os.name != 'nt' or attempt == 4:
                    raise
                time.sleep(.005 * 2**attempt)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text('utf-8'))


def register(path, name=None, group=None):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in EXT:
        raise ValueError('Unsupported video format.')
    stat = path.stat()
    signature = f'{path}|{stat.st_size}|{stat.st_mtime_ns}'
    code = sha256(signature.encode()).hexdigest()[:16]
    file = DATA/'library'/f'{code}.json'
    if file.exists():
        return load(file)['video']
    info = probe(path)
    video = dict(id=code, name=name or path.name, duration=round(info['duration'],4),
                 width=info['width'], height=info['height'], fps=round(info['fps'],4))
    if group is None and path.parent.parent == ROOT / 'Sample' and path.parent.name.isdecimal():
        group = f'Sample {path.parent.name}'
    save(file,dict(video=video,path=str(path),group=group or path.parent.name, size=stat.st_size,mtime=stat.st_mtime_ns))
    return video


def lookup(vid):
    if len(vid)!=16 or any(c not in '0123456789abcdef' for c in vid):
        raise ValueError('Invalid video ID.')
    row = temporary_row(DATA, vid)
    if row is None:
        f = DATA/'library'/f'{vid}.json'
        if not f.exists():
            raise ValueError('Video not found. Select the original file again.')
        row = load(f)
        if Path(row['path']).resolve().is_relative_to((DATA/'uploads').resolve()):
            raise ValueError('This temporary upload has expired. Select the original file again.')
    path = Path(row['path'])
    if not path.is_file() or path.stat().st_mtime_ns!=row['mtime'] or path.stat().st_size!=row['size']:
        raise ValueError('The source video has moved or changed. Import it again.')
    return row, path


def sample_videos():
    """Find bundled videos in Sample/1, Sample/2, etc. and the older Sample 1 layout."""
    for base, prefix in ((ROOT / 'Sample', ''), (ROOT, 'Sample ')):
        if not base.is_dir() or base.resolve() != base:
            continue
        for folder in sorted(base.glob(prefix + '[0-9]*')):
            if not folder.name[len(prefix):].isdecimal() or not folder.is_dir() or folder.resolve() != folder:
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in EXT and not path.is_symlink() and path.is_file():
                    yield path


def library():
    """New analyses always start empty. Only explicit CLI tools enumerate samples."""
    return []
