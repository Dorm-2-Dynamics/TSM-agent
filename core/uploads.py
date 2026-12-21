"""Short-lived browser uploads. Only a name and content fingerprint survive a job."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import logging
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from tools.media import probe

EXT = {'.mp4', '.mov', '.m4v', '.avi', '.webm', '.mkv'}
IDLE_SECONDS = 10 * 60
_FOLDER = re.compile(r'upload-(\d{1,10})-[a-f0-9]{32}')
_MEDIA = re.compile(r'source\.(?:mp4|mov|m4v|avi|webm|mkv)|cover\.jpg|[a-f0-9]{24}\.mp4|\.[a-f0-9]{32}\.(?:jpg|mp4)')
_FRAMES = re.compile(r'frames-(\d{1,10})-[a-z0-9_]{8}')
_SAMPLE = re.compile(r'\d{6}\.jpg|times\.json|\.[a-f0-9]{32}\.(?:jpg|json)')
_LOG = logging.getLogger(__name__)
# CLI sources are indexed separately. No browser upload gets a persistent index.
_live = {}


def temporary_row(data, vid):
    return _live.get((data, vid))


def _remove(folder):
    """Only remove immediate files in a private staging folder, never follow links."""
    try:
        if not folder.exists():
            return True
        if not _FOLDER.fullmatch(folder.name) or folder.resolve() != folder or folder.parent.name != 'uploads':
            return False
        for path in folder.iterdir():
            if _MEDIA.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                path.unlink(missing_ok=True)
        folder.rmdir()
        return True
    except OSError:
        # A ranged video response may still have a Windows file handle open.
        return False


def _recover_frames(data, alive):
    """Remove only recognized sampling files from a process that already exited."""
    for folder in data.glob('frames-*'):
        match = _FRAMES.fullmatch(folder.name)
        if not match or alive({'owner_pid':int(match[1])}):
            continue
        try:
            if folder.resolve() != folder or not folder.is_dir():
                continue
            for chunk in folder.iterdir():
                if not re.fullmatch('[a-f0-9]{24}', chunk.name) or chunk.resolve() != chunk or not chunk.is_dir():
                    continue
                for image in chunk.iterdir():
                    if _SAMPLE.fullmatch(image.name) and not image.is_symlink() and image.is_file():
                        image.unlink(missing_ok=True)
                chunk.rmdir()
            folder.rmdir()
        except OSError:
            _LOG.warning('Some temporary frames could not be removed. Will retry on the next startup.')


@dataclass
class Upload:
    folder: Path
    row: dict
    expires: float = 0
    readers: int = 0
    released: bool = False

    @property
    def video(self):
        return self.row['video']


class UploadStore:
    """Mutate ownership only on the server event loop, never on decoder threads."""

    def __init__(self, data):
        self.data = data
        self.root = data / 'uploads'
        self.items = {}
        self.users = Counter()
        self.pending = set()

    def _check_root(self):
        if self.root.resolve() != self.root:
            raise ValueError('The temporary upload directory must be inside the workbench.')

    def recover(self, alive):
        _recover_frames(self.data, alive)
        if not self.root.is_dir():
            return
        self._check_root()
        for folder in self.root.glob('upload-*'):
            match = _FOLDER.fullmatch(folder.name)
            if (match and folder.is_dir() and not folder.is_symlink()
                    and not alive({'owner_pid':int(match[1])})):
                self.discard(folder)

    def discard(self, folder):
        if folder.parent == self.root and not _remove(folder):
            self.pending.add(folder)

    def stage(self, files, expected=None):
        """Copy and validate an entire batch before publishing any of its IDs."""
        if not 1 <= len(files) <= 24:
            raise ValueError('Select 1 to 24 videos.')
        if expected is not None and len(files) != len(expected):
            raise ValueError('Select all the original videos for this job.')
        self._check_root()
        remaining = list(expected or ())
        staged, folders = [], []
        try:
            for f in files:
                name = Path((f.filename or '').replace('\\', '/')).name
                suffix = Path(name).suffix.lower()
                if suffix not in EXT:
                    raise ValueError('Supported formats are MP4, MOV, MKV, M4V, WebM and AVI.')
                folder = self.root / f'upload-{os.getpid()}-{uuid4().hex}'
                folder.mkdir(mode=0o700, parents=True)
                folders.append(folder)
                path = folder / ('source' + suffix)
                digest = sha256()
                with path.open('xb') as out:
                    while block := f.file.read(1024 * 1024):
                        digest.update(block)
                        out.write(block)
                fingerprint = digest.hexdigest()
                if expected is None:
                    vid = uuid4().hex[:16]
                else:
                    matches = [v for v in remaining if v['sha256'] == fingerprint]
                    if not matches:
                        raise ValueError('The selected videos do not match the original files for this job.')
                    match = next((v for v in matches if v['name'] == name), matches[0])
                    remaining.remove(match)
                    vid, name = match['id'], match['name']
                try:
                    info = probe(path)
                except Exception:
                    raise ValueError('Could not decode an uploaded video. Check the file and format.') from None
                video = dict(id=vid, name=name, duration=round(info['duration'], 4),
                             width=info['width'], height=info['height'], fps=info['fps'])
                stat = path.stat()
                row = dict(video=video, path=str(path), size=stat.st_size, mtime=stat.st_mtime_ns,
                           upload_digest=fingerprint)
                staged.append(Upload(folder, row))
            return staged
        except BaseException:
            for folder in folders:
                _remove(folder)
            raise

    def install(self, staged):
        for item in staged:
            vid = item.video['id']
            if vid in self.items:
                # A shared source may already be in use by another job.
                self.discard(item.folder)
                continue
            self.items[vid] = item
            _live[self.data, vid] = item.row
        self.touch([item.video['id'] for item in staged])

    def touch(self, ids):
        for vid in ids:
            if vid in self.items:
                self.items[vid].expires = time.monotonic() + IDLE_SECONDS

    def claim(self, ids):
        claimed = [v for v in ids if v in self.items]
        self.users.update(claimed)
        return claimed

    def finish(self, claimed):
        for vid in claimed:
            self.users[vid] -= 1
            if self.users[vid] <= 0:
                del self.users[vid]
        self.release(claimed)

    def release(self, ids):
        for vid in ids:
            if self.users[vid]:
                continue
            item = self.items.pop(vid, None)
            if item is not None:
                _live.pop((self.data, vid), None)
                item.released = True
                if not item.readers:
                    self.discard(item.folder)

    def begin_read(self, vid):
        self.touch([vid])
        item = self.items.get(vid)
        if item:
            item.readers += 1
        return item

    def end_read(self, item):
        if item:
            item.readers -= 1
            if item.released and not item.readers:
                self.discard(item.folder)

    def sweep(self):
        now = time.monotonic()
        self.release([vid for vid, item in self.items.items() if item.expires <= now])
        for folder in list(self.pending):
            if _remove(folder):
                self.pending.discard(folder)

    def close(self):
        self.release(list(self.items))
        self.sweep()
        if self.pending:
            _LOG.warning('Some temporary media files are still open. Cleanup will retry at startup.')
