"""Add or refresh flow visualizations for completed jobs. Never calls the model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from core.config import DATA
from core.jobs import directory, job_path
from core.library import load, lookup
from tools.exporter import _index, _source_url, _REPORT, _write, publish_report, publish_tables
from tools.flow import flow_template, with_playback
from tools.flow_data import capture, segments


def upgrade_upload_reports(out: Path, uploaded_ids, *, write=False):
    """Refresh known V14 playback templates without touching analysis data or user edits."""
    out = Path(out)
    ids = set(uploaded_ids)
    if not ids:
        return ()
    templates = (
        ('report.html', 'data', '{{DATA}}', with_playback(_REPORT),
         '41bc1fd07861b561d5aa34e0ad83cd8fd0f5dc2e861a99d9f60145be9b5a3772'),
        ('flow.html', 'dataset', '<!--DATA-->', flow_template(),
         'a53666cbd83fb83ec6a54088b8376dae49db1de16b54d47ec2c2d0ccb48837cc'),
    )
    changes = {}
    for name, element, marker, template, legacy_hash in templates:
        path = out / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != out.resolve():
            raise ValueError(f'Expected a regular {name} file in the job directory.')
        page = path.read_text('utf-8')
        prefix, opening, rest = page.partition(f'<script type="application/json" id="{element}">')
        raw, closing, suffix = rest.partition('</script>')
        layout = prefix + opening + marker + closing + suffix
        if not opening or not closing or (layout != template and sha256(layout.encode()).hexdigest() != legacy_hash):
            raise ValueError(f'Unrecognized template in {name}. No changes made.')
        payload = json.loads(raw)
        urls = payload['sources']
        videos = payload['videos']
        if len(urls) != len(videos) or not ids.issubset(v['id'] for v in videos):
            raise ValueError(f'Unexpected video identifiers in {name}. No changes made.')
        def serialize():
            separators = (',', ':') if name == 'flow.html' else (', ', ': ')
            return json.dumps(payload, ensure_ascii=False, allow_nan=False,
                              separators=separators).replace('<', r'\u003c')
        if serialize() != raw:
            raise ValueError(f'Unexpected embedded data in {name}. No changes made.')
        for i, video in enumerate(videos):
            if video['id'] in ids:
                urls[i] = ''
        updated = template.replace(marker, serialize())
        if updated != page:
            changes[path] = updated
    # Validate both documents before replacing either one. Re-running is safe.
    if write:
        for path, page in changes.items():
            _write(path, page)
    return tuple(path.name for path in changes)


def rebuild(job, frames_only=False):
    out = directory(job)
    result = load(out/'tsm.json')
    sources = [lookup(v['id'])[1] for v in result['videos']]
    nodes, rows, modes, _ = _index(result,job['clips'])
    if frames_only:
        capture(out, sources, segments(nodes,rows))
        return
    from tools.flow import publish
    urls = [_source_url(p,out) for p in sources]
    publish(out,result['videos'],sources,urls,nodes,rows,result['name'])
    if 'global_review' in result:
        publish_tables(out,result,nodes,rows,modes)
    publish_report(out,result,urls,nodes,rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',nargs='*')
    parser.add_argument('--frames-only',action='store_true')
    args=parser.parse_args()
    jobs = [load(job_path(j)) for j in args.jobs] if args.jobs else [
            load(p) for p in (DATA/'jobs').glob('????????????.json')]
    jobs.sort(key=lambda j:(j.get('archived',False),j['id']))
    for job in jobs:
        if job['status']=='completed':
            print(job['id'],job['name'],flush=True)
            rebuild(job,args.frames_only)
    print('OK')


if __name__=='__main__':
    main()
