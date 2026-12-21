from pathlib import Path
import os
import yaml

from core.providers import DEFAULT_ENDPOINT, MAX_IMAGES, catalog, make_access

VERSION = 'V14'
DEFAULT_PORT = 8734
MAX_DEPTH_LIMIT = 16
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUTPUT = ROOT / 'outputs'
CFG = yaml.safe_load((ROOT/'config.yaml').read_text('utf-8'))
CFG.setdefault('split_review_rounds', 2)
CFG.setdefault('split_review_max_frames', 144)
if type(CFG.get('max_parallel_jobs')) is not int or CFG['max_parallel_jobs'] < 1:
    raise ValueError('max_parallel_jobs must be a positive integer.')


def validate_review_limits(settings):
    for role, max_rounds, min_frames in [('split_review', 3, 8), ('mode_review', 8, 4), ('global_review', 8, 4)]:
        for suffix, low, high in [('rounds', 0, max_rounds), ('max_frames', min_frames, 250)]:
            field = f'{role}_{suffix}'
            if type(settings.get(field)) is not int or not low <= settings[field] <= high:
                raise ValueError(f'{field} must be an integer between {low} and {high}.')


def depth_for(job):
    """Use the task's saved depth, falling back to the default for older records."""
    depth = job.get('max_depth', CFG.get('max_depth'))
    if type(depth) is not int or not 1 <= depth <= MAX_DEPTH_LIMIT:
        raise ValueError(f'Maximum depth (max_depth) must be an integer between 1 and {MAX_DEPTH_LIMIT}.')
    return depth if job.get('strategy', 'full') == 'full' else 1


validate_review_limits(CFG)
depth_for({})  # Reject invalid YAML before accepting any tasks.


PROVIDERS = catalog(CFG['model'])


def credentials():
    """CLI jobs use explicit environment settings, independent of the web session."""
    provider = os.getenv('TSM_PROVIDER', 'qwen').strip().lower()
    key = os.getenv('TSM_API_KEY', '')
    endpoint = os.getenv('TSM_BASE_URL') or None
    if provider == 'qwen':
        key = key or os.getenv('DASHSCOPE_API_KEY', '')
        endpoint = endpoint or os.getenv('DASHSCOPE_BASE_URL') or None
        if not key.strip():
            raise ValueError('Set TSM_API_KEY or DASHSCOPE_API_KEY before running a command-line analysis.')
    try:
        limit = int(os.getenv('TSM_MAX_IMAGES', str(MAX_IMAGES)))
    except ValueError:
        raise ValueError('TSM_MAX_IMAGES must be a whole number from 1 to 250.') from None
    return make_access(PROVIDERS, provider=provider, key=key, endpoint=endpoint,
                       model=os.getenv('TSM_MODEL') or None, max_images=limit)
