import hashlib
import json
from pathlib import Path
from experiments.soc35_finetune_20261114.common import read, save, sha

ROOT = Path('/cache/cvpzhr/setup/group5-soc35-memory-fps-20261115')
OUT = Path('/cache/cvpzhr/evaluations/group5-soc35-memory-fps-20261115')
PREP = Path('/cache/cvpzhr/setup/group5-native30-two-per-task-20261114')
IMAGES = Path('/cache/cvpzhr/datasets/group5-native30-images-20261115')
PYTHON = '/cache/cvpzhr/envs/forest-legacy-20261114/bin/python'
FPS = (30, 24, 18, 12, 6)
MODELS = ('procvlm-2b', 'robometer-4b', 'forest')
SUITES = ('State', 'Order', 'Count')
PACKAGE = 'experiments.group5_memoryfps_20261115'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def result_path(model, fps, key):
    assert not Path(key).is_absolute() and '..' not in Path(key).parts
    return OUT/f'fps{fps}'/model/'episodes'/(key.replace('/', '__')+'.json')


def code_hashes():
    base = Path(__file__).parents[2]
    return {str(p.relative_to(base)): sha(p) for folder in ('experiments', 'mem_lite', 'qwen_training')
            for p in sorted((base/folder).rglob('*.py'))}


def verify_code(source):
    assert code_hashes() == source['source_code_sha256'], 'Isolated inference snapshot changed'


def identity(source_sha, info, row, entry):
    return dict(inputs_sha256=source_sha, model=info['model'], suite=info['suite'], key=row['key'],
                checkpoint_sha256=info['checkpoint_sha256'], row_sha256=digest(row),
                entry_sha256=digest(entry), input_fps=entry['input_fps'], memory_enabled=True)


def build_jobs(source, phase):
    jobs = {}
    for base, info in source['registry'].items():
        rows = [r for r in source['episodes'] if r['suite'] == info['suite']]
        for shard in range(1 if phase == 'smoke' else 4):
            name = base if phase == 'smoke' else f'{base}-part{shard}'
            selected = rows if phase == 'smoke' else rows[shard::4]
            jobs[name] = dict(base=base, model=info['model'], suite=info['suite'], shard=shard,
                shards=1 if phase == 'smoke' else 4,
                estimated_work=sum(r['frames'] for r in selected)*(3 if info['model']=='procvlm-2b' else 1))
    return jobs


def due(now, not_before):
    return now >= not_before
