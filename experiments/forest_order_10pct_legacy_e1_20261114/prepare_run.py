"""Freeze current Order splits and select ~10%, with at least two episodes per task."""
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sqlite3
import time

ROOT = Path('/cache/cvpzhr/setup/forest-order-10pct-legacy-e1-20261114')
DATA = Path('/cache/cvpzhr/datasets/ProPriMem/Order')
CACHE = Path('/cache/cvpzhr/datasets/forest-order-10pct-clip-depth-5fps-20261114/train')
SOURCE_CODE = Path('/cache/cvpzhr/setup/prm-five-groups-20261114/code')
LABEL_SETUP = Path('/cache/cvpzhr/setup/proprimem-visual-pt-20261113')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def allocation(sizes, fraction=0.1, minimum=2):
    if not sizes or any(n < minimum for n in sizes.values()):
        raise ValueError('Every task needs at least two available training episodes')
    result = {task: max(minimum, math.floor(n * fraction)) for task, n in sizes.items()}
    target = max(math.ceil(sum(sizes.values()) * fraction), sum(result.values()))
    while sum(result.values()) < target:
        task = min((t for t in sizes if result[t] < sizes[t]),
                   key=lambda t: (-(sizes[t] * fraction - result[t]), t))
        result[task] += 1
    return result


def main():
    assert not (ROOT / 'cache-queue.sqlite').exists(), 'Never overwrite an existing run'
    source_manifest = DATA / 'manifest.json'
    manifest = json.loads(source_manifest.read_text())
    source_sha = sha(source_manifest)
    groups = {}
    metadata_hashes = {}
    for task in manifest['tasks']:
        train, val = set(task['train']), set(task['val'])
        assert train.isdisjoint(val) and len(train) == len(task['train'])
        meta = DATA / task['trajectory_index']
        metadata_hashes[str(meta)] = sha(meta)
        assert metadata_hashes[str(meta)] == task['trajectory_index_sha256']
        indexed = {r['sample_id']: r for r in map(json.loads, meta.read_text().splitlines())}
        candidates = []
        for sample in sorted(train):
            row = indexed[sample]
            assert row.get('training_eligible', True), sample
            candidates.append((task, row, meta))
        groups[task['task_id']] = candidates
    sizes = {task: len(rows) for task, rows in groups.items()}
    counts = allocation(sizes)
    rng = random.Random(42)
    selected = []
    for task in sorted(groups):
        selected.extend(rng.sample(groups[task], counts[task]))
    records = []
    missing = []
    for task, row, meta in selected:
        key = f"Order/{task['task_id']}/{row['sample_id']}"
        views = row['video_views']
        order = ['main_view', 'wrist_view', None] if 'wrist_view' in views else ['main_view', 'left_view', 'right_view']
        videos = [str(meta.parent / views[v]['video_path']) if v in views else None for v in order]
        hashes = [views[v]['video_sha256'] if v in views else None for v in order]
        assert videos[0] and all(Path(p).exists() for p in videos if p)
        episode = f"episode_{int(row['episode_index']):06d}"
        progress = meta.parent / (row.get('progress_path') or f'progress/{episode}.progress.csv')
        if progress.exists():
            progress_sha = sha(progress)
            assert row.get('progress_sha256') == progress_sha
            provenance = json.loads(progress.with_suffix('.json').read_text())
            assert provenance['protocol_sha256'] == sha(LABEL_SETUP / 'protocol.json')
            assert provenance['video_sha256'] == hashes[0]
            generated = False
        else:
            assert task['task_id'] in ('O15', 'O18'), f'Unexpected missing progress: {key}'
            progress = ROOT / 'labels' / key / f'{episode}.progress.csv'
            progress_sha = None
            generated = True
            missing.append(key)
        prompt = row.get('task_prompt') or row.get('source_instruction')
        assert prompt
        records.append(dict(key=key, suite='Order', task_id=task['task_id'], sample_id=row['sample_id'],
            split='train', frames=row['total_frames'], fps=row['fps'], videos=videos, video_hashes=hashes,
            progress_path=str(progress), progress_sha256=progress_sha, task_prompt=prompt,
            output=str(CACHE / key), metadata_sha256=metadata_hashes[str(meta)],
            generate_missing_progress=generated))
    records.sort(key=lambda r: r['key'])
    assert len(groups) == 16 and sum(sizes.values()) == 524 and len(records) == 53
    assert len(missing) == 6 and min(counts.values()) >= 2
    assert sha(source_manifest) == source_sha
    shutil.copytree(SOURCE_CODE, ROOT / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(source_manifest, ROOT / 'order-manifest.snapshot.json')
    shutil.copyfile(LABEL_SETUP / 'protocol.json', ROOT / 'progress-protocol.json')
    protocol = json.loads((ROOT / 'progress-protocol.json').read_text())
    for file in ('mem_lite/datasets/prepare_progress.py', 'mem_lite/datasets/prepare_proprimem.py', 'mem_lite/memory/vision.py'):
        assert sha(ROOT / 'code' / file) == protocol['source_code_sha256'][file]
    (ROOT / 'triton-cache').symlink_to('/cache/cvpzhr/setup/forest-state-legacy-e1-20261114/triton-cache', target_is_directory=True)
    with sqlite3.connect(ROOT / 'cache-queue.sqlite') as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE jobs (key TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT DEFAULT "pending", worker INTEGER, samples INTEGER, error TEXT)')
        db.executemany('INSERT INTO jobs(key,payload) VALUES(?,?)', [(r['key'], json.dumps(r)) for r in records])
    save('subset-manifest.json', dict(status='prepared', random_seed=42, fraction=0.1,
        sampling_unit='complete_episode', method='proportional task allocation, minimum two per task',
        available_episodes=sum(sizes.values()), selected_episodes=len(records),
        actual_fraction=len(records)/sum(sizes.values()), task_count=len(groups),
        tasks={task:dict(available=sizes[task], selected=counts[task]) for task in sorted(groups)},
        source_manifest=str(source_manifest), source_manifest_sha256=source_sha,
        source_metadata_sha256=metadata_hashes, validation_episodes=sum(len(t['val']) for t in manifest['tasks']),
        validation_unchanged=True, missing_progress_keys=missing, records=records, created=time.time()))
    save('authorization.json', dict(user_instruction='用Forest对Order进行微调，在basemodel的基础上，在训练数据集中选10%，保证每个任务至少覆盖2条。',
        epochs=1, initialization='fresh original Qwen3.5-4B, no State checkpoint', gpus=[0,1],
        progress_policy=protocol['policy'], fill_selected_missing_progress=True, augmentation=False,
        automatic_cache_to_training=True, timestamp=time.time()))
    print(json.dumps(dict(status='prepared', selected=len(records), available=sum(sizes.values()), tasks=counts, missing_progress=len(missing))), flush=True)


if __name__ == '__main__':
    main()
