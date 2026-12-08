"""User-authorized reduction from 53 to 35 cached Order episodes, minimum two/task."""
import collections
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path('/cache/cvpzhr/setup/forest-order-35-legacy-e1-20261114')
OLD = Path('/cache/cvpzhr/setup/forest-order-10pct-legacy-e1-20261114')
CACHE = Path('/cache/cvpzhr/datasets/forest-order-10pct-clip-depth-5fps-20261114/train/Order')
OUTPUT = Path('/cache/cvpzhr/outputs/forest-order-35-legacy-2gpu-e1-20261114')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def save(name, value):
    target = ROOT / name
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(target)


def main():
    assert not (ROOT / 'training.config.json').exists(), 'Inspect an existing restart; never overwrite'
    status = json.loads((OLD / 'training-status.json').read_text())
    assert status['status'] == 'stopped_by_user'
    assert not Path(f"/proc/{status['pid']}").exists()
    config = json.loads((ROOT / 'previous-training.config.json').read_text())
    parent = json.loads((ROOT / 'previous-subset-manifest.json').read_text())
    assert sha(parent['source_manifest']) == parent['source_manifest_sha256']
    groups = collections.defaultdict(list)
    summaries = {}
    for name in config['sample_files']:
        path = Path(name)
        assert path.is_relative_to(CACHE)
        summary = json.loads((path / 'summary.json').read_text())
        assert summary['source']['suite'] == 'Order' and summary['source']['split'] == 'train'
        groups[summary['source']['task_id']].append(name)
        summaries[name] = summary
    assert len(summaries) == 53 and len(groups) == 16 and min(map(len, groups.values())) >= 2
    rng = random.Random(42)
    chosen = []
    for task in sorted(groups):
        chosen.extend(rng.sample(sorted(groups[task]), 2))
    extra_tasks = rng.sample(sorted(t for t in groups if len(groups[t]) > 2), 3)
    for task in extra_tasks:
        chosen.append(rng.choice(sorted(set(groups[task]) - set(chosen))))
    assert len(chosen) == len(set(chosen)) == 35
    files = [p for p in config['sample_files'] if p in chosen]
    excluded = [p for p in config['sample_files'] if p not in chosen]
    selected_counts = collections.Counter(summaries[p]['source']['task_id'] for p in files)
    total = sum(summaries[p]['num_samples'] for p in files)
    assert min(selected_counts.values()) == 2 and max(selected_counts.values()) == 3 and total == 8783
    selected_records = []
    for name in files:
        path = Path(name)
        summary = summaries[name]
        proof = json.loads((path / 'cache-verification.json').read_text())
        assert sha(path / 'samples.jsonl') == proof['samples_sha256']
        assert sha(summary['source']['progress_path']) == proof['progress_sha256']
        assert summary['history_source'] == config['history_source']
        selected_records.append(dict(cache_path=name, episode_id=summary['episode_id'],
                                     samples=summary['num_samples'], source=summary['source']))
    shutil.copytree(OLD / 'code', ROOT / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (ROOT / 'triton-cache').symlink_to('/cache/cvpzhr/setup/forest-state-legacy-e1-20261114/triton-cache', target_is_directory=True)
    shutil.copyfile(OLD / 'order-manifest.snapshot.json', ROOT / 'order-manifest.snapshot.json')
    sys.path.insert(0, str(ROOT / 'code'))
    from mem_lite.datasets.m3_dataset import M3Dataset
    dataset = M3Dataset(files)
    assert len(dataset) == total and dataset.history_source == config['history_source']
    config.update(sample_files=files, output_dir=str(OUTPUT), data_signature=dataset.signature,
                  epochs=1, max_steps=None)
    protocol = config['run_protocol']
    protocol.pop('subsampling_fraction', None)
    protocol.update(train_episodes=35, train_samples=total, exact_episode_count=35,
        minimum_per_task=2, original_train_episodes=524, parent_candidate_episodes=53,
        original_train_fraction=35/524, subsampling_seed=42, old_training_weights_reused=False,
        initialization='fresh original Qwen3.5-4B; new LoRA/history projection/progress head')
    manifest = dict(status='passed', seed=42, episodes=35, samples=total, task_count=16,
        selection='Randomly retain two per task from prior 53-episode subset; add one each from three randomly selected eligible tasks',
        parent_setup=str(OLD), original_train_episodes=524, parent_episodes=53,
        extra_tasks=extra_tasks, tasks=dict(selected_counts), validation_unchanged=True,
        labels_unchanged=True, input_caches_reused=True, all_selected_hashes_verified=True,
        selected_episodes=selected_records, excluded_cache_paths=excluded,
        source_manifest_sha256=parent['source_manifest_sha256'], created=time.time())
    save('subset-manifest.json', manifest)

    # Only the cancelled Order run and unselected caches; preserve labels and other runs.
    remove = [Path(config_path) for config_path in excluded]
    remove.append(Path('/cache/cvpzhr/outputs/forest-order-10pct-legacy-2gpu-e1-20261114'))
    remove.extend(OLD.glob('cache-worker-*.log'))
    remove.extend(OLD.glob('cache-worker-*.json'))
    remove.extend(OLD.glob('cache-initialization-*.json'))
    remove.extend(OLD.glob('cache-queue.sqlite*'))
    remove.extend(OLD / name for name in ('train.log', 'training-runner.log', 'pipeline.log', 'pipeline.pid', 'code'))
    receipt = dict(status='deleting', paths=[str(p) for p in remove], removed=[],
        preserved_labels=str(OLD / 'labels'), preserved_selected_cache_count=35, started=time.time())
    save('cleanup.json', receipt)
    for path in remove:
        assert str(path) not in files
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)
        receipt['removed'].append(str(path))
        save('cleanup.json', receipt)
    receipt.update(status='completed', finished=time.time())
    save('cleanup.json', receipt)
    assert all(Path(p).exists() for p in files)
    save('training.config.json', config)
    save('preparation-status.json', dict(status='completed', prepared=time.time(), samples=total, episodes=35))
    for name in ('previous-training.config.json', 'previous-subset-manifest.json', 'previous-cache-verification.json'):
        (ROOT / name).unlink()
    print(json.dumps(dict(status='prepared', episodes=35, samples=total, tasks=dict(selected_counts), removed_unused_caches=len(excluded))), flush=True)


if __name__ == '__main__':
    main()
