"""Select a reproducible, task-stratified tenth of complete State training episodes."""
import collections
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

PREVIOUS = Path('/cache/cvpzhr/setup/forest-state-legacy-e1-20261114')
ROOT = Path('/cache/cvpzhr/setup/forest-state-10pct-legacy-e1-20261114')
OUTPUT = Path('/cache/cvpzhr/outputs/forest-state-10pct-legacy-2gpu-e1-20261114')


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    previous_status = json.loads((PREVIOUS / 'training-status.json').read_text())
    assert previous_status['status'] == 'stopped_by_user'
    assert not Path(f"/proc/{previous_status['pid']}").exists()
    assert not (ROOT / 'training.config.json').exists()
    original = json.loads((PREVIOUS / 'training.config.json').read_text())
    groups = collections.defaultdict(list)
    summaries = {}
    for path in original['sample_files']:
        summary = json.loads((Path(path) / 'summary.json').read_text())
        assert summary['source']['suite'] == 'State' and summary['source']['split'] == 'train'
        groups[summary['source']['task_id']].append(path)
        summaries[path] = summary
    assert len(summaries) == 352
    target = round(len(summaries) / 10)
    counts = {task: len(paths) // 10 for task, paths in groups.items()}
    order = sorted(groups, key=lambda task: (-(len(groups[task]) % 10), task))
    for task in order[:target - sum(counts.values())]:
        counts[task] += 1
    assert sum(counts.values()) == target and all(counts.values())
    rng = random.Random(42)
    selected = set()
    for task in sorted(groups):
        selected.update(rng.sample(sorted(groups[task]), counts[task]))
    files = [path for path in original['sample_files'] if path in selected]
    total = sum(summaries[path]['num_samples'] for path in files)
    for path in files:
        folder = Path(path)
        proof = json.loads((folder / 'cache-verification.json').read_text())
        assert hashlib.sha256((folder / 'samples.jsonl').read_bytes()).hexdigest() == proof['samples_sha256']
        label = Path(summaries[path]['source']['progress_path'])
        assert hashlib.sha256(label.read_bytes()).hexdigest() == proof['progress_sha256']
    shutil.copytree(PREVIOUS / 'code', ROOT / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (ROOT / 'triton-cache').symlink_to(PREVIOUS / 'triton-cache', target_is_directory=True)
    sys.path.insert(0, str(ROOT / 'code'))
    from mem_lite.datasets.m3_dataset import M3Dataset
    dataset = M3Dataset(files)
    assert len(dataset) == total and dataset.history_source == original['history_source']
    config = dict(original, sample_files=files, output_dir=str(OUTPUT), data_signature=dataset.signature)
    config['run_protocol'].update(train_episodes=target, train_samples=total,
        subsampling_fraction=0.1, subsampling_unit='complete_episode', subsampling_seed=42,
        stratify_by='task_id', full_state_train_episodes=352, full_state_train_samples=68940)
    manifest = dict(status='passed', created=time.time(), random_seed=42, split='train', suite='State',
        sampling='largest-remainder proportional allocation by task; random complete episodes within each task',
        requested_fraction=0.1, selected_episodes=target, selected_samples=total,
        actual_episode_fraction=target/352, actual_observation_fraction=total/68940,
        tasks={task:dict(available=len(groups[task]), selected=counts[task]) for task in sorted(groups)},
        selected_episodes_manifest=[dict(cache_path=path, episode_id=summaries[path]['episode_id'],
                                        samples=summaries[path]['num_samples']) for path in files],
        validation_unchanged=True, original_labels_and_history_unchanged=True,
        labels_and_sample_manifest_hashes_verified=True, no_old_weights_loaded=True)
    save('subset-manifest.json', manifest)
    save('training.config.json', config)
    save('authorization.json', dict(user_instruction='先把训练杀掉。我们只抽取State训练数据的1/10训练一个epoch。',
        previous_setup=str(PREVIOUS), fresh_base_initialization=True, gpus=[0,1], epochs=1,
        no_other_suites_scheduled=True, timestamp=time.time()))
    (PREVIOUS / 'TRAINING_SUPERSEDED.json').write_text(json.dumps(dict(
        status='cancelled_by_user', replacement_setup=str(ROOT), previous_training_must_not_restart=True), indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['selected_episodes_manifest']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
