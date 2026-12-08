"""One-time, user-authorized State-only restart; run on the A100 host."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

OLD = Path('/cache/cvpzhr/setup/prm-five-groups-20261114')
ROOT = Path('/cache/cvpzhr/setup/forest-state-legacy-e1-20261114')
CACHE = Path('/cache/cvpzhr/datasets/forest-four-suites-clip-depth-5fps-20261114/train')
OUTPUT = Path('/cache/cvpzhr/outputs/forest-state-legacy-2gpu-e1-20261114')


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    for pid in (1242791, 1243132, 1258915):
        assert not Path(f'/proc/{pid}').exists(), f'Old process still exists: {pid}'
    assert json.loads((OLD / 'status.json').read_text())['status'] == 'superseded_by_state_only_legacy_restart'
    source = json.loads((ROOT / 'state-input-definition.json').read_text())
    reference = json.loads((ROOT / 'legacy-reference.config.json').read_text())
    task_counts = collections.Counter()
    total = 0
    for name in source['sample_files']:
        path = Path(name)
        assert path.is_relative_to(CACHE / 'State')
        summary = json.loads((path / 'summary.json').read_text())
        proof = json.loads((path / 'cache-verification.json').read_text())
        assert summary['source']['suite'] == 'State' and summary['source']['split'] == 'train'
        assert summary['history_source'] == source['history_source']
        assert hashlib.sha256((path / 'samples.jsonl').read_bytes()).hexdigest() == proof['samples_sha256']
        assert proof['source_video_hashes_verified']
        label = Path(summary['source']['progress_path'])
        assert hashlib.sha256(label.read_bytes()).hexdigest() == proof['progress_sha256']
        total += summary['num_samples']
        task_counts[summary['source']['task_id']] += 1
    assert len(source['sample_files']) == 352 and total == 68940
    save(ROOT / 'input-verification.json', dict(status='passed', episodes=352, samples=total,
         tasks=dict(task_counts), suite='State', sample_manifest_hashes_verified=True,
         current_label_hashes_verified=True, original_input_cache_reused=True,
         history_source=source['history_source'], timestamp=time.time()))

    # Explicit allowlist: old training artifacts, never raw data or other models.
    remove = [Path('/cache/cvpzhr/outputs') / f'forest-{suite}-qwen35-clip-depth-e1-20261114'
              for suite in ('state', 'count')]
    remove += [OLD / name for name in ('State', 'Count', 'training-smoke', 'smoke',
                                       'count-priority-stop', 'state-acceleration', 'recovery-history')]
    remove += [CACHE / suite for suite in ('Count', 'Order')]
    remove += [Path('/cache/cvpzhr/envs/forest-labels-accelerated-20261114')]
    remove += list(OLD.glob('cache-worker-*.log')) + list(OLD.glob('cache-worker-*.json'))
    remove += list(OLD.glob('cache-initialization-*.json'))
    receipt = dict(status='deleting', authorized=True, paths=[str(p) for p in remove],
                   preserved_state_cache=str(CACHE / 'State'), started=time.time(), removed=[])
    save(ROOT / 'cleanup.json', receipt)
    for path in remove:
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)
        receipt['removed'].append(str(path))
        save(ROOT / 'cleanup.json', receipt)
    receipt.update(status='completed', finished=time.time())
    save(ROOT / 'cleanup.json', receipt)

    shutil.copytree(OLD / 'code', ROOT / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    config = dict(source)
    old_fields = ('batch_size', 'gradient_accumulation_steps', 'num_workers', 'learning_rate',
                  'weight_decay', 'max_grad_norm', 'max_pixels', 'max_sequence_length', 'seed',
                  'persistent_workers', 'fused_optimizer', 'sequence_padding_multiple',
                  'sequence_extra_padding_side', 'model')
    for key in old_fields:
        config[key] = reference[key]
    config.pop('cuda_memory_fraction', None)
    config.pop('warmup_ratio', None)
    config.update(output_dir=str(OUTPUT), epochs=1, max_steps=None, lr_schedule='constant',
                  save_every_steps=None, save_every_epochs=1, keep_only_latest=False,
                  log_every_steps=10, audit_initialization=True)
    config['run_protocol'].update(effective_batch=8, epochs=1, gpus=[0, 1],
        initialization='fresh original Qwen3.5-4B, new LoRA/history projection/progress head',
        old_training_weights_reused=False, other_suites_enabled=False,
        hyperparameter_reference='forest-pencil-noaug-e3-20261109; epochs overridden to 1',
        fla_version='0.3.2', artificial_augmentation=False)
    sys.path.insert(0, str(ROOT / 'code'))
    from mem_lite.datasets.m3_dataset import M3Dataset
    dataset = M3Dataset(config['sample_files'])
    assert dataset.signature == source['data_signature'] and len(dataset) == total
    assert config['history_source'] == dataset.history_source
    save(ROOT / 'training.config.json', config)
    save(OLD / 'TRAINING_SUPERSEDED.json', dict(status='cancelled_by_user',
        replacement_setup=str(ROOT), enabled_training_suites=['State'], old_controller_must_not_restart=True,
        preserve_other_models=True, timestamp=time.time()))
    save(ROOT / 'preparation-status.json', dict(status='completed', timestamp=time.time(),
                                              config=str(ROOT / 'training.config.json')))
    print(json.dumps(dict(status='prepared', samples=total, episodes=352, tasks=dict(task_counts)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
