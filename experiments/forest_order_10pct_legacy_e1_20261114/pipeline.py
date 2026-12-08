"""Background cache-to-training handoff for the user-authorized Order subset only."""
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
PYTHON = '/cache/cvpzhr/envs/forest-legacy-20261114/bin/python'
OUTPUT = '/cache/cvpzhr/outputs/forest-order-10pct-legacy-2gpu-e1-20261114'
sys.path.insert(0, str(ROOT / 'code'))
from experiments.prm_five_groups_20261114.prepare_cache import sha, save


def main():
    lock = (ROOT / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (ROOT / 'pipeline-status.json').exists(), 'Do not launch twice'
    subset = json.loads((ROOT / 'subset-manifest.json').read_text())
    assert subset['selected_episodes'] == 53 and all(t['selected'] >= 2 for t in subset['tasks'].values())
    gpu_rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    for line in gpu_rows.splitlines():
        index, used = map(int, line.split(','))
        if index in (0,1):
            assert used < 1000, f'GPU {index} occupied; preserve unrelated tasks'
    children=[]
    for worker in range(4):
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(worker % 2), OMP_NUM_THREADS='2',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
            HF_HUB_OFFLINE='1', PYTHONUNBUFFERED='1', PYTORCH_ALLOC_CONF='expandable_segments:True')
        with (ROOT / f'cache-worker-{worker}.log').open('w') as log:
            child=subprocess.Popen([PYTHON,str(ROOT/'cache_worker.py'),str(worker)],cwd=ROOT,
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append(child)
    state=dict(status='caching', started=time.time(), pid=os.getpid(), worker_pids=[p.pid for p in children],
               gpus=[0,1], suite='Order', episodes=53, tasks=16, automatic_training=True)
    save(ROOT/'pipeline-status.json',state)
    codes=[p.wait() for p in children]
    assert all(code==0 for code in codes), f'Cache workers failed: {codes}'
    db=sqlite3.connect(ROOT/'cache-queue.sqlite')
    rows=db.execute('SELECT payload,status,samples FROM jobs ORDER BY key').fetchall()
    assert len(rows)==53 and all(row[1]=='completed' for row in rows)
    assert sha(subset['source_manifest'])==subset['source_manifest_sha256'], 'Dataset split changed during preparation'
    files=[];label_rows=[]
    for payload,_,samples in rows:
        row=json.loads(payload);path=Path(row['output'])
        verification=json.loads((path/'cache-verification.json').read_text())
        assert sha(path/'samples.jsonl')==verification['samples_sha256']
        assert sha(row['progress_path'])==verification['progress_sha256']==row['progress_sha256']
        files.append(str(path));label_rows.append(row)
    from mem_lite.datasets.m3_dataset import M3Dataset
    dataset=M3Dataset(files)
    assert len(dataset)==sum(row[2] for row in rows)
    reference=Path('/cache/cvpzhr/setup/forest-state-legacy-e1-20261114/training.config.json')
    config=json.loads(reference.read_text())
    assert dataset.history_source==config['history_source']
    config.update(sample_files=files,output_dir=OUTPUT,data_signature=dataset.signature,
                  epochs=1,max_steps=None,save_every_steps=None,save_every_epochs=1)
    config['run_protocol']=dict(suite='Order',world_size=2,gpus=[0,1],effective_batch=8,fps=5,
        initialization='fresh original Qwen3.5-4B; new LoRA/history projection/progress head',
        train_episodes=53,train_samples=len(dataset),epochs=1,artificial_augmentation=False,
        old_training_weights_reused=False,other_suites_enabled=False,subsampling_fraction=0.1,
        subsampling_unit='complete_episode',subsampling_seed=42,minimum_per_task=2,tasks=16,
        source_manifest_sha256=subset['source_manifest_sha256'],fla_version='0.3.2')
    save(ROOT/'training.config.json',config)
    save(ROOT/'cache-verification.json',dict(status='passed',episodes=53,samples=len(dataset),
        task_count=16,minimum_episodes_per_task=2,all_sample_hashes_verified=True,all_label_hashes_verified=True,
        source_splits_unchanged=True,history_source=dataset.history_source,records=label_rows))
    state.update(status='training',cache_finished=time.time(),train_samples=len(dataset))
    save(ROOT/'pipeline-status.json',state)
    with (ROOT/'training-runner.log').open('w') as log:
        result=subprocess.run([PYTHON,str(ROOT/'run_training.py')],cwd=ROOT,stdin=subprocess.DEVNULL,
                              stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0, f'Training runner failed: {result.returncode}'
    final=json.loads((ROOT/'training-status.json').read_text())
    assert final['status']=='completed' and final['final_checkpoint_verified']
    state.update(status='completed',finished=time.time(),checkpoint=final['checkpoint'])
    save(ROOT/'pipeline-status.json',state)


if __name__=='__main__':
    try:
        main()
    except Exception:
        detail=traceback.format_exc()
        print(detail,flush=True)
        save(ROOT/'pipeline-status.json',dict(status='failed',error=detail,finished=time.time()))
        raise
