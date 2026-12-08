"""Build only selected Order caches; existing labels are immutable."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from experiments.prm_five_groups_20261114.prepare_cache import sha, save, progress_values, VISION_SHA


def main(worker_id):
    import numpy as np
    import torch
    from mem_lite.datasets.prepare_stream import build_episode, iter_observations
    from mem_lite.datasets.prepare_progress import extract_deltas
    from mem_lite.datasets.prepare_proprimem import whole_video_progress, write_progress
    from mem_lite.datasets.views import VIEW_POLICY
    from mem_lite.memory.stream import StreamMemory
    from mem_lite.memory.vision import load_vision_encoder, QwenFrameEncoder
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.45)
    status_path = ROOT / f'cache-worker-{worker_id}.json'
    state = dict(status='loading', worker=worker_id, pid=os.getpid(), gpu=worker_id % 2, completed=0, samples=0)
    save(status_path, state)
    protocol = json.loads((ROOT / 'progress-protocol.json').read_text())
    visual, processor, vision_sha = load_vision_encoder(protocol['model_path'], 'cuda')
    assert vision_sha == VISION_SHA
    memory = json.loads((ROOT / 'code/mem_lite/configs/streamforest_clip_depth.json').read_text())
    stream = StreamMemory(QwenFrameEncoder(visual), processor, memory, 65536, 4096)
    origin = stream.bind_history_source(dict(method='streamforest-v1', vision_sha256=vision_sha,
        memory_config=memory, sample_fps=5.0, include_episode_last_frame=True,
        max_pixels=65536, min_pixels=4096, view_policy=VIEW_POLICY))
    save(ROOT / f'cache-initialization-{worker_id}.json', dict(pid=os.getpid(), history_source=origin,
         vision_sha256=vision_sha, original_vision_frozen=not any(p.requires_grad for p in visual.parameters())))
    db = sqlite3.connect(ROOT / 'cache-queue.sqlite', timeout=60)
    while True:
        db.execute('BEGIN IMMEDIATE')
        found = db.execute('SELECT key,payload FROM jobs WHERE status="pending" ORDER BY json_extract(payload,"$.generate_missing_progress") DESC,json_extract(payload,"$.frames") DESC,key LIMIT 1').fetchone()
        if found:
            db.execute('UPDATE jobs SET status="running",worker=? WHERE key=?', (worker_id, found[0]))
        db.commit()
        if not found:
            break
        row = json.loads(found[1]); started = time.time()
        try:
            state.update(status='checking_sources', key=row['key'], updated=time.time())
            save(status_path, state)
            for path, digest in zip(row['videos'], row['video_hashes']):
                if path:
                    assert sha(path) == digest, f'Video changed: {path}'
            if row['generate_missing_progress']:
                state.update(status='progress_labels', updated=time.time())
                save(status_path, state)
                path = Path(row['progress_path'])
                assert not path.exists(), 'Never overwrite a progress label'
                deltas, info = extract_deltas(row['videos'][0], visual, processor,
                    batch_size=protocol['batch_size'], max_pixels=protocol['max_pixels'])
                assert len(deltas) == row['frames'] and abs(info['fps']-row['fps']) < 1e-3
                values = whole_video_progress(deltas)
                write_progress(path, range(len(values)), deltas, values)
                row['progress_sha256'] = sha(path)
                saved = np.loadtxt(path, delimiter=',', skiprows=1)
                assert saved.shape == (row['frames'], 3) and np.array_equal(saved[:,0], np.arange(row['frames']))
                assert np.isfinite(saved).all() and saved[0,1] == 0 and np.all(saved[:,1] >= 0)
                np.testing.assert_allclose(saved[:,2], np.cumsum(saved[:,1])/np.sum(saved[:,1]), atol=1e-12, rtol=1e-12)
                assert saved[0,2] == 0 and saved[-1,2] == 1 and np.all(np.diff(saved[:,2]) >= 0)
                save(path.with_suffix('.json'), dict(policy=protocol['policy'], source_id=row['key'],
                    video=row['videos'][0], video_sha256=row['video_hashes'][0], frame_count=row['frames'],
                    fps=info['fps'], feature_dim=info['feature_dim'], model_path=protocol['model_path'],
                    model_revision=protocol['model_revision'], vision_sha256=vision_sha,
                    protocol_sha256=sha(ROOT / 'progress-protocol.json'), csv_sha256=row['progress_sha256'],
                    annotations_used=False, all_original_frames=True, first_pt=float(values[0]), last_pt=float(values[-1]),
                    delta_sum=float(deltas.sum()), original_dataset_untouched=True))
            progress = progress_values(row)
            output = Path(row['output'])
            assert not output.exists(), f'Preserve unexpected existing cache: {output}'
            observations = iter_observations(row['videos'], progress, sample_fps=5.0, end_frame=row['frames'])
            def reporting():
                for i, observation in enumerate(observations):
                    if i % 50 == 0:
                        state.update(status='caching', observations_in_episode=i, updated=time.time())
                        save(status_path, state)
                    yield observation
            summary = build_episode(reporting(), stream, output, row['task_prompt'], row['key'], origin, source=row)
            save(output / 'cache-verification.json', dict(source_video_hashes_verified=True,
                progress_sha256=row['progress_sha256'], samples_sha256=sha(output / 'samples.jsonl'),
                samples=summary['num_samples'], history_source=origin, finished=time.time()))
            db.execute('UPDATE jobs SET status="completed",payload=?,samples=? WHERE key=?',
                       (json.dumps(row), summary['num_samples'], row['key']))
            db.commit()
            state['completed'] += 1
            state['samples'] += summary['num_samples']
            print(json.dumps(dict(key=row['key'], samples=summary['num_samples'], seconds=time.time()-started)), flush=True)
        except Exception:
            error = traceback.format_exc()
            db.execute('UPDATE jobs SET status="failed",error=? WHERE key=?', (error, row['key']))
            db.commit()
            state.update(status='failed', error=error)
            save(status_path, state)
            raise
    state.update(status='completed', finished=time.time())
    save(status_path, state)


if __name__ == '__main__':
    main(int(sys.argv[1]))
