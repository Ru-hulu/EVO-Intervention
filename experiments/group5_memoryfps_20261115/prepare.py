"""Read-only source audit and immutable, suite-matched inference contract."""
import argparse
from collections import Counter
import csv
import time
from .common import *
from .protocol import validate_entry
from experiments.soc_disrupted_eval_20261115.prepare import build_registry
from experiments.soc_disrupted_eval_20261115.common import TRAIN_SELECTION


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/'inputs.json').exists():
        source=read(ROOT/'inputs.json');verify_code(source)
        for p,h in source['frozen_files'].items(): assert sha(p)==h,p
        return read(ROOT/'preflight.json')
    old=read(PREP/'verification.json')
    assert old['status']=='completed' and old['all_csv_values_verified'] and old['labels_ready']==60
    selected=read(PREP/'resolved-selection.json')['episodes']
    train=read(TRAIN_SELECTION)
    registry,files=build_registry(train)
    # Resolve instructions per trajectory, never per task: Count trajectories
    # can request different objects/repetitions, and their text is not uniform.
    metadata={};data=Path('/cache/cvpzhr/datasets/ProPriMem')
    wanted={r['source_id'] for r in selected}
    for suite in SUITES:
        manifest=data/suite/'manifest.json';files[str(manifest)]=sha(manifest)
        for task in read(manifest)['tasks']:
            index=data/suite/task['trajectory_index'];files[str(index)]=sha(index)
            for line in index.read_text().splitlines():
                meta=json.loads(line);key=f"{suite}/{task['task_id']}/{meta['sample_id']}"
                if key in wanted:metadata[key]=meta
    assert set(metadata)==wanted
    protected=read(PREP/'protected-files.json')
    train_ids={r['episode_id'] for r in train['episodes']}
    episodes=[];values={}
    for r in selected:
        key=r['source_id'];assert key not in train_ids and r['split']=='val' and r['fps']==30
        meta=metadata[key];assert meta.get('task_prompt')==r['task_prompt']
        task=meta.get('task_prompt') or meta.get('source_instruction')
        assert isinstance(task,str) and task.strip()
        videos=[r['videos'].get(v) for v in ('main_view','left_view','right_view')]
        assert videos[0]==r['video']
        hashes=[]
        for p in videos:
            if p:
                h=sha(p);assert h==protected[p];files[p]=h;hashes.append(h)
            else:hashes.append(None)
        assert sha(r['csv'])==r['progress_sha256']
        with open(r['csv']) as f: labels=list(csv.DictReader(f))
        assert len(labels)==r['frames']
        values[key]=[float(x['pt']) for x in labels]
        files[r['csv']]=r['progress_sha256']
        episodes.append(dict(key=key,suite=r['suite'],task_id=r['task_id'],split='val',frames=r['frames'],
            task_prompt=task,videos=videos,video_hashes=hashes,progress_path=r['csv'],progress_sha256=r['progress_sha256'],
            source_rate='30',frame_indices=list(range(r['frames'])),
            image_root=str(IMAGES/key/'fps5'),input_issues=[]))
    assert len(episodes)==60 and Counter(r['suite'] for r in episodes)==dict(State=16,Order=30,Count=14)
    assert set(Counter((r['suite'],r['task_id']) for r in episodes).values())=={2}
    by_key={r['key']:r for r in episodes};streams={}
    for fps in FPS:
        p=PREP/'streams'/f'fps{fps}.json';d=read(p);files[str(p)]=sha(p)
        assert d['expected_episodes']==60 and {e['key'] for e in d['episodes']}==set(by_key)
        for e in d['episodes']:
            validate_entry(by_key[e['key']],e)
            assert e['input_fps']==fps
            assert e['target_pt']==[values[e['key']][i] for i in e['source_frame_indices']]
        assert sum(len(e['target_pt']) for e in d['episodes'])==d['expected_samples']
        streams[str(fps)]=dict(path=str(p),sha256=sha(p),expected_samples=d['expected_samples'])
    for name in ('selection.json','resolved-selection.json','verification.json','protected-files.json'):
        p=PREP/name;files[str(p)]=sha(p)
    protocol=dict(memory_enabled=True,input_fps=list(FPS),common_scoring_fps=6,augmentation='none',
        weights='corresponding suite SOC35 final one epoch',selection='native 30 FPS; two held-out trajectories per task',
        procvlm='recent 8 main images, left-pad first; SOC progress-only prompt; no previous generated text',
        robometer='uniform-prefix 8 times, right-pad current; 7 main history + current 3 views; 8 progress tokens',
        forest='native CLIP max_depth streaming memory; checkpoint capacity unchanged',
        position='original frame units; causal presented prefix; per-episode reset',
        metrics=['pearson','spearman','VS','ER','C'],aggregation='equal trajectory weight within suite',
        interpolation=False,smoothing=False,per_curve_rescaling=False,labels_recomputed_per_fps=False,
        invalid_predictions='null retained with undefined metrics and denominator counts')
    source=dict(episodes=episodes,registry=registry,streams=streams,protocol=protocol,frozen_files=files,
        source_code_sha256=code_hashes(),expected_curves=900,expected_predictions=585684,
        metric_provenance=read(Path(__file__).parents[1]/'prm_five_groups_20261114/metric_reference/provenance.json'))
    assert 3*sum(v['expected_samples'] for v in streams.values())==source['expected_predictions']
    for p,h in files.items(): assert sha(p)==h,p
    save(ROOT/'inputs.json',source)
    proof=dict(status='passed',checkpoints=9,episodes=60,curves=900,predictions=585684,
        all_labels_and_frame_maps_verified=True,inputs_sha256=sha(ROOT/'inputs.json'),
        gpu_forward_tested=False,evaluation_started=False,finished=time.time())
    save(ROOT/'preflight.json',proof)
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true',required=True);p.parse_args()
    print(json.dumps(prepare()))
