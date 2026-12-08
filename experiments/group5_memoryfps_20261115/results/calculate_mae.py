"""Add MAE from immutable saved predictions; no model inference or label changes."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--setup',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    setup=Path(args.setup)
    sys.path.insert(0,str(setup/'code'))
    from experiments.group5_memoryfps_20261115.common import read,save,sha,identity,result_path,FPS,MODELS,SUITES,OUT
    from experiments.group5_memoryfps_20261115.protocol import validate_record
    source=read(setup/'inputs.json');inputs_sha=sha(setup/'inputs.json')
    original=read(OUT/'metrics.json')
    assert original['status']=='completed' and original['inputs_sha256']==inputs_sha
    assert original['curves']==900 and original['predictions']==585684
    records=[];fingerprints={};sample_counts=0;common_frames={};common_targets={}
    for fps in FPS:
        stream=source['streams'][str(fps)]
        assert sha(stream['path'])==stream['sha256']
        entries={e['key']:e for e in read(stream['path'])['episodes']}
        for model in MODELS:
            for row in source['episodes']:
                entry=entries[row['key']];info=source['registry'][f"{model}-{row['suite']}"]
                path=result_path(model,fps,row['key']);raw=path.read_bytes();r=json.loads(raw)
                assert r['status']=='completed'
                validate_record(r,row,entry,identity(inputs_sha,info,row,entry),True)
                assert all(p is not None and math.isfinite(p) for p in r['predictions'])
                errors=[abs(p-t) for p,t in zip(r['predictions'],r['target_pt'])]
                selected=entry['common_scoring_indices']
                selected_frames=[r['source_frame_indices'][i] for i in selected]
                selected_targets=[r['target_pt'][i] for i in selected]
                assert selected_frames==common_frames.setdefault(row['key'],selected_frames)
                assert selected_targets==common_targets.setdefault(row['key'],selected_targets)
                values={scope:dict(MAE=math.fsum(errors[i] for i in indices)/len(indices),samples=len(indices),invalid_predictions=0)
                    for scope,indices in (('full_rate',range(len(errors))),('common_6fps',selected))}
                assert all(0<=v['MAE']<=1 for v in values.values())
                records.append(dict(model=model,suite=row['suite'],task_id=row['task_id'],key=row['key'],input_fps=fps,metrics=values))
                fingerprints[str(path)]=hashlib.sha256(raw).hexdigest();sample_counts+=len(errors)
    assert len(records)==len(fingerprints)==900 and sample_counts==585684
    def aggregate(rr):
        result=[]
        for scope in ('full_rate','common_6fps'):
            result.append(dict(scoring=scope,MAE=mean(r['metrics'][scope]['MAE'] for r in rr),episodes=len(rr),
                MAE_defined_episodes=len(rr),observations=sum(r['metrics'][scope]['samples'] for r in rr),invalid_predictions=0))
        return result
    overall=[];by_suite=[];paired=[]
    for model in MODELS:
        for fps in FPS:
            rr=[r for r in records if r['model']==model and r['input_fps']==fps]
            assert len(rr)==60
            overall.extend(dict(model=model,input_fps=fps,**v) for v in aggregate(rr))
            for suite in SUITES:
                subset=[r for r in rr if r['suite']==suite]
                by_suite.extend(dict(model=model,suite=suite,input_fps=fps,**v) for v in aggregate(subset))
        low={r['key']:r['metrics']['common_6fps']['MAE'] for r in records if r['model']==model and r['input_fps']==6}
        high={r['key']:r['metrics']['common_6fps']['MAE'] for r in records if r['model']==model and r['input_fps']==30}
        delta=[high[k]-low[k] for k in low]
        paired.append(dict(model=model,metric='MAE',mean_delta_30_minus_6=mean(delta),
            decreased_episodes=sum(v<0 for v in delta),increased_episodes=sum(v>0 for v in delta),unchanged_episodes=sum(v==0 for v in delta)))
    result=dict(status='completed',inputs_sha256=inputs_sha,source_metrics_sha256=sha(OUT/'metrics.json'),
        curves=len(records),predictions=sample_counts,invalid_predictions=0,units='progress on [0,1]; multiply by 100 for percentage points',
        definition='For each trajectory: mean(abs(prediction - target PT)); then equal-weight mean across trajectories.',
        primary_scoring='common_6fps',same_common_frames_and_targets_across_fps=True,
        episode_metrics=records,overall=overall,by_suite=by_suite,paired_6_to_30=paired,
        prediction_file_sha256=fingerprints,created=time.time())
    save(args.out,result)
    print(json.dumps(dict(status='completed',curves=len(records),predictions=sample_counts,
        overall_common6=[r for r in overall if r['scoring']=='common_6fps'],output=args.out)))


if __name__=='__main__':main()
