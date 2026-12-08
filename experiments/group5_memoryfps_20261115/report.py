"""All 900 curves, both full-rate and common-6-FPS metrics, all raw predictions."""
import csv
from collections import Counter
import math
import time
from .common import *
from .protocol import validate_record, scores

METRICS=('pearson','spearman','VS','ER','C')


def summary(rows):
    result=dict(episodes=len(rows),observations=sum(r['samples'] for r in rows),invalid_frames=sum(r['invalid_predictions'] for r in rows))
    for name in METRICS:
        values=[r[name] for r in rows if r[name] is not None]
        result[name]=math.fsum(values)/len(values) if values else None
        result[name+'_defined_episodes']=len(values)
        result[name+'_undefined_episodes']=len(rows)-len(values)
    return result


def report():
    source=read(ROOT/'inputs.json');verify_code(source);source_sha=sha(ROOT/'inputs.json')
    flat=[];comparisons=[];curves=0;points=0;OUT.mkdir(parents=True,exist_ok=True)
    temp=OUT/'predictions.csv.tmp'
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['model','suite','task_id','key','input_fps','frame_index','timestamp','target_pt','prediction','common_6fps','raw_response'])
        writer.writeheader()
        for fps in FPS:
            entries={e['key']:e for e in read(source['streams'][str(fps)]['path'])['episodes']}
            for model in MODELS:
                for row in source['episodes']:
                    entry=entries[row['key']];info=source['registry'][f"{model}-{row['suite']}"]
                    path=result_path(model,fps,row['key']);r=read(path)
                    validate_record(r,row,entry,identity(source_sha,info,row,entry),True)
                    computed=scores(r['predictions'],entry);assert r['metrics']==computed
                    for scope,value in computed.items():
                        flat.append(dict(model=model,suite=row['suite'],task_id=row['task_id'],key=row['key'],input_fps=fps,
                            scoring=scope,**{k:value[k] for k in (*METRICS,'samples','invalid_predictions','correlation_undefined_reason','vs_undefined_reason')}))
                    common=set(entry['common_scoring_indices'])
                    for i,(frame,t,pt,pred,raw) in enumerate(zip(r['source_frame_indices'],r['timestamps'],r['target_pt'],r['predictions'],r['raw_responses'])):
                        writer.writerow(dict(model=model,suite=row['suite'],task_id=row['task_id'],key=row['key'],input_fps=fps,
                            frame_index=frame,timestamp=t,target_pt=pt,prediction=pred,common_6fps=i in common,
                            raw_response=json.dumps(raw,ensure_ascii=False) if raw is not None else ''))
                        points+=1
                    curves+=1
                for suite in SUITES:
                    for scope in ('full_rate','common_6fps'):
                        rows=[r for r in flat if r['model']==model and r['suite']==suite and r['input_fps']==fps and r['scoring']==scope]
                        assert len(rows)==sum(r['suite']==suite for r in source['episodes'])
                        comparisons.append(dict(model=model,suite=suite,input_fps=fps,scoring=scope,**summary(rows)))
    assert curves==source['expected_curves']==900 and points==source['expected_predictions']==585684
    temp.replace(OUT/'predictions.csv')
    for name,rows in (('episode_metrics.csv',flat),('comparison.csv',comparisons)):
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(status='completed',curves=curves,predictions=points,inputs_sha256=source_sha,protocol=source['protocol'],
        metric_provenance=source['metric_provenance'],comparison=comparisons,checkpoint_registry=source['registry'],finished=time.time())
    save(OUT/'metrics.json',result);return result


if __name__=='__main__':report()
