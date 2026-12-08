"""Strict restoration, native-memory smoke gate, and resumable episode shards."""
import argparse
import copy
import fcntl
import os
import time
import traceback
from .common import *
from .images import prepare_images
from .protocol import model_episode, prediction_valid, scores, validate_record
from experiments.soc_disrupted_eval_20261115.engine import SafetyPause, json_raw
from experiments.soc_disrupted_eval_20261115.guard import process_identity, alive, gpu_processes, idle_safe, host_sample
from experiments.recover_validation_20261114.common import safe


class Guard:
    def __init__(self,ticket):
        self.ticket=ticket;self.last=0
        assert alive(ticket['controller']) and ticket['controller']==process_identity(os.getppid())
        assert os.environ['CUDA_VISIBLE_DEVICES']==str(ticket['gpu'])
        assert time.time()-ticket['issued']<180
        if not idle_safe(host_sample(),gpu_processes(),ticket['gpu'],ticket['initial_oom']):
            raise SafetyPause('GPU is no longer idle')

    def check(self):
        now=time.time()
        if now-self.last<5:return
        self.last=now
        s=read(ROOT/'status.json')
        if not alive(self.ticket['controller']) or s.get('controller')!=self.ticket['controller'] or now-s['updated']>180:
            raise SafetyPause('Controller stopped; preserve partial output')
        if (ROOT/'pause-all').exists():raise SafetyPause('Cooperative pause requested')
        if not safe(host_sample(),self.ticket['gpu'],self.ticket['initial_oom']):raise SafetyPause('Resource pressure')
        if len(gpu_processes()[self.ticket['gpu']])>1:raise SafetyPause('Another GPU process appeared')


def run_episode(backend,row,entry,expected,destination,batch_size,check=lambda:None,progress=lambda n:None):
    destination=Path(destination);partial=destination.with_suffix('.partial.json')
    if destination.exists():
        r=read(destination);validate_record(r,row,entry,expected,True)
        assert r['status']=='completed' and r['initialization']==backend.audit
        return r
    if partial.exists():record=read(partial)
    else:
        record=dict(identity=expected,predictions=[],raw_responses=[],input_audits=[],source_frame_indices=[],
            timestamps=[],target_pt=[],memory_enabled=True,source_video_sha256=row['video_hashes'],
            initialization=copy.deepcopy(backend.audit),initialization_sha256=digest(backend.audit),status='partial',batch_size=batch_size)
    start=validate_record(record,row,entry,expected)
    assert record['initialization']==backend.audit and record['batch_size']==batch_size
    backend.begin(model_episode(row,entry))
    for i in range(start):check();backend.rebuild_step(i)
    last_saved=0
    try:
        for i in range(start,len(entry['target_pt']),batch_size):
            check();indices=list(range(i,min(i+batch_size,len(entry['target_pt']))))
            outputs=backend.predict_many(indices)
            assert len(outputs)==len(indices)
            for j,value in zip(indices,outputs):
                p,raw=value['prediction'],value['raw_response']
                if p is not None and not prediction_valid(p):raw=dict(response=raw,invalid=repr(p));p=None
                record['predictions'].append(p);record['raw_responses'].append(json_raw(raw))
                record['input_audits'].append(value['input_audit'])
                for k in ('source_frame_indices','timestamps','target_pt'):record[k].append(entry[k][j])
            if time.time()-last_saved>=2:
                save(partial,record);last_saved=time.time();progress(len(record['predictions']))
    finally:
        save(partial,record)
    validate_record(record,row,entry,expected,True)
    record.update(status='completed',metrics=scores(record['predictions'],entry),finished=time.time())
    save(destination,record);partial.unlink()
    return record


def smoke(backend,rows,entries,folder,check):
    import torch
    results=[];trials=[];speeds=[]
    # Test two source rates, first-frame reset, native history, and real prefix resume.
    row=max(rows,key=lambda r:len(r['task_prompt']))
    prepare_images(row)
    for fps in (30,6):
        entry=entries[fps][row['key']];episode=model_episode(row,entry)
        backend.begin(episode);reference=[];start=time.perf_counter()
        for i in range(16):check();reference.append(backend.predict(i))
        torch.cuda.synchronize();speeds.append(16/(time.perf_counter()-start))
        assert all(prediction_valid(v['prediction']) for v in reference), 'Invalid smoke outputs'
        if backend.name=='forest':assert reference[-1]['input_audit']['history_tokens']>0
        backend.begin(episode)
        for i in range(8):check();backend.rebuild_step(i)
        replay=[backend.predict(i) for i in range(8,16)]
        error=max(abs(a['prediction']-b['prediction']) for a,b in zip(reference[8:],replay))
        assert error<=.002, f'Resumed native memory changed prediction: {error}'
        backend.begin(episode);first=backend.predict(0)
        assert abs(first['prediction']-reference[0]['prediction'])<=1e-6, 'Episode reset failed'
        results.append(dict(input_fps=fps,source_frames=entry['source_frame_indices'][:16],
            predictions=[x['prediction'] for x in reference],resume_error=error,reset_verified=True,
            input_audits=[x['input_audit'] for x in reference]))
    choice=dict(batch_size=1,samples_per_second=min(speeds),status='passed')
    if backend.name!='forest':
        candidates=[16,8,4]
        # Both long/short instructions and late prefixes, including the native
        # uniform-history distribution, must agree with singleton inference.
        cases=[]
        for row in {r['key']:r for r in (min(rows,key=lambda r:len(r['task_prompt'])),max(rows,key=lambda r:len(r['task_prompt'])))}.values():
            prepare_images(row);entry=entries[30][row['key']];e=model_episode(row,entry);backend.begin(e)
            steps=[0,7,len(e['images'])//2,len(e['images'])-1]
            reference=[backend.predict(i)['prediction'] for i in steps]
            assert all(prediction_valid(v) for v in reference)
            cases.append((e,steps,reference))
        for batch_size in candidates:
            peak_error=0;elapsed=0;n=0;ok=True
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            try:
                for e,steps,reference in cases:
                    backend.begin(e);items=[steps[i%len(steps)] for i in range(batch_size)]
                    for _ in range(2):
                        check();torch.cuda.synchronize();start=time.perf_counter()
                        outputs=backend.predict_many(items);torch.cuda.synchronize()
                        elapsed+=time.perf_counter()-start;n+=len(items)
                        for j,value in enumerate(outputs):
                            if not prediction_valid(value['prediction']):ok=False;continue
                            peak_error=max(peak_error,abs(value['prediction']-reference[j%len(reference)]))
                free,_=torch.cuda.mem_get_info();ok=ok and peak_error<=.002 and free>=16*2**30
                trial=dict(batch_size=batch_size,status='passed' if ok else 'numerical_or_memory_limit',
                    samples_per_second=n/elapsed,max_singleton_difference=peak_error,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            except torch.cuda.OutOfMemoryError:
                trial=dict(batch_size=batch_size,status='oom');torch.cuda.empty_cache()
            trials.append(trial)
        passed=[t for t in trials if t['status']=='passed']
        if passed:choice=max([choice]+passed,key=lambda t:t['samples_per_second'])
    return dict(status='passed',initialization=backend.audit,native_memory=True,gpu_forward_tested=True,
        reset_and_resume_checks=results,batch_trials=trials,choice=choice,finished=time.time())


def main():
    p=argparse.ArgumentParser();p.add_argument('--ticket',required=True);a=p.parse_args()
    ticket=read(a.ticket);job=ticket['job'];folder=ROOT/job['phase']/job['name'];folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(status='starting',process=process_identity(os.getpid()),job=job,updated=time.time())
    def update(**kw):state.update(kw,updated=time.time());save(folder/'status.json',state)
    update()
    try:
        assert time.time()>=read(ROOT/'schedule.json')['not_before_epoch'], 'No early GPU admission'
        guard=Guard(ticket)
        source=read(ROOT/'inputs.json');assert sha(ROOT/'inputs.json')==ticket['inputs_sha256'];verify_code(source)
        import random
        import numpy as np
        import torch
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
        if not idle_safe(host_sample(),gpu_processes(),ticket['gpu'],ticket['initial_oom']):
            raise SafetyPause('GPU became occupied during imports')
        torch.cuda.set_per_process_memory_fraction(.75);torch.cuda.manual_seed_all(42)
        from .backend import Backend
        info=source['registry'][job['base']];update(status='loading_model')
        backend=Backend(info);save(folder/'initialization.json',backend.audit);guard.check()
        rows=[r for r in source['episodes'] if r['suite']==job['suite']]
        entries={fps:{e['key']:e for e in read(source['streams'][str(fps)]['path'])['episodes']} for fps in FPS}
        for fps in FPS:assert sha(source['streams'][str(fps)]['path'])==source['streams'][str(fps)]['sha256']
        if job['phase']=='smoke':
            update(status='smoke_testing')
            proof=smoke(backend,rows,entries,folder,guard.check)
            proof['inputs_sha256']=ticket['inputs_sha256'];save(folder/'verification.json',proof)
        else:
            proof=read(ROOT/'smoke'/job['base']/'verification.json')
            assert proof['status']=='passed' and proof['inputs_sha256']==ticket['inputs_sha256']
            assert proof['initialization']==backend.audit
            batch=proof['choice']['batch_size'];completed=0
            rows=rows[job['shard']::job['shards']]
            for row in rows:
                guard.check();update(status='preparing_images',episode=row['key'],completed_curves=completed)
                prepare_images(row)
                for fps in FPS:
                    entry=entries[fps][row['key']]
                    update(status='running',input_fps=fps,episode=row['key'],completed_curves=completed,batch_size=batch)
                    run_episode(backend,row,entry,identity(ticket['inputs_sha256'],info,row,entry),
                        result_path(info['model'],fps,row['key']),batch,guard.check,
                        lambda n:update(observations_in_episode=n))
                    completed+=1
            save(folder/'verification.json',dict(status='completed',inputs_sha256=ticket['inputs_sha256'],
                curves=completed,expected_curves=len(rows)*5,initialization=backend.audit,finished=time.time()))
        update(status='completed');return 0
    except SafetyPause as e:
        update(status='paused',reason=str(e));return 75
    except BaseException:
        update(status='failed',error=traceback.format_exc());raise


if __name__=='__main__':raise SystemExit(main())
