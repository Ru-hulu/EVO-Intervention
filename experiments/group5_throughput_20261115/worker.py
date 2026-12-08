"""Append-only continuation with identical batches and independent episode memory."""
import argparse
import copy
import fcntl
import os
import time
import traceback
from .common import *
from experiments.group5_memoryfps_20261115.protocol import model_episode, prediction_valid, scores, validate_record
from experiments.group5_memoryfps_20261115.images import prepare_images
from experiments.soc_disrupted_eval_20261115.engine import SafetyPause, json_raw
from experiments.soc_disrupted_eval_20261115.guard import process_identity, alive, gpu_processes, host_sample
from experiments.recover_validation_20261114.common import safe


def contexts(gpu,controller):
    result=set()
    for p in ROOT.glob('formal/*/context.json'):
        d=read(p)
        if d['gpu']==gpu and d['controller']==controller and alive(d['process']):result.add(d['host_pid'])
    return result


class Guard:
    def __init__(self,ticket,folder):
        self.ticket=ticket;self.folder=folder;self.gpu=ticket['gpu'];self.last=0
        assert alive(ticket['controller']) and ticket['controller']==process_identity(os.getppid())
        assert time.time()-ticket['issued']<180 and os.environ['CUDA_VISIBLE_DEVICES']==str(self.gpu)
        self.lock=(ROOT/f'admission-gpu{self.gpu}.lock').open('a')

    def admit(self,torch):
        # Namespace-safe context identification: never equate nvidia-smi host
        # PIDs with container PIDs. Serialize only context creation, not inference.
        fcntl.flock(self.lock,fcntl.LOCK_EX)
        try:
            before=set(gpu_processes()[self.gpu])
            if not before<=contexts(self.gpu,self.ticket['controller']):raise SafetyPause('Unrelated GPU context present')
            if not safe(host_sample(),self.gpu,self.ticket['initial_oom']):raise SafetyPause('Resource pressure at admission')
            torch.cuda.init();torch.cuda.set_per_process_memory_fraction(.35)
            marker=torch.zeros(1,device='cuda');torch.cuda.synchronize()
            added=set(gpu_processes()[self.gpu])-before
            if len(added)!=1:raise SafetyPause('Could not uniquely identify this CUDA context')
            save(self.folder/'context.json',dict(gpu=self.gpu,host_pid=added.pop(),process=process_identity(os.getpid()),
                controller=self.ticket['controller'],registered=time.time()))
            del marker
        finally:fcntl.flock(self.lock,fcntl.LOCK_UN)

    def check(self):
        now=time.time()
        if now-self.last<10:return
        self.last=now;s=read(ROOT/'status.json')
        if not alive(self.ticket['controller']) or s.get('controller')!=self.ticket['controller'] or now-s['updated']>180:
            raise SafetyPause('Controller stopped; preserve partial output')
        if (ROOT/'pause-all').exists():raise SafetyPause('Cooperative pause requested')
        if not safe(host_sample(),self.gpu,self.ticket['initial_oom']):raise SafetyPause('Resource pressure')
        try:fcntl.flock(self.lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return
        try:
            if not set(gpu_processes()[self.gpu])<=contexts(self.gpu,self.ticket['controller']):
                raise SafetyPause('Unrelated GPU context appeared')
        finally:fcntl.flock(self.lock,fcntl.LOCK_UN)


def run_episode(backend,row,entry,expected,destination,batch_size,execution,check=lambda:None,progress=lambda n:None):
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
    record.setdefault('execution_segments',[]).append(dict(start_observation=start,execution=execution,started=time.time()))
    backend.begin(model_episode(row,entry))
    for i in range(start):check();backend.rebuild_step(i)
    last_saved=0
    try:
        for i in range(start,len(entry['target_pt']),batch_size):
            check();indices=list(range(i,min(i+batch_size,len(entry['target_pt']))))
            outputs=backend.predict_many(indices);assert len(outputs)==len(indices)
            for j,value in zip(indices,outputs):
                p,raw=value['prediction'],value['raw_response']
                if p is not None and not prediction_valid(p):raw=dict(response=raw,invalid=repr(p));p=None
                record['predictions'].append(p);record['raw_responses'].append(json_raw(raw))
                record['input_audits'].append(value['input_audit'])
                for k in ('source_frame_indices','timestamps','target_pt'):record[k].append(entry[k][j])
            if time.time()-last_saved>=5:
                save(partial,record);last_saved=time.time();progress(len(record['predictions']))
    finally:save(partial,record)
    validate_record(record,row,entry,expected,True)
    record.update(status='completed',metrics=scores(record['predictions'],entry),finished=time.time())
    save(destination,record);partial.unlink();return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--ticket',required=True);a=p.parse_args()
    ticket=read(a.ticket);job=ticket['job'];folder=ROOT/'formal'/job['name'];folder.mkdir(parents=True,exist_ok=True)
    locks=[]
    for root in (ROOT,ORIGINAL):
        path=root/'formal'/job['name'];path.mkdir(parents=True,exist_ok=True)
        lock=(path/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    state=dict(status='starting',process=process_identity(os.getpid()),gpu=ticket['gpu'],job=job)
    def update(**kw):state.update(kw,updated=time.time());save(folder/'status.json',state)
    update()
    try:
        source,manifest=verify_source();assert sha(ORIGINAL/'inputs.json')==ticket['inputs_sha256']
        assert sha(ROOT/'execution.json')==ticket['execution_sha256']
        guard=Guard(ticket,folder)
        import random
        import numpy as np
        import torch
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(2)
        guard.admit(torch);torch.cuda.manual_seed_all(42)
        from .backend import Backend
        info=source['registry'][job['base']];update(status='loading_model')
        backend=Backend(info);save(folder/'initialization.json',backend.audit);guard.check()
        proof=read(ORIGINAL/'smoke'/job['base']/'verification.json')
        assert proof['status']=='passed' and proof['inputs_sha256']==ticket['inputs_sha256'] and proof['initialization']==backend.audit
        equivalence=read(ROOT/'probe'/f"{job['model']}-equivalence-{job['suite']}"/'equivalence.json')
        assert equivalence['status']=='passed' and equivalence['execution']==backend.execution_audit
        batch=proof['choice']['batch_size'];assert equivalence['batch_size']==batch
        execution=dict(execution_sha256=ticket['execution_sha256'],backend=backend.execution_audit,
            equivalence_sha256=sha(ROOT/'probe'/f"{job['model']}-equivalence-{job['suite']}"/'equivalence.json'))
        all_entries={fps:entries(source,fps) for fps in FPS}
        rows=[r for r in source['episodes'] if r['suite']==job['suite']][job['shard']::job['shards']]
        completed=0
        for row in rows:
            guard.check();update(status='preparing_images',episode=row['key'],completed_curves=completed)
            prepare_images(row)
            for fps in FPS:
                entry=all_entries[fps][row['key']]
                update(status='running',input_fps=fps,episode=row['key'],completed_curves=completed,batch_size=batch,observations_in_episode=0)
                run_episode(backend,row,entry,identity(ticket['inputs_sha256'],info,row,entry),
                    result_path(info['model'],fps,row['key']),batch,execution,guard.check,lambda n:update(observations_in_episode=n))
                completed+=1
        backend.drain()
        save(folder/'verification.json',dict(status='completed',inputs_sha256=ticket['inputs_sha256'],execution_sha256=ticket['execution_sha256'],
            curves=completed,expected_curves=len(rows)*5,initialization=backend.audit,finished=time.time()))
        update(status='completed');return 0
    except SafetyPause as e:update(status='paused',reason=str(e));return 75
    except BaseException:update(status='failed',error=traceback.format_exc());raise


if __name__=='__main__':raise SystemExit(main())
