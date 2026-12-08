"""Numerical equivalence and synchronized steady-state concurrency measurements."""
import argparse
import os
import time
import traceback
from .common import *
from experiments.group5_memoryfps_20261115.protocol import model_episode


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--suite',default='Order')
    p.add_argument('--output',required=True);p.add_argument('--seconds',type=int,default=35)
    p.add_argument('--barrier');p.add_argument('--equivalence',action='store_true')
    p.add_argument('--native',action='store_true');p.add_argument('--prefix',type=int,default=0);a=p.parse_args()
    folder=Path(a.output);folder.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(.35)
    source=read(ORIGINAL/'inputs.json');info=source['registry'][f'{a.model}-{a.suite}']
    from .backend import Backend
    backend=Backend(info)
    rows=[r for r in source['episodes'] if r['suite']==a.suite]
    row=max(rows,key=lambda r:r['frames']);entry=entries(source,30)[row['key']]
    episode=model_episode(row,entry)
    batch=read(ORIGINAL/'smoke'/f'{a.model}-{a.suite}'/'verification.json')['choice']['batch_size']
    checks=[]
    if a.equivalence:
        # Include start, long prefix, and short tails for text-model batching;
        # FoREST's actual stateful sequence and replay remain in their native path.
        for fps in (30,6):
            ent=entries(source,fps)[row['key']];e=model_episode(row,ent)
            if a.model=='forest':
                backend.native.begin(e);ref=[backend.native.predict_many([i])[0] for i in range(24)]
                backend.begin(e);got=[backend.predict_many([i])[0] for i in range(24)]
            else:
                ref=[];got=[]
                for start in (0,len(e['images'])//2,max(0,len(e['images'])-batch-1)):
                    indices=list(range(start,min(start+batch,len(e['images']))))
                    backend.native.begin(e);ref.extend(backend.native.predict_many(indices))
                    backend.begin(e);got.extend(backend.predict_many(indices));backend.drain()
                indices=[len(e['images'])-1]
                backend.native.begin(e);ref.extend(backend.native.predict_many(indices))
                backend.begin(e);got.extend(backend.predict_many(indices));backend.drain()
            errors=[]
            for x,y in zip(ref,got):
                assert (x['prediction'] is None)==(y['prediction'] is None)
                if x['prediction'] is not None:errors.append(abs(x['prediction']-y['prediction']))
                assert digest(x['input_audit'])==digest(y['input_audit'])
            assert errors and max(errors)<=1e-6,errors
            checks.append(dict(fps=fps,observations=len(ref),max_abs_difference=max(errors)))
        save(folder/'equivalence.json',dict(status='passed',model=a.model,suite=a.suite,checks=checks,
            execution=backend.execution_audit,batch_size=batch))
    runner=backend.native if a.native else backend
    runner.begin(episode)
    for i in range(a.prefix):runner.rebuild_step(i)
    i=a.prefix
    for _ in range(24 if a.model=='forest' else 4):
        runner.predict_many(list(range(i,i+batch)));i+=batch
    torch.cuda.synchronize();save(folder/'ready.json',dict(pid=os.getpid(),ready=time.time(),gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    if a.barrier:
        deadline=time.time()+600
        while not Path(a.barrier).exists():
            assert time.time()<deadline,'Benchmark barrier timeout';time.sleep(.2)
    start=time.perf_counter();count=0
    while time.perf_counter()-start<a.seconds:
        if i+batch>len(episode['images']):runner.begin(episode);i=0
        runner.predict_many(list(range(i,i+batch)));i+=batch;count+=batch
    torch.cuda.synchronize();duration=time.perf_counter()-start
    backend.drain()
    save(folder/'result.json',dict(status='passed',model=a.model,suite=a.suite,batch_size=batch,native_baseline=a.native,
        samples=count,seconds=duration,observations_per_second=count/duration,prefix_rebuilt=a.prefix,
        gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        execution=backend.execution_audit,finished=time.time()))


if __name__=='__main__':
    try:main()
    except BaseException:
        print(traceback.format_exc(),flush=True);raise
