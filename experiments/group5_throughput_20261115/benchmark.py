import os
import subprocess
import time
import traceback
from .common import *
from experiments.soc_disrupted_eval_20261115.guard import alive,process_identity,gpu_processes


def launch(model,suite,gpu,folder,extra):
    folder.mkdir(parents=True,exist_ok=True)
    source=read(ORIGINAL/'inputs.json');info=source['registry'][f'{model}-{suite}']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',
        TRITON_CACHE_DIR=str(ORIGINAL/'triton'/f'{model}-Order'))
    for k in ('FOREST_NATIVE_GATED_NORM','PYTHONPATH'):env.pop(k,None)
    with (folder/'run.log').open('w') as log:
        return subprocess.Popen([info['python'],'-m',PACKAGE+'.probe','--model',model,'--suite',suite,
            '--output',str(folder),'--seconds','30',*extra],cwd=ROOT/'code',env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)


def await_success(children):
    while children:
        for p,folder in list(children):
            if p.poll() is not None:
                assert p.returncode==0,(str(folder),p.returncode)
                assert read(folder/'result.json')['status']=='passed'
                children.remove((p,folder))
        if children:time.sleep(2)


def main():
    for j in read(ROOT/'probe-launches.json'):
        while Path('/proc',str(j['pid'])).exists():time.sleep(2)
        assert read(Path(j['folder'])/'equivalence.json')['status']=='passed'
    assert all(not p for p in gpu_processes().values()),'GPUs occupied by another task'
    results={}
    # Use a matching input window for every concurrency level, start only after
    # every replica in that group has finished loading and warming up.
    for model in MODELS:
        save(ROOT/'benchmark-status.json',dict(status='running',model=model,stage='concurrency',updated=time.time()))
        groups={};children=[]
        for gpu,count in enumerate((1,2,3,4)):
            parent=ROOT/'bench'/model/f'concurrency-{count}';barrier=parent/'go'
            items=[]
            for rank in range(count):
                folder=parent/f'worker-{rank}';p=launch(model,'Order',gpu,folder,['--barrier',str(barrier)])
                items.append((p,folder));children.append((p,folder))
            groups[count]=(barrier,items)
        while groups:
            for count,(barrier,items) in list(groups.items()):
                for p,folder in items:assert p.poll() is None or p.returncode==0,(str(folder),p.returncode)
                if all((folder/'ready.json').exists() for _,folder in items):barrier.write_text(str(time.time()));del groups[count]
            if groups:time.sleep(2)
        await_success(children)
        table=[]
        for count in (1,2,3,4):
            rows=[read(ROOT/'bench'/model/f'concurrency-{count}'/f'worker-{i}'/'result.json') for i in range(count)]
            table.append(dict(workers_per_gpu=count,observations_per_second=sum(r['observations_per_second'] for r in rows),
                sum_reserved_gib=sum(r['gpu_reserved_gib'] for r in rows)))
        results[model]=dict(concurrency=table)
        save(ROOT/'benchmark-results.json',results)
    # Three isolated baseline replicas, one per GPU, same inputs and warmup.
    children=[]
    for gpu,model in enumerate(MODELS):
        folder=ROOT/'bench'/model/'native-baseline';children.append((launch(model,'Order',gpu,folder,['--native']),folder))
    await_success(children)
    for model in MODELS:
        baseline=read(ROOT/'bench'/model/'native-baseline/result.json')['observations_per_second']
        best=max(results[model]['concurrency'],key=lambda r:r['observations_per_second'])
        # Prefer the smallest replica count within 3% of the maximum: extra
        # replicas without a material gain waste memory and lengthen the tail.
        choice=min((r for r in results[model]['concurrency'] if r['observations_per_second']>=.97*best['observations_per_second']),key=lambda r:r['workers_per_gpu'])
        results[model].update(native_baseline_obs_per_sec=baseline,choice=choice,speedup=choice['observations_per_second']/baseline)
    save(ROOT/'benchmark-results.json',results)
    # Confirm the acceleration path also reproduces the other suite weights.
    pending=[(m,s) for m in MODELS for s in ('State','Count')];active={}
    while pending or active:
        for g,(p,f) in list(active.items()):
            if p.poll() is not None:
                assert p.returncode==0 and read(f/'equivalence.json')['status']=='passed',str(f)
                del active[g]
        for gpu in range(4):
            if gpu in active or not pending:continue
            assert not gpu_processes()[gpu]
            model,suite=pending.pop(0);f=ROOT/'probe'/f'{model}-equivalence-{suite}'
            active[gpu]=(launch(model,suite,gpu,f,['--equivalence','--seconds','1']),f)
        if pending or active:time.sleep(2)
    save(ROOT/'benchmark-status.json',dict(status='completed',equivalence_checks=9,finished=time.time(),results=results))


if __name__=='__main__':
    try:main()
    except BaseException:
        save(ROOT/'benchmark-status.json',dict(status='failed',error=traceback.format_exc(),updated=time.time()));raise
