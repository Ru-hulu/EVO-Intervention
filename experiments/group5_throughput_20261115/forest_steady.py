"""Measure the steady full-memory region, excluding initial shape compilation."""
import os
import subprocess
import time
import traceback
from .common import *
from .benchmark import await_success
from experiments.soc_disrupted_eval_20261115.guard import gpu_processes


def launch(gpu,folder,extra):
    folder.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',
        TRITON_CACHE_DIR=str(ORIGINAL/'triton/forest-Order-part0'))
    for key in ('FOREST_NATIVE_GATED_NORM','PYTHONPATH'):env.pop(key,None)
    with (folder/'run.log').open('w') as log:
        return subprocess.Popen([PYTHON,'-m',PACKAGE+'.probe','--model','forest','--suite','Order',
            '--output',str(folder),'--seconds','40','--prefix','128',*extra],cwd=ROOT/'code',env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)


def main():
    while True:
        s=read(ROOT/'benchmark-status.json')
        assert s['status']!='failed',s
        if s['status']=='completed':break
        time.sleep(3)
    assert all(not p for p in gpu_processes().values())
    save(ROOT/'forest-steady-status.json',dict(status='running',started=time.time()))
    groups={};children=[]
    for gpu,count in enumerate((1,2,3,4)):
        parent=ROOT/'bench/forest-steady'/f'concurrency-{count}';barrier=parent/'go';items=[]
        for rank in range(count):
            folder=parent/f'worker-{rank}';p=launch(gpu,folder,['--barrier',str(barrier)])
            items.append((p,folder));children.append((p,folder))
        groups[count]=(barrier,items)
    while groups:
        for count,(barrier,items) in list(groups.items()):
            for p,folder in items:assert p.poll() is None or p.returncode==0,str(folder)
            if all((f/'ready.json').exists() for _,f in items):barrier.write_text(str(time.time()));del groups[count]
        if groups:time.sleep(2)
    await_success(children)
    folder=ROOT/'bench/forest-steady/native-baseline';await_success([(launch(0,folder,['--native']),folder)])
    table=[]
    for count in (1,2,3,4):
        rows=[read(ROOT/'bench/forest-steady'/f'concurrency-{count}'/f'worker-{i}'/'result.json') for i in range(count)]
        table.append(dict(workers_per_gpu=count,observations_per_second=sum(r['observations_per_second'] for r in rows),
            sum_reserved_gib=sum(r['gpu_reserved_gib'] for r in rows)))
    baseline=read(folder/'result.json')['observations_per_second'];best=max(r['observations_per_second'] for r in table)
    choice=min((r for r in table if r['observations_per_second']>=.97*best),key=lambda r:r['workers_per_gpu'])
    results=read(ROOT/'benchmark-results.json');results['forest']['cold_prefix_measurements']=dict(results['forest'])
    results['forest'].update(concurrency=table,native_baseline_obs_per_sec=baseline,choice=choice,speedup=choice['observations_per_second']/baseline,
        measurement='full native memory after 128-step causal prefix replay; 24 forward warmup steps; same inputs for native and optimized')
    save(ROOT/'benchmark-results.json',results)
    s=read(ROOT/'benchmark-status.json');s.update(results=results,steady_refinement_finished=time.time());save(ROOT/'benchmark-status.json',s)
    save(ROOT/'forest-steady-status.json',dict(status='completed',finished=time.time(),results=results['forest']))


if __name__=='__main__':
    try:main()
    except BaseException:
        save(ROOT/'forest-steady-status.json',dict(status='failed',error=traceback.format_exc(),updated=time.time()));raise
