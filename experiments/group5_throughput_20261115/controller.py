"""Detached, measured-replica queue; completed curves are immutable."""
import fcntl
import os
import subprocess
import time
import traceback
from .common import *
from .worker import contexts
from experiments.group5_memoryfps_20261115.common import build_jobs
from experiments.group5_memoryfps_20261115.protocol import validate_record
from experiments.soc_disrupted_eval_20261115.guard import process_identity, alive, gpu_processes, host_sample
from experiments.recover_validation_20261114.common import safe


def preservation():
    inventory=read(ROOT/'preserved-inventory.json');points=0;complete=0
    for item in inventory['files']:
        path=Path(item['path'])
        if not path.exists() and path.name.endswith('.partial.json'):
            path=path.with_name(path.name.replace('.partial.json','.json'))
        assert path.exists(),str(path)
        if item['complete']:assert sha(path)==item['sha256'],str(path);complete+=1
        r=read(path);n=item['observations'];assert len(r['predictions'])>=n
        assert digest(r['predictions'][:n])==item['predictions_sha256']
        assert digest(r['raw_responses'][:n])==item['raw_sha256'];points+=n
    return dict(complete_curves_unchanged=complete,preserved_predictions=points,passed=True,checked=time.time())


def work_inventory(source,source_sha):
    all_entries={fps:entries(source,fps) for fps in FPS};jobs=build_jobs(source,'formal')
    for name,job in jobs.items():
        job.update(name=name,phase='formal');info=source['registry'][job['base']]
        rows=[r for r in source['episodes'] if r['suite']==job['suite']][job['shard']::job['shards']]
        left=0;done=0
        for row in rows:
            for fps in FPS:
                entry=all_entries[fps][row['key']];path=result_path(job['model'],fps,row['key'])
                partial=path.with_suffix('.partial.json');n=0
                if path.exists():
                    validate_record(read(path),row,entry,identity(source_sha,info,row,entry),True);done+=1;n=len(entry['target_pt'])
                elif partial.exists():n=validate_record(read(partial),row,entry,identity(source_sha,info,row,entry))
                left+=len(entry['target_pt'])-n
        job.update(remaining_observations=left,existing_curves=done,total_curves=len(rows)*5)
    return jobs


def run():
    lock=(ROOT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():
        old=read(ROOT/'status.json');assert not alive(old.get('controller'))
        if old.get('status')=='completed':return
    assert (ORIGINAL/'pause-all').exists(),'Old controller must remain paused'
    assert not alive(read(ORIGINAL/'status.json').get('controller')),'Old controller still alive'
    for folder in (ORIGINAL,ROOT):
        for p in folder.glob('formal/*/status.json'):assert not alive(read(p).get('process')),str(p)
    source,manifest=verify_source();source_sha=sha(ORIGINAL/'inputs.json');execution_sha=sha(ROOT/'execution.json')
    benchmark=read(ROOT/'benchmark-status.json');assert benchmark['status']=='completed' and benchmark['equivalence_checks']==9
    assert read(ROOT/'forest-steady-status.json')['status']=='completed'
    assert sha(ROOT/'benchmark-results.json')==manifest['benchmark_results_sha256']
    for p,h in source['frozen_files'].items():assert sha(p)==h,p
    save(ROOT/'preservation-verification.json',preservation())
    jobs=work_inventory(source,source_sha)
    pending=[k for k,j in jobs.items() if j['remaining_observations']>0]
    completed=[k for k,j in jobs.items() if not j['remaining_observations']]
    choices={m:benchmark['results'][m]['choice'] for m in MODELS}
    save(ROOT/'queue.json',dict(jobs=jobs,choices=choices,inputs_sha256=source_sha,
        execution_sha256=execution_sha,policy='native batches; measured replicas per GPU; longest remaining shard first; idle GPUs only'))
    controller=process_identity(os.getpid());initial=host_sample();active={};failures=[];cooldown={}
    state=dict(status='starting',controller=controller,started=time.time(),updated=time.time(),inputs_sha256=source_sha,
        execution_sha256=execution_sha,choices=choices,completed=completed,pending=pending,active={},failures=failures)
    save(ROOT/'status.json',state)
    prior=read(ORIGINAL/'status.json');prior.update(status='continued_with_verified_throughput_upgrade',
        continuation_status=str(ROOT/'status.json'),continuation_execution_sha256=execution_sha);save(ORIGINAL/'status.json',prior)
    while pending or active:
        now=time.time()
        for name,item in list(active.items()):
            child=item['child'];code=child.poll()
            if code is None:continue
            folder=ROOT/'formal'/name;proof=folder/'verification.json'
            save(folder/f'exit-{child.pid}.json',dict(returncode=code,finished=now))
            if code==0 and proof.exists():
                v=read(proof);assert v['inputs_sha256']==source_sha and v['execution_sha256']==execution_sha and v['status']=='completed'
                completed.append(name)
            elif code==75:pending.append(name);cooldown[name]=now+60
            else:failures.append(dict(job=name,returncode=code,log=str(item['log'])))
            del active[name]
        sample=host_sample();processes=gpu_processes()
        if sample['oom_kill']!=initial['oom_kill']:failures.append(dict(reason='New host OOM'))
        for gpu in range(4):
            if not pending or failures or (ROOT/'pause-all').exists():continue
            if not safe(sample,gpu,initial['oom_kill']):continue
            here=[v for v in active.values() if v['gpu']==gpu]
            if not set(processes[gpu])<=contexts(gpu,controller):continue
            # Only one admission per GPU at a time, then model loading may overlap.
            if any(not (ROOT/'formal'/v['job']['name']/'context.json').exists() or
                read(ROOT/'formal'/v['job']['name']/'context.json')['process']!=process_identity(v['child'].pid) for v in here):continue
            candidates=[k for k in pending if cooldown.get(k,0)<=now]
            if here:
                model=here[0]['job']['model'];assert all(v['job']['model']==model for v in here)
                if len(here)>=choices[model]['workers_per_gpu']:continue
                candidates=[k for k in candidates if jobs[k]['model']==model]
            else:
                models={jobs[k]['model'] for k in candidates}
                if not models:continue
                def demand(m):
                    work=sum(jobs[k]['remaining_observations'] for k in candidates if jobs[k]['model']==m)
                    assigned=len({v['gpu'] for v in active.values() if v['job']['model']==m})
                    return work/choices[m]['observations_per_second']/(assigned+1)
                model=max(models,key=demand);candidates=[k for k in candidates if jobs[k]['model']==model]
            if not candidates:continue
            name=max(candidates,key=lambda k:jobs[k]['remaining_observations']);pending.remove(name);job=jobs[name]
            info=source['registry'][job['base']];folder=ROOT/'formal'/name;folder.mkdir(parents=True,exist_ok=True)
            ticket=folder/f'ticket-{time.time_ns()}.json'
            save(ticket,dict(job=job,controller=controller,gpu=gpu,issued=time.time(),inputs_sha256=source_sha,
                execution_sha256=execution_sha,initial_oom=initial['oom_kill']))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                PYTHONDONTWRITEBYTECODE='1',TRITON_CACHE_DIR=str(ORIGINAL/'triton'/('forest-Order-part0' if model=='forest' else f"{model}-Order")))
            for key in ('FOREST_NATIVE_GATED_NORM','PYTHONPATH','PRM_CUDA_MEMORY_FRACTION','PYTORCH_CUDA_ALLOC_CONF'):env.pop(key,None)
            log=folder/f'worker-{time.time_ns()}.log'
            with log.open('w') as stream:
                child=subprocess.Popen([info['python'],'-m',PACKAGE+'.worker','--ticket',str(ticket)],cwd=ROOT/'code',env=env,
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            active[name]=dict(child=child,gpu=gpu,job=job,log=log)
        state.update(status=('running' if active else 'paused' if (ROOT/'pause-all').exists() else 'queued_waiting_resources'),
            active={k:dict(pid=v['child'].pid,gpu=v['gpu'],job=v['job'],log=str(v['log'])) for k,v in active.items()},
            pending=pending,completed=completed,failures=failures,updated=time.time())
        save(ROOT/'status.json',state)
        if failures and not active:raise RuntimeError(failures)
        if (ROOT/'pause-all').exists() and not active:return
        if pending or active:time.sleep(5)
    state.update(status='aggregating',updated=time.time());save(ROOT/'status.json',state)
    # Original snapshot performs its own exact source and record checks.
    subprocess.run([PYTHON,'-m','experiments.group5_memoryfps_20261115.report'],cwd=ORIGINAL/'code',check=True)
    audit=preservation();audit.update(execution_manifest=manifest,execution_sha256=execution_sha,
        benchmark=benchmark,original_inputs_sha256=source_sha)
    save(OUT/'acceleration-audit.json',audit)
    state.update(status='completed',updated=time.time(),finished=time.time(),report=str(OUT/'metrics.json'))
    save(ROOT/'status.json',state)


if __name__=='__main__':
    try:run()
    except BlockingIOError:raise SystemExit('Existing controller owns this queue')
    except BaseException:
        state=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
        state.update(status='failed',updated=time.time(),error=traceback.format_exc());save(ROOT/'status.json',state);raise
