"""Detached A100 clock/queue: no desktop wakeup or open SSH session required."""
import argparse
import datetime
import fcntl
import os
import subprocess
import time
import traceback
from .common import *
from experiments.soc_disrupted_eval_20261115.guard import process_identity, alive, host_sample, gpu_processes, idle_safe


def run(not_before):
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():
        old=read(ROOT/'status.json')
        assert not alive(old.get('controller')), 'Existing controller is alive'
        if old.get('status')=='completed':return
    for p in ROOT.glob('*/**/status.json'):
        assert not alive(read(p).get('process')), f'Existing worker: {p}'
    source=read(ROOT/'inputs.json');verify_code(source);source_sha=sha(ROOT/'inputs.json')
    controller=process_identity(os.getpid());initial=host_sample()
    state=dict(status='scheduled',controller=controller,started=time.time(),updated=time.time(),not_before_epoch=not_before,
        inputs_sha256=source_sha,active={},completed=[],pending=[],failures=[],evaluation_started=False)
    schedule=dict(not_before_epoch=not_before,timezone='Asia/Shanghai',clock='remote A100 wall clock',
        originally_requested_local='2026-11-15T07:32:05+08:00',
        activation_local=datetime.datetime.fromtimestamp(not_before,datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        trigger='local heartbeat; immediate server admission after checks',desktop_required=False,ssh_session_required=False,
        input_fps=list(FPS),memory_enabled=True,max_gpus=4,inputs_sha256=source_sha)
    if (ROOT/'schedule.json').exists():assert read(ROOT/'schedule.json')==schedule
    else:save(ROOT/'schedule.json',schedule)
    save(ROOT/'queue.json',dict(smoke=build_jobs(source,'smoke'),formal=build_jobs(source,'formal'),
        scheduling='smoke gate first; four shards per model/suite, all five rates per shard; only idle GPUs',not_before_epoch=not_before))
    save(ROOT/'status.json',state)
    while not due(time.time(),not_before):
        state.update(updated=time.time(),remaining_seconds=max(0,not_before-time.time()))
        save(ROOT/'status.json',state);time.sleep(min(10,max(.1,not_before-time.time())))
    # Verify hashes again at the delayed entry point; never run stale weights.
    state.update(status='verifying_inputs',updated=time.time(),remaining_seconds=0);save(ROOT/'status.json',state)
    for p,h in source['frozen_files'].items():assert sha(p)==h,p
    for phase in ('smoke','formal'):
        tasks=build_jobs(source,phase)
        pending=[]
        for name,job in tasks.items():
            proof=ROOT/phase/name/'verification.json'
            if proof.exists():
                v=read(proof);assert v['inputs_sha256']==source_sha and v['status'] in ('passed','completed')
                state['completed'].append(dict(phase=phase,job=name))
            else:pending.append(name)
        pending.sort(key=lambda k:tasks[k]['estimated_work'],reverse=True)
        active={};stable={g:None for g in range(4)};cooldown={};failures=[]
        while pending or active:
            now=time.time()
            for gpu,item in list(active.items()):
                child=item['process'];code=child.poll()
                if code is None:continue
                folder=ROOT/phase/item['name'];proof=folder/'verification.json'
                save(folder/f'exit-{child.pid}.json',dict(returncode=code,finished=now))
                if code==0 and proof.exists():
                    value=read(proof);assert value['inputs_sha256']==source_sha and value['status'] in ('passed','completed')
                    state['completed'].append(dict(phase=phase,job=item['name']))
                elif code==75:
                    pending.append(item['name']);cooldown[item['name']]=now+120
                else:failures.append(dict(phase=phase,job=item['name'],returncode=code,log=str(item['log'])))
                del active[gpu];stable[gpu]=None
            sample=host_sample();processes=gpu_processes()
            if sample['oom_kill']!=initial['oom_kill']:
                failures.append(dict(reason='New host OOM; preserve existing outputs for inspection'))
            for gpu in range(4):
                if gpu in active or not idle_safe(sample,processes,gpu,initial['oom_kill']):
                    stable[gpu]=None;continue
                stable[gpu]=now if stable[gpu] is None else stable[gpu]
                if failures or not pending or now-stable[gpu]<30 or (ROOT/'pause-all').exists():continue
                name=next((k for k in pending if cooldown.get(k,0)<=now),None)
                if name is None:continue
                pending.remove(name);job=dict(tasks[name],name=name,phase=phase);info=source['registry'][job['base']]
                folder=ROOT/phase/name;folder.mkdir(parents=True,exist_ok=True)
                ticket=folder/f'ticket-{time.time_ns()}.json'
                save(ticket,dict(job=job,controller=controller,gpu=gpu,issued=time.time(),inputs_sha256=source_sha,initial_oom=initial['oom_kill']))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                    OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONDONTWRITEBYTECODE='1',
                    TRITON_CACHE_DIR=str(ROOT/'triton'/name))
                for key in ('FOREST_NATIVE_GATED_NORM','PYTHONPATH','PRM_CUDA_MEMORY_FRACTION'):env.pop(key,None)
                log=folder/f'worker-{time.time_ns()}.log'
                with log.open('w') as stream:
                    child=subprocess.Popen([info['python'],'-m',PACKAGE+'.worker','--ticket',str(ticket)],
                        cwd=ROOT/'code',env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                save(folder/f'launch-{child.pid}.json',dict(process=process_identity(child.pid),gpu=gpu,started=time.time()))
                active[gpu]=dict(process=child,name=name,log=log);stable[gpu]=None
            state.update(status='running' if active else 'queued_waiting_resources',phase=phase,pending=pending,
                active={str(g):dict(pid=j['process'].pid,job=j['name'],log=str(j['log'])) for g,j in active.items()},
                updated=time.time(),failures=failures,evaluation_started=phase=='formal')
            save(ROOT/'status.json',state)
            if failures and not active:raise RuntimeError(failures)
            if pending or active:time.sleep(10)
        save(ROOT/f'{phase}-gate.json',dict(status='passed',jobs=len(tasks),inputs_sha256=source_sha,finished=time.time()))
    state.update(status='aggregating',updated=time.time());save(ROOT/'status.json',state)
    from .report import report
    report()
    state.update(status='completed',phase='finished',updated=time.time(),finished=time.time(),report=str(OUT/'metrics.json'))
    save(ROOT/'status.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--not-before',type=float,required=True);a=p.parse_args()
    try:run(a.not_before)
    except BlockingIOError:
        raise SystemExit('An existing controller owns this queue; duplicate launch refused')
    except BaseException:
        state=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
        state.update(status='failed',updated=time.time(),error=traceback.format_exc());save(ROOT/'status.json',state)
        raise
