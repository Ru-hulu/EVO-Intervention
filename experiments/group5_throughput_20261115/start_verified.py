"""Freeze successful evidence and immediately hand off to the detached queue."""
import os
import subprocess
import time
import traceback
from .common import *
from experiments.soc_disrupted_eval_20261115.guard import process_identity,alive


def main():
    save(ROOT/'handoff-status.json',dict(status='waiting_for_short_tests',updated=time.time()))
    while True:
        b=read(ROOT/'benchmark-status.json')
        f=read(ROOT/'forest-steady-status.json') if (ROOT/'forest-steady-status.json').exists() else {}
        assert b.get('status')!='failed' and f.get('status')!='failed',(b,f)
        if b.get('status')==f.get('status')=='completed':break
        time.sleep(3)
    assert not (ROOT/'execution.json').exists(),'Existing frozen execution; inspect before resuming'
    source=read(ORIGINAL/'inputs.json');code=ROOT/'code'
    for p,h in source['source_code_sha256'].items():assert sha(code/p)==h,p
    equivalence={}
    for model in MODELS:
        for suite in SUITES:
            p=ROOT/'probe'/f'{model}-equivalence-{suite}'/'equivalence.json';v=read(p)
            assert v['status']=='passed' and all(c['max_abs_difference']<=1e-6 for c in v['checks'])
            assert v['execution']['source_sha256']==sha(code/'experiments/group5_throughput_20261115/backend.py')
            equivalence[str(p)]=sha(p)
    cpu=read(ROOT/'cpu-verification.json');assert cpu['status']=='passed' and cpu['exit_code']==0
    assert cpu['test_source_sha256']==sha(code/'experiments/group5_throughput_20261115/test_resume.py')
    manifest=dict(original_inputs_sha256=sha(ORIGINAL/'inputs.json'),original_setup=str(ORIGINAL),output=str(OUT),
        original_core_unchanged=True,completed_outputs_immutable=True,prefix_append_only=True,
        native_batches_unchanged=True,weights_precision_memory_and_metrics_unchanged=True,
        code_sha256={str(p.relative_to(code)):sha(p) for p in sorted((code/'experiments/group5_throughput_20261115').glob('*.py'))},
        benchmark_results_sha256=sha(ROOT/'benchmark-results.json'),equivalence_sha256=equivalence,
        cpu_verification_sha256=sha(ROOT/'cpu-verification.json'),preserved_inventory_sha256=sha(ROOT/'preserved-inventory.json'),
        created=time.time(),trigger='User requested stop and verified throughput optimization; immediate continuation')
    save(ROOT/'execution.json',manifest)
    if (ROOT/'status.json').exists():assert not alive(read(ROOT/'status.json').get('controller'))
    with (ROOT/'controller.log').open('a') as log:
        child=subprocess.Popen([PYTHON,'-m',PACKAGE+'.controller'],cwd=code,env=os.environ.copy(),stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(ROOT/'handoff-status.json',dict(status='controller_started',process=process_identity(child.pid),updated=time.time(),
        execution_sha256=sha(ROOT/'execution.json'),controller_status=str(ROOT/'status.json')))


if __name__=='__main__':
    try:main()
    except BaseException:
        save(ROOT/'handoff-status.json',dict(status='failed',error=traceback.format_exc(),updated=time.time()));raise
