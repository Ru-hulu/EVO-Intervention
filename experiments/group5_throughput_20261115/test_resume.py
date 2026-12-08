"""Exercise old-worker interruption -> new-worker continuation on frozen mappings."""
import tempfile
import unittest
from .common import *
from .worker import run_episode
from experiments.group5_memoryfps_20261115.worker import run_episode as old_run
from experiments.group5_memoryfps_20261115.protocol import image_slots
from experiments.soc_disrupted_eval_20261115.engine import SafetyPause


class Fake:
    def __init__(self,audit):self.audit=audit;self.rebuilt=[];self.inferred=[]
    def begin(self,e):self.e=e;self.rebuilt=[]
    def rebuild_step(self,i):self.rebuilt.append(i)
    def predict_many(self,steps):
        result=[]
        for i in steps:
            self.inferred.append(i);slots=image_slots(self.e,i,self.audit['model'])
            result.append(dict(prediction=.5,raw_response='constant test output',input_audit=dict(
                playback_step=i,playback_position=self.e['positions'][i],input_playback_slots=slots,input_images=len(slots))))
        return result


class ContinuationTests(unittest.TestCase):
    def test_old_prefix_new_resume_and_completed_immutability(self):
        source=read(ORIGINAL/'inputs.json');row=min((r for r in source['episodes'] if r['suite']=='Order'),key=lambda r:r['frames'])
        entry=entries(source,6)[row['key']]
        for model in MODELS:
            with self.subTest(model=model),tempfile.TemporaryDirectory() as tmp:
                info=source['registry'][f'{model}-Order'];proof=read(ORIGINAL/'smoke'/f'{model}-Order'/'verification.json')
                batch=proof['choice']['batch_size'];backend=Fake(proof['initialization']);path=Path(tmp)/'curve.json'
                expected=identity(sha(ORIGINAL/'inputs.json'),info,row,entry)
                calls=0
                def interrupt():
                    nonlocal calls
                    calls+=1
                    if calls==3:raise SafetyPause('simulated interruption')
                with self.assertRaises(SafetyPause):old_run(backend,row,entry,expected,path,batch,interrupt)
                before=read(path.with_suffix('.partial.json'));n=len(before['predictions']);self.assertEqual(n,2*batch)
                backend=Fake(proof['initialization'])
                result=run_episode(backend,row,entry,expected,path,batch,dict(cpu_test=True))
                self.assertEqual(backend.rebuilt,list(range(n)));self.assertEqual(backend.inferred,list(range(n,len(entry['target_pt']))))
                for key in ('predictions','raw_responses','input_audits','source_frame_indices','timestamps','target_pt'):
                    self.assertEqual(digest(result[key][:n]),digest(before[key]))
                self.assertEqual(result['execution_segments'][0]['start_observation'],n)
                prior=sha(path);run_episode(Fake(proof['initialization']),row,entry,expected,path,batch,dict(cpu_test=True))
                self.assertEqual(sha(path),prior)
                wrong=dict(expected,checkpoint_sha256='wrong')
                with self.assertRaises(AssertionError):run_episode(backend,row,entry,wrong,path,batch,{})


if __name__=='__main__':unittest.main()
