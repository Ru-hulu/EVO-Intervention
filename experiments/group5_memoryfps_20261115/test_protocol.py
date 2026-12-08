import unittest
from .common import due, build_jobs, digest, MODELS, SUITES
from .protocol import model_episode, validate_entry, scores, image_slots
from experiments.group5_native30_20261114.prepare_labels import sampling_indices


class ProtocolTests(unittest.TestCase):
    def test_no_early_admission(self):
        self.assertFalse(due(1794686579.999,1794686580))
        self.assertTrue(due(1794686580,1794686580))
        self.assertTrue(due(1794686581,1794686580))

    def test_all_curves_scheduled_exactly_once(self):
        source=dict(registry={f'{m}-{s}':dict(model=m,suite=s) for m in MODELS for s in SUITES},
            episodes=[dict(key=f'{s}/{i}',suite=s,frames=100+i) for s,n in zip(SUITES,(16,30,14)) for i in range(n)])
        self.assertEqual(len(build_jobs(source,'smoke')),9)
        jobs=build_jobs(source,'formal');self.assertEqual(len(jobs),36)
        seen=[]
        for j in jobs.values():
            rows=[r for r in source['episodes'] if r['suite']==j['suite']][j['shard']::j['shards']]
            seen += [(j['model'],r['key'],f) for r in rows for f in (30,24,18,12,6)]
        self.assertEqual(len(seen),900);self.assertEqual(len(set(seen)),900)

    def test_native_grid_and_causal_model_boundary(self):
        row=dict(key='State/S12/example',suite='State',task_id='S12',progress_sha256='abc',frames=61,
            task_prompt='Do the task.',image_root='/images',videos=['main','left','right'])
        for fps in (30,24,18,12,6):
            indices=sampling_indices(61,30,fps);common=list(range(0,61,5));positions={f:i for i,f in enumerate(indices)}
            entry=dict(key=row['key'],suite='State',task_id='S12',progress_sha256='abc',input_fps=fps,
                source_frame_indices=indices,timestamps=[i/30 for i in indices],target_pt=[i/60 for i in indices],
                common_scoring_indices=[positions[i] for i in common],common_scoring_native_frames=common,
                common_scoring_timestamps=[i/30 for i in common])
            validate_entry(row,entry);e=model_episode(row,entry)
            self.assertEqual(set(e),{'key','task','images','positions'})
            for model in MODELS:
                for i in range(len(indices)):
                    slots=image_slots(e,i,model)
                    self.assertTrue(all(j<=i for j,_ in slots))
                    self.assertEqual(len(slots),{'forest':3,'procvlm-2b':8,'robometer-4b':10}[model])
            self.assertEqual(image_slots(e,0,'procvlm-2b'),[(0,0)]*8)
            result=scores(entry['target_pt'],entry)
            self.assertAlmostEqual(result['full_rate']['pearson'],1)
            self.assertAlmostEqual(result['common_6fps']['spearman'],1)


if __name__=='__main__':unittest.main()
