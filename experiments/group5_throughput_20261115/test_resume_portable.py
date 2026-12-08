"""CPU-only resume checks with synthetic metadata and no original A100 files."""
import tempfile
import unittest
from pathlib import Path

from experiments.group5_memoryfps_20261115.common import MODELS, digest, identity, read, sha
from experiments.group5_memoryfps_20261115.worker import run_episode as old_run
from experiments.group5_native30_20261114.prepare_labels import sampling_indices
from experiments.soc_disrupted_eval_20261115.engine import SafetyPause
from .test_resume import Fake
from .worker import run_episode


class PortableContinuationTests(unittest.TestCase):
    def test_resume_preserves_prefix_and_completed_file_for_all_models(self):
        frames = sampling_indices(121, 30, 6)
        row = dict(key='Order/fixture', suite='Order', task_id='fixture', frames=121,
                   progress_sha256='synthetic-labels', task_prompt='Complete the fixture task.',
                   image_root='/unused/synthetic-images', videos=['main', 'left', 'right'],
                   video_hashes=['synthetic-main', 'synthetic-left', 'synthetic-right'])
        entry = dict(key=row['key'], suite=row['suite'], task_id=row['task_id'],
                     progress_sha256=row['progress_sha256'], input_fps=6,
                     source_frame_indices=frames, timestamps=[f / 30 for f in frames],
                     target_pt=[f / 120 for f in frames],
                     common_scoring_indices=list(range(len(frames))),
                     common_scoring_native_frames=frames,
                     common_scoring_timestamps=[f / 30 for f in frames])
        for model in MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                audit = dict(model=model, suite='Order', checkpoint_sha256='synthetic-checkpoint',
                             strict_final_state=True, memory_enabled=True, epoch=1,
                             previous_text_used=False, future_endpoint_reference=False)
                expected = identity('synthetic-inputs', audit, row, entry)
                path = Path(tmp) / 'curve.json'
                calls = 0

                def interrupt():
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        raise SafetyPause('simulated interruption')

                with self.assertRaises(SafetyPause):
                    old_run(Fake(audit), row, entry, expected, path, 2, interrupt)
                before = read(path.with_suffix('.partial.json'))
                count = len(before['predictions'])
                self.assertEqual(count, 4)
                backend = Fake(audit)
                result = run_episode(backend, row, entry, expected, path, 2, {'portable_test': True})
                self.assertEqual(backend.rebuilt, list(range(count)))
                self.assertEqual(backend.inferred, list(range(count, len(frames))))
                for key in ('predictions', 'raw_responses', 'input_audits',
                            'source_frame_indices', 'timestamps', 'target_pt'):
                    self.assertEqual(digest(result[key][:count]), digest(before[key]))
                self.assertEqual(result['execution_segments'][0]['start_observation'], count)
                saved = sha(path)
                run_episode(Fake(audit), row, entry, expected, path, 2, {})
                self.assertEqual(sha(path), saved)
                with self.assertRaises(AssertionError):
                    run_episode(Fake(audit), row, entry, dict(expected, checkpoint_sha256='wrong'), path, 2, {})


if __name__ == '__main__':
    unittest.main()
