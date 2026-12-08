import math
from pathlib import Path
from .common import digest
from experiments.prm_five_groups_20261114.eval_common import trajectory_metrics
from experiments.soc_disrupted_eval_20261115.protocol import image_slots, prediction_valid


def validate_entry(row, entry):
    for key in ('key', 'suite', 'task_id', 'progress_sha256'):
        assert row[key] == entry[key], key
    frames = entry['source_frame_indices']
    assert frames[0] == 0 and frames[-1] == row['frames']-1
    assert all(type(f) is int and 0 <= f < row['frames'] for f in frames)
    assert all(a < b for a,b in zip(frames,frames[1:]))
    assert len(frames) == len(entry['timestamps']) == len(entry['target_pt'])
    assert entry['timestamps'] == [f/30 for f in frames]
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in entry['target_pt'])
    common = entry['common_scoring_indices']
    assert [frames[i] for i in common] == list(range(0,row['frames'],5)) == entry['common_scoring_native_frames']
    assert [entry['timestamps'][i] for i in common] == entry['common_scoring_timestamps']


def model_episode(row, entry):
    validate_entry(row, entry)
    root = Path(row['image_root'])
    # Truth and total episode duration never cross the prediction interface.
    return dict(key=row['key'], task=row['task_prompt'], positions=entry['source_frame_indices'],
        images=[[str(root/f'{f:08d}-{v}.png') if path else None for v,path in enumerate(row['videos'])]
                for f in entry['source_frame_indices']])


def scores(predictions, entry):
    selected = entry['common_scoring_indices']
    return dict(full_rate=trajectory_metrics(predictions,entry['target_pt'],entry['timestamps']),
        common_6fps=trajectory_metrics([predictions[i] for i in selected],
            [entry['target_pt'][i] for i in selected], entry['common_scoring_timestamps']))


def validate_record(record, row, entry, expected_identity, complete=False):
    assert record['identity'] == expected_identity
    n = len(record['predictions'])
    assert n <= len(entry['target_pt']) and (not complete or n == len(entry['target_pt']))
    for k in ('source_frame_indices','timestamps','target_pt'):
        assert record[k] == entry[k][:n], k
    assert len(record['raw_responses']) == len(record['input_audits']) == n
    assert all(v is None or prediction_valid(v) for v in record['predictions'])
    assert record['memory_enabled'] and record['source_video_sha256'] == row['video_hashes']
    audit = record['initialization']
    assert digest(audit) == record['initialization_sha256']
    assert audit['strict_final_state'] and audit['memory_enabled'] and audit['epoch']==1
    assert not audit['previous_text_used'] and not audit['future_endpoint_reference']
    for k in ('model','suite','checkpoint_sha256'):
        assert audit[k] == expected_identity[k]
    e = model_episode(row,entry)
    for i,a in enumerate(record['input_audits']):
        slots = image_slots(e,i,expected_identity['model'])
        assert a['playback_step']==i and a['playback_position']==e['positions'][i]
        assert [tuple(s) for s in a['input_playback_slots']] == slots
        assert a['input_images']==len(slots) and all(j<=i for j,_ in slots)
    return n
