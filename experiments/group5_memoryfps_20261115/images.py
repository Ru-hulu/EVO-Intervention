"""Shared lossless native-frame cache, serialized per episode and CPU-only."""
import fcntl
import os
import subprocess
import sys
from .common import *


def prepare_images(row):
    root=Path(row['image_root']);proof=root/'verification.json'
    if proof.exists():
        d=read(proof)
        assert d['input']==dict(video_hashes=row['video_hashes'],frame_indices=row['frame_indices'])
        assert d['decoded_native_frames']==row['frames'] and d['lossless']
        expected={f'{f:08d}-{v}.png' for f in row['frame_indices'] for v,p in enumerate(row['videos']) if p}
        assert set(d['png_sha256'])==expected
        for name,h in d['png_sha256'].items(): assert sha(root/name)==h
        return root
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    env.pop('PYTHONPATH',None)
    subprocess.run(['/cache/cvpzhr/envs/forest-labels/bin/python','-m',PACKAGE+'.images'],
        input=json.dumps(row),text=True,env=env,cwd=Path(__file__).parents[2],check=True)
    return prepare_images(row)


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import av
    assert av.__version__=='19.0.2'
    from experiments.prm_five_groups_20261114 import eval_common
    row=json.load(sys.stdin);IMAGES.mkdir(parents=True,exist_ok=True)
    locks=IMAGES/'.locks';locks.mkdir(exist_ok=True)
    with (locks/(digest(row['key'])+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        eval_common.IMAGE_ROOT=IMAGES
        assert str(eval_common.ensure_images(row))==row['image_root']
