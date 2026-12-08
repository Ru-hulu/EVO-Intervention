from pathlib import Path
from experiments.group5_memoryfps_20261115.common import read, save, sha, digest, identity, result_path, FPS, MODELS, SUITES, OUT

ROOT=Path('/cache/cvpzhr/setup/group5-throughput-20261115')
ORIGINAL=Path('/cache/cvpzhr/setup/group5-soc35-memory-fps-20261115')
PYTHON='/cache/cvpzhr/envs/forest-legacy-20261114/bin/python'
PACKAGE='experiments.group5_throughput_20261115'


def verify_source():
    source=read(ORIGINAL/'inputs.json');base=Path(__file__).parents[2]
    for p,h in source['source_code_sha256'].items():assert sha(base/p)==h,p
    manifest=read(ROOT/'execution.json')
    assert manifest['original_inputs_sha256']==sha(ORIGINAL/'inputs.json')
    for p,h in manifest['code_sha256'].items():assert sha(base/p)==h,p
    return source,manifest


def entries(source,fps):
    path=source['streams'][str(fps)]['path']
    assert sha(path)==source['streams'][str(fps)]['sha256']
    return {r['key']:r for r in read(path)['episodes']}
