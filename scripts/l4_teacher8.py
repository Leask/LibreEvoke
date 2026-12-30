"""L4.14: fetch only the reviewed public tokenizer and safetensors snapshot."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from l4_run import check, sha

REV = '77d193c791ed757ca307ee72715aa132723da912'
URL = f'https://huggingface.co/Qwen/Qwen3-Reranker-8B/resolve/{REV}'
FILES = {
    'README.md': (
        11286, '3676b39258ce19b719314331c8bab3086cedc9e4'),
    'config.json': (
        729, 'f4fd33d9c6d6a732a3d873dc76152079605ac43d'),
    'merges.txt': (
        1671853, '31349551d90c7606f325fe0f11bbb8bd5fa0d7c7'),
    'model-00001-of-00005.safetensors': (
        4027618768, '22cdfea4a13b7b3e866573800eeeb638fc38962940adf631d06dc03befed047a'),
    'model-00002-of-00005.safetensors': (
        4060268160, 'd2163b74137e35b4614bd2aa5bf27bcb07de4ca61c6962495feb968385eb0df8'),
    'model-00003-of-00005.safetensors': (
        4043508680, 'a5038caa78c817e8acce6806104869675938a33fd4e60ed038e9931d390d6989'),
    'model-00004-of-00005.safetensors': (
        3003274088, '247f85538c5996d4c296291b0e4004f618c9b17ca8cdc25d1fc726567eb15803'),
    'model-00005-of-00005.safetensors': (
        1242472576, '8ba41b93c2e4ec8339ad16b000bc977fde196aeac054956cbfc8c0186ee6d4cf'),
    'model.safetensors.index.json': (
        32878, '29f14152d58abefd2222fe519e0afca49075eb50'),
    'tokenizer.json': (
        11422654, 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
    'tokenizer_config.json': (
        9706, '7345216a0785dc7086e8c245b2a9d3896ce2b756'),
    'vocab.json': (
        2776833, '4783fe10ac3adce15ac8f358ef5462739852c569'),
}


def validate(path, size, pin):
    check(path.resolve() == path and path.stat().st_size == size, 'File size or path')
    if len(pin) == 64:
        digest = sha(path)
    else:
        raw = path.read_bytes()
        digest = hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()
    check(digest == pin, 'File digest')


def main(out):
    for name, (size, pin) in FILES.items():
        dst = out / name
        check(not dst.exists(), 'Existing destination')
        print('fetch', name, size)
        for _ in range(4):
            if dst.exists() and dst.stat().st_size >= size:
                break
            rc = subprocess.run([
                'curl', '-q', '-fsSL', '--proto', '=https', '--proto-redir',
                '=https', '--connect-timeout', '15', '--speed-limit', '4096',
                '--speed-time', '40', '--max-time', '850', '--continue-at', '-',
                '--output', dst, f'{URL}/{name}',
            ]).returncode
            if not rc:
                break
        validate(dst, size, pin)
    index = json.loads((out / 'model.safetensors.index.json').read_text())
    check(set(index['weight_map'].values()) ==
          {k for k in FILES if k.endswith('.safetensors')}, 'Shard inventory')
    check(json.loads((out / 'config.json').read_text())['model_type'] == 'qwen3',
          'Expected Qwen3')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
