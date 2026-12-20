"""Публичные веса, зафиксированные на конкретных ревизиях. Данные не отправляются."""
import hashlib
import shutil

import time
from urllib.request import urlopen



SOURCES = {
    '19': ('ai-forever/ruRoberta-large','5192d064ca6ac67c14c40e017ce41612e010f05f',
           '291a66f96b85b5bde71c438b32833ec54884bf1d87b216950bbec30b9dcf407d',
           'config.json merges.txt vocab.json pytorch_model.bin'),
}


def download(cache):
    repo, rev, digest, files = SOURCES['19']
    base = cache/rev
    base.mkdir(exist_ok=True, parents=True)
    for name in files.split():
        dest = base/name
        if not dest.exists():
            temp = dest.with_suffix('.part')
            print(repo, name, flush=True)
            for attempt in range(3):
                try:
                    with urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',timeout=120) as r, temp.open('wb') as f:
                        shutil.copyfileobj(r, f, length=1024**2)
                    if name.endswith(('.bin','.safetensors')):
                        with temp.open('rb') as stream:
                            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                                raise ValueError('Weight checksum mismatch')
                    temp.replace(dest)
                    break
                except (OSError,ValueError):
                    if attempt==2:
                        raise
                    time.sleep(3)
    with dest.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
            raise ValueError('Weight checksum mismatch')
    return base
