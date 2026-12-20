"""Восстановление трёх моделей из исходного энкодера и изменений весов."""
import hashlib
import shutil
import time
from urllib.request import urlopen

import torch
from safetensors.torch import load_file

RELEASE = 'https://github.com/glm-ml/avito-price-extraction/releases/download/weights-v1'
DIGESTS = {
    42: 'adfa041cc493941018de65e6abd59d46c6cf3d30282521524241004cfffc7f54',
    17: '55926d2daa6070ca8186bec5acbf26926d14574f76ef3d071e91837bbc1395cc',
    73: '8c3723dec1612fcfb48871e56ba6a4e7fcf7896ccd2ebf3da358d807cffb285e',
}


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == digest


def fetch(folder, seed):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f'seed_{seed}.safetensors'
    if verified(dest, DIGESTS[seed]):
        return dest
    temp = dest.with_suffix('.part')
    for attempt in range(3):
        print('Загрузка', dest.name, flush=True)
        try:
            with urlopen(f'{RELEASE}/{dest.name}', timeout=120) as src, temp.open('wb') as out:
                shutil.copyfileobj(src, out, length=1024**2)
            if not verified(temp, DIGESTS[seed]):
                raise ValueError(f'Ошибка SHA-256 для {dest.name}')
            temp.replace(dest)
            return dest
        except (OSError, ValueError):
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(3)


@torch.no_grad()
def restore(model, path):
    changes = load_file(str(path), device='cpu')
    for name, param in model.named_parameters():
        if name.startswith('head.'):
            param.copy_(changes.pop(name))
        elif name in changes:
            param.add_(changes.pop(name))
            # В некоторых позициях сложение float32 теряет точность.
            # Для них сохранены индексы и точные итоговые значения.
            if name + '.idx' in changes:
                indices = changes.pop(name + '.idx').long()
                param.view(-1)[indices] = changes.pop(name + '.fix')
    if changes:
        raise ValueError('Файл изменений не соответствует архитектуре модели')
