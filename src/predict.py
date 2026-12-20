"""Извлечение фрагмента с сохранением авторского написания цены."""
import math

import numpy as np
import pandas as pd
import torch

from .windows import batch, batches

THRESHOLD = .39


def decode(window, scores, messages):
    # Достаточно хранить лучший старт слева в текущем сообщении.
    null = float(scores[0].sum())
    best = (-math.inf, 'NONE')
    turn = None
    for end, offset in enumerate(window.offsets):
        if offset is None:
            continue
        j, _, right = offset
        if j != turn:
            turn, start = j, end
        if scores[end, 0] > scores[start, 0]:
            start = end
        margin = float(scores[start, 0] + scores[end, 1]) - null
        if margin >= best[0]:
            left = window.offsets[start][1]
            best = (margin, messages[j]['text'][left:right])
    return best


@torch.inference_mode()
def predict(model, windows, frame):
    model.eval()
    best = {}
    for block in batches(windows):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            values = model(*batch(block, 'cuda', 0)).cpu().numpy()
        for w, scores in zip(block, values):
            candidate = decode(w, scores, frame.messages.iat[w.owner])
            if w.owner not in best or candidate[0] >= best[w.owner][0]:
                best[w.owner] = candidate
    rows = pd.DataFrame.from_dict(best, orient='index', columns=['margin', 'text']).sort_index()
    assert rows.index.equals(frame.index)
    confidence = 1 / (1 + np.exp(-rows.margin.clip(-50, 50)))
    text = rows.text.str.strip()
    return text.where((confidence >= THRESHOLD) & text.ne(''), 'NONE')


def vote(predictions):
    first, second, third = predictions
    # Если все три строки разные, оставляем первый ответ (seed 42).
    return first.where(second.ne(third), second)
