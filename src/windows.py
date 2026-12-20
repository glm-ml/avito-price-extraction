from dataclasses import dataclass
import math
import re

import numpy as np
import torch

CATEGORIES = {'Goods': 'товары', 'Realty': 'недвижимость', 'Services': 'услуги', 'Transport': 'транспорт'}
CONFIG = dict(max_length=256, overlap=64, batch_size=24)


@dataclass
class Window:
    owner: int
    ids: list
    offsets: list  # (номер реплики, начало, конец), None у продавца и служебных токенов
    gold: list


def windows(frame, tok):
    def encode(s):
        return tok.encode(s, add_special_tokens=False)
    roles = [encode('покупатель'), encode('продавец')]
    prefix = {k: [tok.cls_token_id, *encode(v), tok.sep_token_id] for k, v in CATEGORIES.items()}
    result = []
    skipped = set()
    for i, row in enumerate(frame.itertuples()):
        y = getattr(row, 'target', 'NONE')
        head = prefix[row.vertical]
        ids, offsets, hits = [], [], []
        for j, m in enumerate(row.messages):
            raw = m['text']
            s = re.sub(r'<[^<>]+>', lambda x: ' '*len(x[0]), raw)
            enc = tok(s, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
            ids.extend(roles[m['side']])
            offsets.extend([None]*len(roles[m['side']]))
            spans = enc['offset_mapping']
            if m['side']:
                offsets.extend([None]*len(spans))
            else:
                if y != 'NONE':
                    ends = {b: k for k, (_, b) in enumerate(spans)}
                    for k, (a, _) in enumerate(spans):
                        b = a + len(y)
                        if b in ends and s.startswith(y, a):
                            hits.append((len(ids)+k, len(ids)+ends[b]))
                offsets.extend((j, a, b) for a, b in spans)
            ids.extend(enc['input_ids'] + [tok.sep_token_id])
            offsets.append(None)
        capacity = CONFIG['max_length'] - len(head) - 1
        start = 0
        while True:
            stop = min(start+capacity, len(ids))
            shift = len(head)-start
            pairs = [(a+shift, b+shift) for a, b in hits if start <= a <= b < stop]
            result.append(Window(i, head+ids[start:stop]+[tok.sep_token_id],
                                 [None]*len(head)+offsets[start:stop]+[None], pairs or [(0, 0)]))
            if stop == len(ids):
                break
            start = stop-CONFIG['overlap']
    # У байтового токенизатора отдельные пробелы могут иметь нулевую длину.
    for w in result:
        w.offsets = [None if o and o[1] == o[2] else o for o in w.offsets]
        w.gold = [(i,j) for i,j in w.gold if i == 0 or (w.offsets[i] and w.offsets[j])] or [(0,0)]
    if 'target' in frame:
        aligned = {w.owner for w in result if w.gold[0][0]}
        skipped = set(frame.index[frame.target != 'NONE']) - aligned
    return result, skipped


def batch(ws, device, pad):
    width = math.ceil(max(len(w.ids) for w in ws)/8)*8
    ids = np.full((len(ws), width), pad, dtype=np.int64)
    allowed = np.zeros_like(ids, dtype=bool)
    for i, w in enumerate(ws):
        ids[i, :len(w.ids)] = w.ids
        allowed[i, :len(w.ids)] = [o is not None for o in w.offsets]
    allowed[:, 0] = True
    return torch.as_tensor(ids, device=device), torch.as_tensor(allowed, device=device)


def loss(logits, ws):
    # Суммируем вероятности только совпадающих пар, не склеивая разные упоминания.
    pairs = np.full((len(ws), max(len(w.gold) for w in ws), 2), -1, dtype=np.int64)
    for i, w in enumerate(ws):
        pairs[i, :len(w.gold)] = w.gold
    idx = torch.as_tensor(pairs, device=logits.device)
    lp = logits.log_softmax(dim=1).gather(1, idx.clamp_min(0)).sum(dim=2)
    return -lp.masked_fill(idx[:, :, 0] < 0, -torch.inf).logsumexp(1).mean()


def batches(ws):
    size = CONFIG['batch_size']
    ordered = sorted(ws, key=lambda w: len(w.ids))
    return [ordered[i:i+size] for i in range(0, len(ws), size)]
