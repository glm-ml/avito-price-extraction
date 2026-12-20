"""ruRoBERTa-large с общей линейной проекцией на начало и конец ответа."""
import math

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, get_linear_schedule_with_warmup, set_seed

from . import windows as span


class Reader(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            path, local_files_only=True, weights_only=True,
            use_safetensors=False, add_pooling_layer=False)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)
        self.drop = nn.Dropout(.15)
        self.encoder.get_input_embeddings().requires_grad_(False)
        # В словаре <pad> имеет ID 0, а <s> имеет ID 1.
        self.encoder.config.pad_token_id = 0

    def forward(self, ids, allowed):
        mask = ids.ne(0)
        positions = mask.long().cumsum(1) * mask.long() + 1
        state = self.encoder(input_ids=ids, attention_mask=mask,
                             position_ids=positions).last_hidden_state
        logits = self.head(self.drop(state)).float()
        return logits.masked_fill(~allowed[:, :, None], -1e9)


ALPHA = .5


def objective(logits, ws, alpha=ALPHA):
    # Исходная потеря = log Z для независимых границ минус log суммы весов верных пар.
    # Меняем только нормировку, оставляя все точные упоминания в числителе.
    b, width, _ = logits.shape
    turns = np.full((b,width), -1, dtype=np.int64)
    for i, w in enumerate(ws):
        turns[i,:len(w.offsets)] = [-1 if o is None else o[0] for o in w.offsets]
    turns[:,0] = -2  # CLS допустим только в паре с собой
    ids = torch.as_tensor(turns, device=logits.device)
    allowed = (ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] != -1)
    pairs = logits[:, :, 0, None] + logits[:, None, :, 1]
    joint = pairs.masked_fill(~allowed.triu(), -torch.inf).flatten(1).logsumexp(1)
    separate = logits.logsumexp(1).sum(1)
    return span.loss(logits, ws) + alpha*(joint-separate).mean()


def fit(model, windows, seed):
    """Два прохода по train. Накопление градиентов сохраняет размер батча 24."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW([
        dict(params=[p for p in model.encoder.parameters() if p.requires_grad], lr=1e-5),
        dict(params=model.head.parameters(), lr=4e-4)
    ], weight_decay=.01, fused=True)
    steps = 2 * len(span.batches(windows))
    scheduler = get_linear_schedule_with_warmup(opt, int(.08 * steps), steps)
    model.train()
    for epoch in range(2):
        rng.shuffle(windows)
        blocks = span.batches(windows)
        rng.shuffle(blocks)
        total = torch.zeros((), device='cuda')
        for n, block in enumerate(blocks, 1):
            opt.zero_grad(set_to_none=True)
            width = math.ceil(max(len(w.ids) for w in block) / 8) * 8
            size = max(k for k in (1, 2, 3, 4, 6, 8, 12, 24) if k * width <= 512)
            for i in range(0, len(block), size):
                sub = block[i:i+size]
                inputs = span.batch(sub, 'cuda', 0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    value = objective(model(*inputs), sub)
                (value * (len(sub) / len(block))).backward()
                total += value.detach() * len(sub)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            scheduler.step()
            if n % 300 == 0:
                print(seed, epoch + 1, n, '/', len(blocks), flush=True)
        loss = float(total) / len(windows)
        if not math.isfinite(loss):
            raise ValueError('Некорректное значение функции потерь')
        print('Seed', seed, 'эпоха', epoch + 1, 'loss', round(loss, 5), flush=True)
    opt.zero_grad(set_to_none=True)
