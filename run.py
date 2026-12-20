"""Обучение, локальная оценка и сборка answer.csv."""
import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, set_seed

from src.data import ROOT, load
from src.metrics import evaluate
from src.model import Reader, fit
from src.predict import predict, vote
from src.pretrained import fetch, restore
from src.weights import download
from src.windows import windows

SEEDS = (42, 17, 73)


def save(test, pred, output):
    result = pd.DataFrame({'chat_id': test.chat_id, 'target_price': pred})
    assert len(result) == 3349 and result.chat_id.is_unique
    assert pred.str.strip().eq(pred).all() and pred.ne('').all()
    assert all(t == 'NONE' or any(not m['side'] and t in m['text'] for m in ms)
               for t, ms in zip(pred, test.messages))
    result.to_csv(output, index=False, encoding='utf-8')
    assert pd.read_csv(output, dtype=str, keep_default_na=False).equals(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--cache', type=Path, default=ROOT/'artifacts'/'encoders')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pretrained', action='store_true', help='Скачать готовые веса и получить ответ')
    mode.add_argument('--weights', type=Path, nargs=3, help='Веса для seed 42, 17 и 73')
    mode.add_argument('--predict', action='store_true', help='Использовать локальные веса после обучения')
    args = parser.parse_args()
    folder = ROOT/'artifacts'
    folder.mkdir(exist_ok=True)
    paths = args.weights or [folder/f'seed_{s}.pt' for s in SEEDS]
    replay = args.predict or args.weights is not None
    if replay and not all(p.is_file() for p in paths):
        parser.error('Для повторного запуска нужны три файла весов')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('Нужна CUDA с поддержкой BF16')
    torch.cuda.set_per_process_memory_fraction(.79)
    path = download(args.cache)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    assert tok.is_fast and tok.pad_token_id == 0 and tok.cls_token_id == 1
    if not replay and not args.pretrained:
        train = load(args.data, 'train')
        train_windows, skip = windows(train, tok)
        train_windows = [w for w in train_windows if w.owner not in skip]
        print('Обучение', len(train) - len(skip), 'диалогов, исключено', len(skip))
    val, test = load(args.data, 'val'), load(args.data, 'test')
    val_windows, _ = windows(val.drop(columns='target'), tok)
    test_windows, _ = windows(test, tok)
    valid, blind, metrics = [], [], {}
    for seed, checkpoint in zip(SEEDS, paths):
        set_seed(seed)
        model = Reader(path)
        if args.pretrained:
            restore(model, fetch(folder / 'weights-v1', seed))
        model = model.cuda()
        if replay:
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        elif not args.pretrained:
            fit(model, train_windows.copy(), seed)
            torch.save(model.state_dict(), checkpoint)
        valid.append(predict(model, val_windows, val))
        blind.append(predict(model, test_windows, test))
        metrics[str(seed)] = evaluate(val, valid[-1])
        print('Seed', seed, 'macro-F1', metrics[str(seed)]['macro_f1'], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    metrics['vote'] = evaluate(val, vote(valid))
    (folder/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n', encoding='utf8')
    save(test, vote(blind), ROOT/'answer.csv')
    print('Итоговый macro-F1', metrics['vote']['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
