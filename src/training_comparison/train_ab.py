#!/usr/bin/env python3
"""Controlled 7-class ParsBERT training-data A/B experiment.

Requires the finished V5 label audit in /workspace/Persian_Emotion_Label_Audit_V5.
Trains independent fresh models; validation selects epoch, internal test stays unused.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

LABELS = ('happiness', 'sadness', 'surprise', 'anger', 'disgust', 'fear', 'neutral')
SEED = 20261126
DEFAULT_SOURCE = Path('/workspace/Persian_Emotion_Label_Audit_V5')
BASE_MODEL = 'HooshvareLab/bert-base-parsbert-uncased'


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f'Missing required file: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'text', 'label'} <= set(rows[0]):
        raise ValueError(f'{path}: expected nonempty CSV with text,label')
    for i, r in enumerate(rows, 2):
        if not r['text'].strip() or r['label'] not in LABELS:
            raise ValueError(f'{path} row {i}: invalid text or label')
    return rows


def make_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError('Expected equal nonempty prediction lists')
    per_class = {}
    for label in LABELS:
        tp = sum(a == label and b == label for a, b in zip(y_true, y_pred))
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {'f1': round(f1, 6), 'support': tp + fn,
                            'precision': round(precision, 6), 'recall': round(recall, 6)}
    return {'n': len(y_true),
            'accuracy': round(sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true), 6),
            'macro_f1': round(sum(v['f1'] for v in per_class.values()) / len(LABELS), 6),
            'per_class': per_class,
            'predicted_counts': dict(Counter(y_pred))}


def enforce_data_invariants(baseline: list[dict], filtered: list[dict], val: list[dict]) -> None:
    baseline_pairs = Counter((x['text'], x['label']) for x in baseline)
    filtered_pairs = Counter((x['text'], x['label']) for x in filtered)
    extra = filtered_pairs - baseline_pairs
    if extra:
        raise ValueError('Filtered training set unexpectedly contains altered or added labels/text')
    base_texts = {r['text'] for r in baseline}
    val_texts = {r['text'] for r in val}
    if base_texts & val_texts:
        raise ValueError('Training/validation overlap by identical text')


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encoded_dataset(rows: list[dict], tokenizer, max_len: int):
    import torch
    ids = {label: i for i, label in enumerate(LABELS)}
    encoded = tokenizer([x['text'] for x in rows], truncation=True,
                        max_length=max_len, padding=False)

    class Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            out = {key: val[index] for key, val in encoded.items()}
            out['labels'] = ids[rows[index]['label']]
            return out

    return Dataset()


def collator(tokenizer):
    import torch

    def batch_collate(items):
        labels = torch.tensor([item['labels'] for item in items], dtype=torch.long)
        feats = [{k: v for k, v in item.items() if k != 'labels'} for item in items]
        batch = tokenizer.pad(feats, padding=True, return_tensors='pt')
        batch['labels'] = labels
        return batch

    return batch_collate


def evaluate(model, dataloader, amp_enabled: bool):
    import torch
    model.eval()
    predictions, gold = [], []
    with torch.inference_mode():
        for batch in dataloader:
            labels = batch.pop('labels').tolist()
            batch = {k: v.to('cuda') for k, v in batch.items()}
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(**batch).logits
            indices = logits.argmax(dim=-1).cpu().tolist()
            gold.extend(LABELS[i] for i in labels)
            predictions.extend(LABELS[i] for i in indices)
    return make_metrics(gold, predictions), predictions


def train_one(name: str, rows: list[dict], val: list[dict], tokenizer,
              val_loader, weights, out: Path, args) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification

    seed_everything(args.seed)
    print(f'\n===== {name}: {len(rows):,} training rows =====', flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABELS),
        id2label={i: s for i, s in enumerate(LABELS)},
        label2id={s: i for i, s in enumerate(LABELS)},
        ignore_mismatched_sizes=True,
    ).to('cuda')
    # Loading a fresh classifier head is intentional: both arms share identical pretrained initialization.
    ds = encoded_dataset(rows, tokenizer, args.max_length)
    dataloader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=0, collate_fn=collator(tokenizer),
                            generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=0.01)
    total_steps = len(dataloader) * args.epochs
    warmup = max(1, int(total_steps * 0.06))
    def factor(step):
        if step < warmup:
            return max(0.01, (step + 1) / warmup)
        return max(0.05, (total_steps - step) / max(1, total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    amp_enabled = bool(torch.cuda.is_bf16_supported())
    results = {'name': name, 'n_train':len(rows), 'train_counts':dict(Counter(x['label'] for x in rows)),
               'epochs':[], 'best_epoch':None, 'best_val_macro_f1':-1.0}
    model_dir = out / name / 'best_model'
    result_file = out / name / 'training_log.json'
    model_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    global_step=0
    for epoch in range(1, args.epochs+1):
        model.train()
        running_loss=0.0
        for step, batch in enumerate(dataloader, 1):
            y = batch.pop('labels').to('cuda')
            batch = {k: v.to('cuda') for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(**batch).logits
                loss = criterion(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            global_step += 1
            if step % args.log_every == 0 or step == len(dataloader):
                print(f'{name} epoch {epoch}/{args.epochs}: '
                      f'batch {step}/{len(dataloader)}, running loss {running_loss/step:.3f}',
                      flush=True)
        metrics, _ = evaluate(model, val_loader, amp_enabled)
        print(f'{name} epoch {epoch}: VAL accuracy={metrics["accuracy"]:.3f} '
              f'macro-F1={metrics["macro_f1"]:.3f}', flush=True)
        epoch_record = {'epoch': epoch, 'training_loss':round(running_loss/len(dataloader),6),
                        'validation':metrics, 'steps':global_step}
        results['epochs'].append(epoch_record)
        if metrics['macro_f1'] > results['best_val_macro_f1']:
            model.save_pretrained(model_dir, safe_serialization=True)
            tokenizer.save_pretrained(model_dir)
            results['best_epoch'] = epoch
            results['best_val_macro_f1'] = metrics['macro_f1']
            results['best_val_accuracy'] = metrics['accuracy']
        result_file.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    results['duration_seconds'] = round(time.time()-start_time,1)
    result_file.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    del model, optimizer, dataloader, ds
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    ap.add_argument('--output', type=Path, default=Path('/workspace/Persian_Emotion_Training_AB_V6/evaluation'))
    ap.add_argument('--base-model', default=BASE_MODEL)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--eval-batch-size', type=int, default=48)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--learning-rate', type=float, default=2e-5)
    ap.add_argument('--log-every', type=int, default=150)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--mode', choices=['both', 'baseline', 'filtered'], default='both')
    args=ap.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.log_every) < 1:
        ap.error('Epochs, batch sizes and log interval must be positive')
    if args.max_length < 32 or args.max_length > 512:
        ap.error('Max length must be 32-512')
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Please use the Python GPU 20 GB kernel')
    origin=load_rows(args.source/'data'/'train_with_provenance.csv')
    filtered=load_rows(args.source/'data'/'train_candidate_filtered.csv')
    val=load_rows(args.source/'data'/'val.csv')
    enforce_data_invariants(origin,filtered,val)
    audit_summary=args.source/'evaluation'/'audit_summary.json'
    if not audit_summary.exists():
        raise FileNotFoundError('The V5 audit needs to be completed first: '+str(audit_summary))
    audit=json.loads(audit_summary.read_text(encoding='utf-8'))
    if audit['n_original_train'] != len(origin) or audit['n_candidate_train'] != len(filtered):
        raise ValueError('V5 audit count mismatch with current files')
    print(f'Confirmed: baseline={len(origin):,}, filtered={len(filtered):,}, '
          f'validation={len(val):,}. INTERNAL TEST IS NOT READ.', flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    seed_everything(args.seed)
    tok=AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    val_ds=encoded_dataset(val,tok,args.max_length)
    val_loader=DataLoader(val_ds,batch_size=args.eval_batch_size,shuffle=False,
                          num_workers=0,collate_fn=collator(tok))
    baseline_counts=Counter(row['label'] for row in origin)
    largest=max(baseline_counts.values())
    # Mild fixed class weighting; same loss function and class weights in BOTH arms.
    weights=torch.tensor([min(2.5,math.sqrt(largest/baseline_counts[label])) for label in LABELS],
                         dtype=torch.float32,device='cuda')
    print('Class weights (fixed across both arms):',
          dict(zip(LABELS,[round(v,3) for v in weights.cpu().tolist()])),flush=True)
    summary={'experiment': 'V6 controlled data-filtering study',
             'model': args.base_model, 'seed': args.seed, 'epochs': args.epochs,
             'batch_size':args.batch_size, 'learning_rate':args.learning_rate,
             'max_length':args.max_length,
             'validation_n':len(val),'test_policy':'Internal test NOT read or scored',
             'label_weights':'sqrt(max original frequency / class frequency), capped at 2.5',
             'arms':{}}
    final_path=args.output/'comparison_summary.json'
    for name,rows in [('baseline',origin),('filtered',filtered)]:
        if args.mode not in ('both',name):
            continue
        record=train_one(name,rows,val,tok,val_loader,weights,args.output,args)
        summary['arms'][name]={key:record[key] for key in
                                ('n_train','best_epoch','best_val_macro_f1','best_val_accuracy','train_counts')}
        final_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if len(summary['arms'])==2:
        base=summary['arms']['baseline']['best_val_macro_f1']
        filtered_score=summary['arms']['filtered']['best_val_macro_f1']
        summary['filtering_delta_macro_f1']=round(filtered_score-base,6)
        summary['filtering_delta_accuracy']=round(
            summary['arms']['filtered']['best_val_accuracy']-
            summary['arms']['baseline']['best_val_accuracy'],6)
        summary['winner_by_validation_macro_f1']='filtered' if filtered_score>base else 'baseline'
        final_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print('\n===== A/B RESULT (VALIDATION ONLY) =====',flush=True)
        for name,arm in summary['arms'].items():
            print(f'{name}: accuracy={arm["best_val_accuracy"]:.3f}, '
                  f'macro-F1={arm["best_val_macro_f1"]:.3f}', flush=True)
        print('Improvement in macro-F1 from filtering:',
              summary['filtering_delta_macro_f1'],flush=True)
    print('Saved:',final_path,flush=True)
    print('IMPORTANT: This experiment does not validate the true correctness of labels.',flush=True)

if __name__=='__main__':
    main()
