#!/usr/bin/env python3
"""Audit source labels using a Persian emotion model without overwriting ground truth.

This is a *triage tool*, NOT a label-correction oracle.
Hes Shenaas HATE is not synonymous with disgust; OTHER is not neutral.
Training set only; validation/test CSV files are never read or modified here.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ('happiness', 'sadness', 'surprise', 'anger', 'disgust', 'fear', 'neutral')
EXACT_MAP = {'HAPPY': 'happiness', 'SAD': 'sadness', 'SURPRISE': 'surprise',
             'ANGRY': 'anger', 'FEAR': 'fear'}
MODEL_ID = 'Reza2kn/Hes-Shenaas-v0.1'
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'data' / 'train_with_provenance.csv'
OUTPUT = ROOT / 'evaluation'
RAW_COLUMNS = ['source_row','key_hash','text','source_label','teacher_raw','teacher_mapped_if_exact',
               'teacher_probability','teacher_margin','source_probability_if_exact','teacher_probs_json',
               'flag']


def flag_prediction(source: str, raw: str, prob: float, margin: float) -> str:
    """Confidence is only a relative heuristic, NOT a calibrated correctness probability."""
    raw = raw.upper()
    if raw in {'OTHER','HATE'}:
        return 'taxonomy_unresolved'
    if raw not in EXACT_MAP:
        raise ValueError('Unexpected teacher emotion: '+raw)
    if EXACT_MAP[raw] == source:
        return 'strong_agreement' if prob >= 0.70 and margin >= 0.20 else 'weak_agreement'
    return 'strong_conflict' if prob >= 0.90 and margin >= 0.40 else 'disagreement_uncertain'


def load_original(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        out = list(csv.DictReader(f))
    if not out or not {'source_row', 'key_hash', 'text', 'label'} <= set(out[0]):
        raise ValueError('Expected provenance CSV with source_row,key_hash,text,label')
    hashes = [r['key_hash'] for r in out]
    if len(hashes) != len(set(hashes)):
        raise ValueError('Recovered training data contains duplicate hashes')
    if any(r['label'] not in LABELS for r in out):
        raise ValueError('Unexpected label in source data')
    return out


def read_previous(path: Path, source: list[dict]) -> int:
    if not path.exists():
        return 0
    with path.open(encoding='utf-8-sig', newline='') as f:
        previous = list(csv.DictReader(f))
    if len(previous) > len(source):
        raise ValueError('Checkpoint is longer than input data')
    for i, r in enumerate(previous):
        if r['key_hash'] != source[i]['key_hash'] or r['source_label'] != source[i]['label']:
            raise ValueError(f'Audit checkpoint differs at row {i}; refuse to resume')
    return len(previous)


def create_raw_row(source: dict, prob_by_raw: dict[str, float]) -> dict:
    if set(prob_by_raw) != set(EXACT_MAP) | {'HATE','OTHER'}:
        raise ValueError(f'Unexpected model label set: {list(prob_by_raw)}')
    rank = sorted(prob_by_raw, key=prob_by_raw.get, reverse=True)
    raw = rank[0]
    top = float(prob_by_raw[raw])
    margin = top - float(prob_by_raw[rank[1]])
    rev = {v:k for k,v in EXACT_MAP.items()}
    source_prob = float(prob_by_raw[rev[source['label']]]) if source['label'] in rev else ''
    return {'source_row': source['source_row'], 'key_hash':source['key_hash'],
            'text':source['text'], 'source_label':source['label'],
            'teacher_raw': raw, 'teacher_mapped_if_exact': EXACT_MAP.get(raw,''),
            'teacher_probability':f'{top:.7f}', 'teacher_margin':f'{margin:.7f}',
            'source_probability_if_exact': f'{source_prob:.7f}' if source_prob != '' else '',
            'teacher_probs_json': json.dumps(prob_by_raw, ensure_ascii=False, sort_keys=True),
            'flag': flag_prediction(source['label'], raw, top, margin)}


def create_reports(source: list[dict], audit_path: Path, maximum_drop_fraction: float=0.10) -> dict:
    with audit_path.open(encoding='utf-8-sig', newline='') as f:
        predictions = list(csv.DictReader(f))
    if len(predictions) != len(source):
        raise ValueError('Do not construct training variant until ALL training rows were scored')
    if not 0 <= maximum_drop_fraction <= 0.20:
        raise ValueError('Max drop fraction must be 0 .. 0.20')
    by_flag = Counter(x['flag'] for x in predictions)
    by_label = Counter(x['label'] for x in source)
    conflicts = defaultdict(list)
    for i, pred in enumerate(predictions):
        if pred['flag']=='strong_conflict':
            conflicts[pred['source_label']].append((i, float(pred['teacher_probability']),
                                                     float(pred['teacher_margin'])))
    # Drop at most 10% per label and NEVER automatically rewrite a label.
    # Two taxonomy-mismatched classes are not filtered using the teacher model.
    drop = set()
    for label, items in conflicts.items():
        cap = int(by_label[label] * maximum_drop_fraction)
        for i, _, _ in sorted(items, key=lambda x:(x[1],x[2]), reverse=True)[:cap]:
            drop.add(i)

    # preserve source text,label compatibility for existing training scripts
    filtered = ROOT/'data'/'train_candidate_filtered.csv'
    flagged = OUTPUT/'review_queue.csv'
    all_audit = OUTPUT/'training_label_audit.csv'
    for target in [filtered,flagged,all_audit]:target.parent.mkdir(parents=True,exist_ok=True)

    with all_audit.open('w',encoding='utf-8-sig',newline='') as out_all, \
         filtered.open('w',encoding='utf-8-sig',newline='') as out_filter:
        w_all=csv.DictWriter(out_all,fieldnames=RAW_COLUMNS+['excluded_from_candidate'])
        w_all.writeheader()
        w_filter=csv.DictWriter(out_filter,fieldnames=['text','label']);w_filter.writeheader()
        for i,(orig,pred) in enumerate(zip(source,predictions)):
            w_all.writerow({**pred,'excluded_from_candidate': str(i in drop).lower()})
            if i not in drop:
                w_filter.writerow({'text':orig['text'],'label':orig['label']})

    # Review queue is a *suggestion*, not mandatory additional human annotation.
    # Per-class capped so that one category can't crowd out all others.
    ranking = defaultdict(list)
    for i,pred in enumerate(predictions):
        if pred['flag']=='strong_conflict':
            ranking[pred['source_label']].append((i, float(pred['teacher_probability']),
                                                 float(pred['teacher_margin'])))
    top = []
    for label,items in ranking.items():
        top += [i for i,_,_ in sorted(items, key=lambda x:(x[1],x[2]),reverse=True)[:30]]
    top = sorted(top,key=lambda i:float(predictions[i]['teacher_probability']),reverse=True)
    with flagged.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['text','source_label','teacher_raw',
                                       'teacher_probability','teacher_margin',
                                       'excluded_from_candidate','source_row'])
        w.writeheader()
        for i in top:
            p=predictions[i]
            w.writerow({k: (str(i in drop).lower() if k=='excluded_from_candidate' else p[k])
                        for k in w.fieldnames})

    report = {
        'method': 'Pretrained Hes-Shenaas model flags training labels (never relabels)',
        'n_original_train': len(source), 'n_candidate_train': len(source)-len(drop),
        'n_flagged_strong_conflict': by_flag['strong_conflict'],
        'n_removed_from_pilot':len(drop),
        'n_review_queue':len(top),
        'original_class_counts':dict(by_label),
        'candidate_class_counts':dict(Counter(source[i]['label'] for i in range(len(source)) if i not in drop)),
        'flags':dict(by_flag),
        'important_limits': [
            'Teacher model may have seen related data; not a cross-fitted quality estimate.',
            'HATE does not equal disgust and OTHER does not equal neutral: not auto-relabelled.',
            'Teacher probabilities are not calibrated correctness probabilities.',
            'No examples relabelled; at most 10% per class excluded from candidate training.',
            'Training only was audited; validation and internal test are unchanged.',
            'Filtering changes the training distribution; run controlled fixed-split experiment.',
        ],
        'teacher_model':MODEL_ID, 'max_drop_fraction_per_label':maximum_drop_fraction,
        'candidate_csv':str(filtered), 'review_csv':str(flagged),
    }
    (OUTPUT/'audit_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def run(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    source = load_original(INPUT)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    checkpoint = OUTPUT/'teacher_predictions_checkpoint.csv'
    n_done=read_previous(checkpoint,source)
    print(f'Training rows: {len(source):,}; checkpoint progress: {n_done:,}',flush=True)
    if n_done < len(source):
        if not torch.cuda.is_available():
            raise RuntimeError('Use the Python GPU 20 GB kernel (CUDA required for full audit)')
        tok=AutoTokenizer.from_pretrained(MODEL_ID)
        model=AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to('cuda').eval()
        cfg=model.config.id2label
        model_labels=[str(cfg.get(i, cfg.get(str(i), ''))).upper() for i in range(7)]
        if set(model_labels) != set(EXACT_MAP)|{'HATE','OTHER'}:
            raise ValueError('Unexpected checkpoint taxonomy '+repr(model_labels))
        with checkpoint.open('w' if n_done==0 else 'a',encoding='utf-8-sig' if n_done==0 else 'utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=RAW_COLUMNS)
            if n_done==0: writer.writeheader()
            for start in range(n_done,len(source),args.batch_size):
                chunk=source[start:start+args.batch_size]
                batch=tok([x['text'] for x in chunk],padding=True,truncation=True,
                          max_length=128,return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    raw=model(**batch).logits.softmax(dim=-1).float().cpu().tolist()
                for sample,probs in zip(chunk,raw):
                    row=create_raw_row(sample,{k:float(v) for k,v in zip(model_labels,probs)})
                    writer.writerow(row)
                f.flush()
                completed=start+len(chunk)
                if completed//1000 != start//1000 or completed==len(source):
                    print(f'Scored {completed:,}/{len(source):,}',flush=True)
        del model
        torch.cuda.empty_cache()
    report=create_reports(source,checkpoint,args.max_drop_fraction)
    print('\nLABEL AUDIT COMPLETE',flush=True)
    print('Flag breakdown:',report['flags'],flush=True)
    print('Candidate rows:',report['n_candidate_train'],'/',report['n_original_train'],flush=True)
    print('Saved:',OUTPUT/'audit_summary.json',flush=True)
    print('Saved:',ROOT/'data'/'train_candidate_filtered.csv',flush=True)
    print('Saved:',OUTPUT/'review_queue.csv',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch-size',type=int,default=24)
    ap.add_argument('--max-drop-fraction',type=float,default=0.10)
    args=ap.parse_args()
    if args.batch_size < 1:ap.error('batch size must be >=1')
    run(args)
