#!/usr/bin/env python3
"""V8: fine-tune ONE ParsBERT on reannotated train; evaluate teacher val and 105 human examples.

No Qwen labels are treated as independently verified ground truth. The test split is
intentionally not read by this script. Created to run in BUas Coder GPU Jupyter.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

LABELS = ('happiness', 'sadness', 'surprise', 'anger', 'disgust', 'fear', 'neutral')
MODEL = 'HooshvareLab/bert-base-parsbert-uncased'
ROOT = Path(__file__).resolve().parent


def clean_text(s: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', s).replace('ي','ی').replace('ك','ک').split())


def load_examples(path: Path, label_key: str = 'label') -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'text', label_key}.issubset(reader.fieldnames or []):
            raise ValueError(f'{path.name}: expected text and {label_key} columns')
        data = []
        for lineno, row in enumerate(reader, 2):
            text = (row.get('text') or '').strip()
            label = (row.get(label_key) or '').strip().lower()
            if not text or label not in LABELS:
                raise ValueError(f'{path.name} line {lineno}: missing text or invalid label {label!r}')
            data.append({'text': text, 'label': label, 'row_id': (row.get('review_id') or '').strip()})
    if not data:
        raise ValueError(f'{path.name}: empty dataset')
    return data


def assert_disjoint(named: dict[str,list[dict]]) -> dict:
    sets = {}
    for name, rows in named.items():
        texts = [clean_text(x['text']) for x in rows]
        if len(set(texts)) != len(texts):
            raise ValueError(f'{name} has exact duplicate normalized texts')
        sets[name] = set(texts)
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            overlap = sets[a] & sets[b]
            if overlap:
                raise ValueError(f'DATA LEAKAGE: {len(overlap)} identical texts in {a} and {b}')
    return {name: len(v) for name,v in sets.items()}


def metrics(true: list[str], pred: list[str]) -> dict:
    if not true or len(true) != len(pred):
        raise ValueError('Mismatched or empty labels')
    result = {}
    for label in LABELS:
        tp = sum(a == label and b == label for a,b in zip(true,pred))
        fp = sum(a != label and b == label for a,b in zip(true,pred))
        fn = sum(a == label and b != label for a,b in zip(true,pred))
        p = tp/(tp+fp) if tp+fp else 0.0
        r = tp/(tp+fn) if tp+fn else 0.0
        f = 2*p*r/(p+r) if p+r else 0.0
        result[label] = {'precision':round(p,6),'recall':round(r,6),
                         'f1':round(f,6),'support':tp+fn}
    return {'n':len(true),
            'correct':sum(a==b for a,b in zip(true,pred)),
            'accuracy':round(sum(a==b for a,b in zip(true,pred))/len(true),6),
            'macro_f1':round(sum(x['f1'] for x in result.values())/len(LABELS),6),
            'per_class':result,
            'gold_counts':dict(Counter(true)),
            'pred_counts':dict(Counter(pred))}


def set_seed(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dataset_from_rows(rows, tok, max_length):
    import torch
    encoded = tok([x['text'] for x in rows], truncation=True, max_length=max_length,
                  padding=False)
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i):
            item={k: v[i] for k,v in encoded.items()}
            item['labels']=LABELS.index(rows[i]['label'])
            return item
    return DS()


def collate(tok):
    import torch
    def fn(items):
        labels=torch.tensor([x['labels'] for x in items], dtype=torch.long)
        feats=[{k:v for k,v in x.items() if k != 'labels'} for x in items]
        out=tok.pad(feats, padding=True, return_tensors='pt')
        out['labels']=labels
        return out
    return fn


def evaluate(model, loader, amp):
    import torch
    model.eval()
    gold,pred=[] , []
    with torch.inference_mode():
        for batch in loader:
            y=batch.pop('labels').tolist()
            inputs={k:v.to('cuda') for k,v in batch.items()}
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                logits=model(**inputs).logits
            ids=logits.argmax(dim=-1).cpu().tolist()
            gold.extend(LABELS[i] for i in y)
            pred.extend(LABELS[i] for i in ids)
    return metrics(gold,pred),pred


def write_json(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


def main():
    ap=argparse.ArgumentParser(description='Train ParsBERT on the fully relabeled V7 Persian dataset')
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--eval-batch-size',type=int,default=48)
    ap.add_argument('--learning-rate',type=float,default=2e-5)
    ap.add_argument('--max-length',type=int,default=128)
    ap.add_argument('--log-every',type=int,default=150)
    ap.add_argument('--seed',type=int,default=20261201)
    args=ap.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.eval_batch_size < 1:
        ap.error('epochs, batch-size, eval-batch-size must be positive')
    root=args.root.resolve()
    data=root/'data'
    out=root/'evaluation'
    best=root/'checkpoints'/'best_model'
    completed=out/'result_summary.json'
    if completed.exists():
        print('A completed run already exists:',completed)
        print('To train again, use a separate copy of the project (preserve this checkpoint).')
        return
    train=load_examples(data/'train_RELABELED.csv')
    val=load_examples(data/'val_RELABELED.csv')
    human=load_examples(data/'human_annotated_105_LOCAL.csv', 'human_label')
    counts=assert_disjoint({'train':train,'val':val,'human':human})
    print('✅ Split check:',counts,'test CSV is not read or used for tuning.',flush=True)
    print('Training label counts:', dict(Counter(x['label'] for x in train)),flush=True)

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('GPU not available. Select the Python (GPU 20GB) notebook kernel.')
    print('GPU:',torch.cuda.get_device_name(0), flush=True)
    set_seed(args.seed)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True)
    tr_ds=dataset_from_rows(train,tokenizer,args.max_length)
    va_ds=dataset_from_rows(val,tokenizer,args.max_length)
    hu_ds=dataset_from_rows(human,tokenizer,args.max_length)
    collator=collate(tokenizer)
    train_loader=DataLoader(tr_ds,batch_size=args.batch_size,shuffle=True,collate_fn=collator,
                            num_workers=0,generator=torch.Generator().manual_seed(args.seed))
    val_loader=DataLoader(va_ds,batch_size=args.eval_batch_size,shuffle=False,collate_fn=collator,num_workers=0)
    human_loader=DataLoader(hu_ds,batch_size=args.eval_batch_size,shuffle=False,collate_fn=collator,num_workers=0)
    model=AutoModelForSequenceClassification.from_pretrained(
        MODEL,num_labels=len(LABELS),id2label={i:lbl for i,lbl in enumerate(LABELS)},
        label2id={lbl:i for i,lbl in enumerate(LABELS)},ignore_mismatched_sizes=True).to('cuda')
    # The seven-class head is intentionally fresh; MLM pretraining heads may show as unexpected.
    train_counts=Counter(x['label'] for x in train)
    majority=max(train_counts.values())
    weight=torch.tensor([min(2.5,math.sqrt(majority/train_counts[lbl])) for lbl in LABELS],
                        device='cuda',dtype=torch.float32)
    print('Loss class weights:',{lbl:round(w,3) for lbl,w in zip(LABELS,weight.tolist())},flush=True)
    criterion=torch.nn.CrossEntropyLoss(weight=weight)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=0.01)
    total_steps=args.epochs*len(train_loader)
    warmup=max(1,int(total_steps*0.06))
    def lr_factor(step):
        if step<warmup: return max(0.01,(step+1)/warmup)
        return max(0.05,(total_steps-step)/max(1,total_steps-warmup))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    amp=torch.cuda.is_bf16_supported()
    print('BF16 mixed precision:',amp,'batches/epoch:',len(train_loader),flush=True)
    best.mkdir(parents=True,exist_ok=True)
    history=[]
    best_f1=-1.0; best_epoch=None
    start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train()
        loss_sum=0.0
        for step,batch in enumerate(train_loader,1):
            y=batch.pop('labels').to('cuda')
            inputs={k:v.to('cuda') for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                logits=model(**inputs).logits
                loss=criterion(logits.float(),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            scheduler.step()
            loss_sum+=loss.detach().item()
            if step%args.log_every==0 or step==len(train_loader):
                print(f'Epoch {epoch}/{args.epochs} batch {step}/{len(train_loader)} '
                      f'loss={loss_sum/step:.3f}',flush=True)
        vm,_=evaluate(model,val_loader,amp)
        print(f'EPOCH {epoch}: teacher-label VAL accuracy={vm["accuracy"]:.3f}, '
              f'macro-F1={vm["macro_f1"]:.3f}',flush=True)
        history.append({'epoch':epoch,'train_loss':round(loss_sum/len(train_loader),6),
                        'val_teacher':vm})
        if vm['macro_f1']>best_f1:
            best_f1=vm['macro_f1'];best_epoch=epoch
            model.save_pretrained(best,safe_serialization=True)
            tokenizer.save_pretrained(best)
            print('✅ Saved best validation checkpoint: epoch',epoch,flush=True)
        write_json(out/'training_log.json', {'epoch_history':history,'best_epoch':best_epoch,
                                                'best_val_macro_f1':best_f1,'elapsed_s':round(time.time()-start,1)})
    # Only the selected checkpoint is evaluated on the independent human reference labels.
    print('\nLoading best checkpoint for 105-human-label diagnostic evaluation...',flush=True)
    del model,optimizer
    gc.collect()
    torch.cuda.empty_cache()
    selected=AutoModelForSequenceClassification.from_pretrained(best).to('cuda').eval()
    hm,hpred=evaluate(selected,human_loader,amp)
    vm,_=evaluate(selected,val_loader,amp)
    human_csv=out/'human_105_predictions.csv'
    with human_csv.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['review_id','text','human_label','v8_prediction','correct'])
        writer.writeheader()
        for row,pred in zip(human,hpred):
            writer.writerow({'review_id':row['row_id'],'text':row['text'],
                             'human_label':row['label'],'v8_prediction':pred,
                             'correct':int(row['label']==pred)})
    summary={'experiment':'V8 ParsBERT trained on Qwen-assisted single-label Persian dataset',
             'base_model':MODEL,'labels':list(LABELS),'source':{'train':len(train),'val':len(val),
             'test_not_read':True,'human_diagnostic':len(human)},'training':{'epochs':args.epochs,
             'batch_size':args.batch_size,'learning_rate':args.learning_rate,'max_length':args.max_length,
             'class_weights':dict(zip(LABELS,[round(x,3) for x in weight.tolist()])),
             'best_epoch':best_epoch,'epoch_history':history,'duration_seconds':round(time.time()-start,1)},
             'best_validation_teacher_labels':vm,
             'human_105_single_annotator_diagnostic':hm,
             'reference_from_prior_experiments':{'parsbert_v2_correct_on_human_105':35,
             'hes_shenaas_correct_on_human_105':54},
             'limitations':['Validation labels were generated by an AI teacher: scores measure teacher agreement, not human truth.',
                            'Human 105 labels come from one annotator and were used in previous project exploration; diagnostic, not pristine untouched test.',
                            'The internal test_RELABELED.csv is intentionally never read in training or selection.']}
    write_json(completed,summary)
    print('\n========== FINISHED ==========',flush=True)
    print(f'Best epoch: {best_epoch} | teacher val accuracy={vm["accuracy"]:.3f}, macro-F1={vm["macro_f1"]:.3f}',flush=True)
    print(f'Human 105: {hm["correct"]}/105 accuracy={hm["accuracy"]:.3f}, macro-F1={hm["macro_f1"]:.3f}',flush=True)
    print('Previous ParsBERT 35/105; previous Hes Shenaas 54/105.',flush=True)
    print('Saved:',completed,flush=True)
    print('Saved:',human_csv,flush=True)
    print('Checkpoint:',best,flush=True)

if __name__=='__main__':
    main()
