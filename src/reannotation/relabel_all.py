#!/usr/bin/env python3
"""Full, automated, provenance-preserving Persian emotion reannotation.

The final dataset always contains ONE of seven labels per text. It does not claim
model-generated labels are human-verified truth. Original labels are kept separately.

Two models: Hes-Shenaas (7 labels; HATE / OTHER NOT treated as exact matches) and
Qwen3-4B-Instruct-2507 (Persian instruction-following with fixed one-class rubric).

Safe to restart. Already scored rows will not be sent to either model again.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
LABELS = ('happiness', 'sadness', 'surprise', 'anger', 'disgust', 'fear', 'neutral')
HES_MAP = {'HAPPY': 'happiness', 'SAD': 'sadness', 'SURPRISE': 'surprise',
           'ANGRY': 'anger', 'FEAR': 'fear'}
HES_MODEL = 'Reza2kn/Hes-Shenaas-v0.1'
QWEN_MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
SPLITS = ('train', 'val', 'test')

RUBRIC = '''تو متخصص برچسب‌گذاری احساس در متن‌های فارسی محاوره‌ای و رسمی هستی.
برای هر متن، فقط احساس غالب «نویسنده/گوینده» را تعیین کن، نه موضوع خبر یا احساس فردِ مورد اشاره.
پاسخ باید دقیقاً یکی از این هفت کلمهٔ انگلیسی باشد؛ هیچ توضیح، JSON، نشانه یا برچسب دوم نده:
happiness, sadness, surprise, anger, disgust, fear, neutral
قواعد:
- happiness: شادی، اشتیاق، ذوق، رضایت یا عشق مثبت آشکار.
- sadness: اندوه، دلتنگی، ناامیدی، غم، از دست دادن یا ناراحتی بدون خشم غالب.
- surprise: شگفتی یا شوک واقعی؛ هر سؤال یا علامت سؤال نشانهٔ تعجب نیست.
- anger: خشم، عصبانیت، کلافگی، اعتراض تند، گله یا سرزنش.
- disgust: چندش، انزجار و بیزاری شدید؛ شکایت معمولی را به اشتباه disgust نزن.
- fear: ترس شخصی، وحشت، نگرانی شدید از خطر، اضطراب مشخص.
- neutral: گزارش، نقل قول، پرسش معمولی یا متن بدون شواهد کافی از احساس شخص گوینده.
دربارهٔ متن عینی و خبری صرفاً به علت منفی بودن اتفاق، احساس منفی حدس نزن.
نفی را رعایت کن: «نمی‌ترسم» نشانهٔ fear نیست؛ «خوشحال نیستم» شادی آشکار نیست.
در طعنه، احساس واقعی نویسنده را تشخیص بده؛ اگر مبهم است، نزدیک‌ترین دسته را انتخاب کن.
اگر بیش از یک احساس وجود دارد، تنها احساس غالب را انتخاب کن. اگر هیچ‌کدام مشخص نیست، neutral.
هرگز برچسب خالی یا بیش از یکی از این هفت مورد ننویس.'''


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def all_rows():
    rows=[]
    for split in SPLITS:
        path=DATA/f'{split}_with_provenance.csv'
        if not path.exists():
            raise FileNotFoundError(f'Missing bundled dataset {path}')
        for r in read_csv(path):
            required={'source_row','text','label','key_hash'}
            if not required <= set(r):
                raise ValueError(f'Missing columns in {path}')
            if not r['text'].strip() or r['label'] not in LABELS:
                raise ValueError(f'Invalid source text or label at {r["source_row"]}')
            rows.append({'split':split, 'source_row':r['source_row'],
                         'key_hash':r['key_hash'], 'text':r['text'],
                         'original_label':r['label']})
    if len(rows)!=35313 or len({r['key_hash'] for r in rows})!=len(rows):
        raise ValueError('Input is not the expected 35,313 unique examples')
    return rows


def fingerprint(rows):
    s='\n'.join(f"{r['split']}:{r['key_hash']}:{r['original_label']}" for r in rows)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def check_manifest(rows):
    OUT.mkdir(parents=True,exist_ok=True)
    manifest={'sha256':fingerprint(rows),'row_count':len(rows),
              'hes_model':HES_MODEL,'qwen_model':QWEN_MODEL,
              'rubric_sha256':hashlib.sha256(RUBRIC.encode('utf-8')).hexdigest(),
              'note':'AI-assisted annotations, not verified gold labels; 105 diagnostic annotations excluded'}
    path=OUT/'relabel_manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=manifest:
            raise ValueError('Manifest changed! Move the old outputs out of this directory before rerunning.')
    else:
        path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')


def load_jsonl(path: Path, allowed_hashes: set[str], required: str) -> dict:
    found={}
    if not path.exists():return found
    with path.open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            if not line.strip():continue
            try:r=json.loads(line)
            except json.JSONDecodeError as exc:raise ValueError(f'Corrupted checkpoint {path.name} line {n}: {exc}')
            k=r.get('key_hash')
            if k not in allowed_hashes or required not in r:
                raise ValueError(f'Checkpoint key or value mismatch: {path} line {n}')
            if k in found:raise ValueError(f'Duplicate checkpoint entry: {k}')
            found[k]=r
    return found


def load_previous_v5_teacher(allowed_hashes):
    # Existing completed V5 audit is reused; never confuse OLD raw HATE/OTHER
    # with our disgust/neutral labels.
    possibilities=[ROOT.parent/'Persian_Emotion_Label_Audit_V5'/'evaluation'/'teacher_predictions_checkpoint.csv',
                   ROOT.parent/'Persian_Emotion_Label_Audit_V5'/'evaluation'/'training_label_audit.csv']
    source=next((x for x in possibilities if x.exists()),None)
    if source is None:return {}
    collected={}
    for r in read_csv(source):
        k=r.get('key_hash','')
        if k not in allowed_hashes or k in collected:continue
        try:
            probs=json.loads(r['teacher_probs_json'])
            if set(probs)!=set(HES_MAP)|{'HATE','OTHER'}:continue
            scores={label:float(p) for label,p in probs.items()}
            if any(x < 0 or x > 1 for x in scores.values()):continue
            collected[k]={'key_hash':k,'raw':max(scores,key=scores.get),'probs':scores}
        except (ValueError,TypeError,KeyError):continue
    print(f'Reused existing V5 teacher scores: {len(collected):,} from {source}',flush=True)
    return collected


def write_jsonl(f,record):
    f.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
    f.flush()


def run_hes(rows, reuse=True, batch_size=24):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path=OUT/'hes_teacher.jsonl'
    allowed={r['key_hash'] for r in rows}
    completed=load_jsonl(path,allowed,'raw')
    if reuse:
        prev=load_previous_v5_teacher(allowed)
        missing_reusable=[r for k,r in prev.items() if k not in completed]
        if missing_reusable:
            with path.open('a',encoding='utf-8') as f:
                for r in missing_reusable:write_jsonl(f,r)
            completed.update({r['key_hash']:r for r in missing_reusable})
    pending=[r for r in rows if r['key_hash'] not in completed]
    print(f'Hes teacher: {len(completed):,} cached, {len(pending):,} remaining',flush=True)
    if not pending:return completed
    tok=AutoTokenizer.from_pretrained(HES_MODEL)
    model=AutoModelForSequenceClassification.from_pretrained(HES_MODEL).to('cuda').eval()
    labels={int(k):str(v).upper() for k,v in model.config.id2label.items()}
    if set(labels.values())!=set(HES_MAP)|{'HATE','OTHER'}:
        raise ValueError(f'Unexpected Hes label taxonomy: {labels}')
    try:
        with torch.inference_mode(),path.open('a',encoding='utf-8') as f:
            for start in range(0,len(pending),batch_size):
                chunk=pending[start:start+batch_size]
                inp=tok([r['text'] for r in chunk],return_tensors='pt',padding=True,truncation=True,max_length=256).to('cuda')
                proba=torch.softmax(model(**inp).logits,dim=-1).cpu().tolist()
                for row,sc in zip(chunk,proba):
                    scores={labels[i]:float(v) for i,v in enumerate(sc)}
                    record={'key_hash':row['key_hash'],'raw':max(scores,key=scores.get),'probs':scores}
                    write_jsonl(f,record)
                    completed[row['key_hash']]=record
                if (start//batch_size)%50==0 or start+batch_size>=len(pending):
                    print(f'Hes additional {min(start+batch_size,len(pending)):,}/{len(pending):,}',flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return completed


# Accept only a SINGLE label. A malformed answer gets a deterministic retry.
# Any final fallback is explicitly marked, never silently credited to the model.
LABEL_PATTERN=re.compile(r'\b(happiness|sadness|surprise|anger|disgust|fear|neutral)\b',re.I)
PERSIAN_LABELS={'شادی':'happiness','خوشحالی':'happiness','غم':'sadness',
                'اندوه':'sadness','تعجب':'surprise','خشم':'anger','عصبانیت':'anger',
                'چندش':'disgust','انزجار':'disgust','ترس':'fear','خنثی':'neutral'}


def parse_qwen(raw: str) -> str|None:
    text=str(raw).strip().strip('`"\' ').lower()
    if text in LABELS:return text
    # Some model responses include 'Label: anger'; do not accept an echoed list.
    tokens=LABEL_PATTERN.findall(text)
    if len(tokens)==1:return tokens[0].lower()
    if len(tokens)>1:return None
    for persian,label in PERSIAN_LABELS.items():
        if text==persian:return label
    return None


def prompt_messages(text: str):
    return [{'role':'system','content':RUBRIC},
            {'role':'user','content':'متن برای برچسب‌گذاری:\n«'+text+'»\n\nفقط یک برچسب انگلیسی:'}]


def batch_generate(tok,model,texts,max_new_tokens=16):
    import torch
    tok.padding_side='left'
    conversations=[prompt_messages(s) for s in texts]
    inputs=tok.apply_chat_template(conversations,tokenize=True,add_generation_prompt=True,
                                   padding=True,truncation=True,max_length=768,
                                   return_dict=True,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        gen=model.generate(**inputs,do_sample=False,max_new_tokens=max_new_tokens,
                           pad_token_id=tok.eos_token_id)
    start=inputs['input_ids'].shape[1]
    return tok.batch_decode(gen[:,start:],skip_special_tokens=True)


def run_qwen(rows, teacher, batch_size=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path=OUT/'qwen_primary.jsonl'
    allowed={r['key_hash'] for r in rows}
    done=load_jsonl(path,allowed,'label')
    pending=[r for r in rows if r['key_hash'] not in done]
    print(f'Qwen semantic review: {len(done):,} cached, {len(pending):,} remaining',flush=True)
    if not pending:return done
    tok=AutoTokenizer.from_pretrained(QWEN_MODEL)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(QWEN_MODEL,dtype=torch.bfloat16,
                                               low_cpu_mem_usage=True).to('cuda').eval()
    try:
        with path.open('a',encoding='utf-8') as f:
            for start in range(0,len(pending),batch_size):
                chunk=pending[start:start+batch_size]
                try:
                    raw_outputs=batch_generate(tok,model,[r['text'] for r in chunk])
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print('Batch OOM: retrying examples individually',flush=True)
                    raw_outputs=[]
                    for r in chunk:raw_outputs.extend(batch_generate(tok,model,[r['text']]))
                for row,raw in zip(chunk,raw_outputs):
                    label=parse_qwen(raw)
                    issue='valid'
                    if label is None:
                        retry=batch_generate(tok,model,[row['text']],max_new_tokens=24)[0]
                        label=parse_qwen(retry)
                        raw+=' | RETRY: '+retry
                        issue='retried' if label else 'fallback'
                    if label is None:
                        tr=teacher.get(row['key_hash'],{})
                        label=HES_MAP.get(tr.get('raw',''),row['original_label'])
                    assert label in LABELS
                    r={'key_hash':row['key_hash'],'label':label,
                       'parse_status':issue,'raw_response':raw[:500]}
                    write_jsonl(f,r)
                    done[row['key_hash']]=r
                if (start//batch_size)%50==0 or start+batch_size>=len(pending):
                    print(f'Qwen reviewed {min(start+batch_size,len(pending)):,}/{len(pending):,}',flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return done


def adjudicate(source:dict,hes:dict,qwen:dict) -> dict:
    """One final class always; ambiguous HATE/OTHER are NEVER mapped directly."""
    original=source['original_label']
    label=qwen['label']
    raw=hes.get('raw','')
    probs=hes.get('probs',{})
    exact=HES_MAP.get(raw)
    sorted_ps=sorted((float(x) for x in probs.values()),reverse=True)
    prob=sorted_ps[0] if sorted_ps else 0.
    margin=sorted_ps[0]-sorted_ps[1] if len(sorted_ps)>1 else 0.
    if qwen.get('parse_status')=='fallback':
        if exact is not None:
            label=exact
        method='qwen_parse_failed_fallback'
    elif exact is None:
        method='qwen_taxonomy_unresolved'
    elif exact==label:
        method='two_model_agreement'
    elif prob>=0.90 and margin>=0.40:
        label=exact
        method='hes_strong_override'
    else:
        method='qwen_disagreement'
    if label not in LABELS:raise ValueError('Invalid final label')
    return {**source,'label':label,'qwen_label':qwen['label'],
            'hes_raw':raw,'hes_exact_label':exact or 'UNMAPPABLE',
            'hes_top_score':round(prob,6),'hes_margin':round(margin,6),
            'method':method,'label_changed':int(label!=original),
            'needs_optional_review':int(method in {'hes_strong_override','qwen_disagreement','qwen_parse_failed_fallback'})}


def write_table(path: Path,rows,columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def finalize(rows, teacher, qwen):
    annotated=[]
    for r in rows:
        k=r['key_hash']
        if k not in teacher or k not in qwen:
            raise ValueError(f'Prediction missing for {k}. Rerun to finish; no partial final output.')
        annotated.append(adjudicate(r,teacher[k],qwen[k]))
    assert len(annotated)==35313
    if any(r['label'] not in LABELS or not r['text'].strip() for r in annotated):
        raise ValueError('Missing/invalid final emotion: refusing export')
    if len({r['key_hash'] for r in annotated}) != len(annotated):
        raise ValueError('Duplicate hashes')
    full_cols=list(annotated[0])
    write_table(OUT/'ALL_35313_RELABELED_WITH_AUDIT.csv',annotated,full_cols)
    minimal_cols=['text','label']
    for split in SPLITS:
        group=[r for r in annotated if r['split']==split]
        write_table(OUT/f'{split}_RELABELED.csv',group,minimal_cols)
    write_table(OUT/'ALL_35313_RELABELED.csv',annotated,minimal_cols)
    write_table(OUT/'PRIORITY_OPTIONAL_REVIEW.csv',
                [r for r in annotated if r['needs_optional_review']],full_cols)
    counts=Counter(r['label'] for r in annotated)
    changes=Counter(r['split'] for r in annotated if r['label_changed'])
    summary={
        'total':len(annotated),
        'splits':{k:sum(r['split']==k for r in annotated) for k in SPLITS},
        'original_counts':dict(Counter(r['original_label'] for r in annotated)),
        'new_label_counts':dict(counts),
        'label_changed_count':sum(r['label_changed'] for r in annotated),
        'label_changed_by_split':dict(changes),
        'model_agreement_count':sum(r['method']=='two_model_agreement' for r in annotated),
        'methods':dict(Counter(r['method'] for r in annotated)),
        'human_verified_count':0,
        'warning':'AI-generated annotation labels only. No guarantee of truth. Relabeled test is NOT an independently human-verified benchmark. The 105 human-reviewed texts were excluded from this dataset.'}
    (OUT/'REANNOTATION_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=OUT/'REANNOTATED_DATASET_EXPORT.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zip_out:
        for filename in [f'{split}_RELABELED.csv' for split in SPLITS]+[
            'ALL_35313_RELABELED.csv','ALL_35313_RELABELED_WITH_AUDIT.csv',
            'REANNOTATION_SUMMARY.json','PRIORITY_OPTIONAL_REVIEW.csv']:
            zip_out.write(OUT/filename,arcname=filename)
    print('REANNOTATION COMPLETE: all 35,313 examples have exactly one valid emotion.',flush=True)
    print('Changed labels:',summary['label_changed_count'],flush=True)
    print('Distribution:',summary['new_label_counts'],flush=True)
    for split in SPLITS:
        print('Saved:',OUT/f'{split}_RELABELED.csv',flush=True)
    print('Saved:',OUT/'ALL_35313_RELABELED_WITH_AUDIT.csv',flush=True)
    print('Saved:',OUT/'REANNOTATION_SUMMARY.json',flush=True)
    print('DOWNLOAD THIS:',archive,flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--hes-batch-size',type=int,default=24)
    ap.add_argument('--qwen-batch-size',type=int,default=4)
    ap.add_argument('--ignore-v5-cache',action='store_true')
    args=ap.parse_args()
    if min(args.hes_batch_size,args.qwen_batch_size)<1:ap.error('Batch size must be positive')
    rows=all_rows();check_manifest(rows)
    print(f'Loaded {len(rows):,} recovered, unique texts; ONE output label per text.',flush=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU. Run under Python (GPU 20 GB) kernel in Coder.')
    teacher=run_hes(rows,reuse=not args.ignore_v5_cache,batch_size=args.hes_batch_size)
    labels=run_qwen(rows,teacher,batch_size=args.qwen_batch_size)
    finalize(rows,teacher,labels)

if __name__=='__main__':main()
