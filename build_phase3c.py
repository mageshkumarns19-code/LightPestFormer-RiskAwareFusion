import csv, io, json, hashlib, zipfile, collections
from pathlib import Path
from textwrap import dedent
from ntpath import basename, dirname

base=Path(__file__).parent
root=base.parent
audit_path=next((root/'upload').glob('*Phase3c*Results.zip'))
with zipfile.ZipFile(audit_path) as z:
    audit_bytes=z.read('phase3/resolved_manifest.csv')
    audit_summary=json.loads(z.read('phase3/audit_summary.json'))
    rows=list(csv.DictReader(io.StringIO(audit_bytes.decode('utf-8-sig'))))
assert len(rows)==104632 and audit_summary['split_counts']=={'train':73146,'val':15606,'test':15880}
assert all(r['sha256'] and r['pixel_sha256'] and not r['error'] and r['constant']=='False' and r['w']==r['h']=='224' for r in rows)
assert len({r['resolved_path'] for r in rows})==len(rows)
image_tree='/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed/INSECT204/INSECT204-A Novel Large-Scale Benchmark Dataset fo/INSECT204'
assert all(str(Path(r['resolved_path']).parent.parent)==image_tree for r in rows)
for r in rows:
    r['relative_image']=str(Path(r['resolved_path']).relative_to(image_tree))
    assert r['relative_image']==r['label']+'/'+basename(r['csv_path'])
    assert dirname(r['csv_path']).replace('\\','/').split('/')[-1]==r['label']
by=collections.defaultdict(list)
for r in rows: by[r['pixel_sha256']].append(r)
assert all(len({r['pixel_sha256'] for r in rows if r['sha256']==v})==1 for v in []) # byte->pixel consistency checked below efficiently
byte_to_pixel={}
for r in rows:
    assert byte_to_pixel.setdefault(r['sha256'],r['pixel_sha256'])==r['pixel_sha256']
excluded=[]
for g,rs in by.items():
    splits=sorted({r['split'] for r in rs}); labels=sorted({r['label'] for r in rs})
    for target in ('val','test'):
        t=sorted([r for r in rs if r['split']==target],key=lambda x:x['relative_image'])
        if not t: continue
        reasons=[]
        if len(splits)>1: reasons.append('cross_split_exact_pixel')
        if len(labels)>1: reasons.append('conflicting_taxon_label')
        if reasons: discard=t
        else:
            discard=t[1:]
            if discard: reasons=['within_split_redundant_exact_pixel']
        for r in discard: excluded.append({'split':target,'line':int(r['line']),'label':r['label'],'relative_image':r['relative_image'],'sha256':r['sha256'],'pixel_sha256':r['pixel_sha256'],'reasons':reasons,'group_splits':splits,'group_labels':labels,'group_size':len(rs),'retained_representative':None if reasons[0]!='within_split_redundant_exact_pixel' else t[0]['relative_image']})
excluded=sorted(excluded,key=lambda r:(r['split'],r['line']))
def digest_row(line,label,relative,sha):return (json.dumps([int(line),label,relative,sha],ensure_ascii=False,separators=(',',':'))+chr(10)).encode()
digests={}
for s in ('train','val','test'):
    h=hashlib.sha256()
    sr=[r for r in rows if r['split']==s]
    for i,r in enumerate(sr,2):
        assert int(r['line'])==i
        h.update(digest_row(i,r['label'],r['relative_image'],r['sha256']))
    digests[s]=h.hexdigest()
assert collections.Counter(r['split'] for r in excluded)=={'val':29,'test':33}
drop={(r['split'],r['line']) for r in excluded}
retain=[r for r in rows if (r['split'],int(r['line'])) not in drop]
for s in ('val','test'):
    ss=[r for r in retain if r['split']==s]
    assert len({r['label'] for r in ss})==204
    assert len({r['pixel_sha256'] for r in ss})==len(ss)
    other={r['pixel_sha256'] for r in rows if r['split']!=s}
    assert not any(r['pixel_sha256'] in other for r in ss)
proof={'audit_manifest_sha256':hashlib.sha256(audit_bytes).hexdigest(),'original_manifest_sha256':audit_summary['manifest_sha256'],'ordered_image_byte_digest':digests,'original_split_counts':audit_summary['split_counts'],'filtered_counts':{'val':15577,'test':15847},'pixel_duplicate_groups':126,'cross_split_pixel_groups':55,'conflicting_pixel_groups':5,'exclusions':excluded,'source_audit_summary':audit_summary}
with zipfile.ZipFile(next((root/'project_sources').glob('*.zip'))) as z:
    source=z.read('LightPestFormer_github/src/models_baseline.py').decode()
cells=[]
def md(s): cells.append(dict(cell_type='markdown',metadata={},source=dedent(s).strip().splitlines(True)))
def code(s): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=dedent(s).strip().splitlines(True)))
md("""
# LightPestFormer — Phase 3C: Exact-duplicate filtering and frozen-checkpoint smoke test

**This is a separate notebook. The previous integrity audit correctly blocked inference because of exact duplicate leakage.** This notebook uses the actual uploaded Phase 3B audit, not a newly fabricated split.

### Steps
1. Create a NEW private Kaggle notebook: `LightPestFormer_Phase3C_Clean_Manifest_Smoke`.
2. Import this notebook; attach your existing **insect204-preprocessed**, **lpf-ablation-ckpts**, **lpf-e2e-files**, and optionally **agropest12** datasets. Select the same versions used in the audit. No need to attach the prior 54 MB resolved manifest: the audited exclusion decisions and cryptographic fingerprints are embedded below.
3. First run with **CPU**, internet off and the default configuration. It verifies all three source CSV byte hashes and all 104,632 referenced image byte hashes (aggregated in each split in manifest order). This reuses the completed pixel audit only if current bytes match. It does not train or classify images; it writes a corrected evaluation manifest and exact-byte verification report. This can take some time.
4. If `correction_summary.json` reports PASS, review the outputs. For a later smoke test, select a GPU (if available), set `RUN_SMOKE=True`, `TRUST_OWN_WEIGHTS=True`, and if Ultralytics is unavailable set `INSTALL_ULTRALYTICS=True` and enable internet. Rerun from the beginning. If GPU is unavailable, explicitly set `ALLOW_CPU_SMOKE=True` for the 32-image smoke only. Do not run with untrusted checkpoints.
5. Share the output ZIP. No accuracy estimate will be produced by smoke inference.

### Scientific boundary
- Preserve original train / val / test source manifests and existing weights; never move, relabel or overwrite inputs.
- Keep historical training membership (including training-only duplicates) intact because the checkpoint has already been trained. Exclude **all** validation/test images in groups crossing splits or having conflicting labels; retain one lexicographically first image per same-label, within-evaluation exact-pixel group.
- Expected evaluation subsets: validation **15,577** (29 excluded); test **15,847** (33 excluded). Both retain 204 taxa. Exact filtering does not establish near-duplicate independence, nor does it retroactively remove train-only duplication or checkpoint selection on old validation data.
- The filtered test manifest is archived for traceability only, not used for smoke inference, gain fitting or model selection. It is not a new independent test benchmark. The eventual final study requires comprehensive near-duplicate grouping, split provenance, independent validation/testing, multiple backbones and seeds.
""")
code("""
# 1. CONFIGURATION — default: CPU manifest correction, no package installs, no model loading.
from pathlib import Path
import csv, json, hashlib, os, sys, ntpath, collections, random, time, subprocess, importlib.util, traceback
from concurrent.futures import ThreadPoolExecutor

DATA_ROOT = Path('/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed')
CSV_ROOT = DATA_ROOT / 'INSECT204'
IMAGE_TREE = CSV_ROOT / 'INSECT204-A Novel Large-Scale Benchmark Dataset fo' / 'INSECT204'
CLASSIFIER = Path('/kaggle/input/datasets/mageshkumarnagappan/lpf-ablation-ckpts/best_effnetb2_baseline.pth')
DETECTOR = Path('/kaggle/input/datasets/mageshkumarnagappan/lpf-e2e-files/best.pt')
OUT = Path('/kaggle/working/phase3c')
RUN_SMOKE = False
TRUST_OWN_WEIGHTS = False
INSTALL_ULTRALYTICS = False
ALLOW_CPU_SMOKE = False
SMOKE_N = 32
SEED = 42
WORKERS = 4
BATCH = 8
OUT.mkdir(parents=True, exist_ok=True)

def save_json(name,obj):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    tmp.replace(OUT/name)

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write_csv(name, rows, fields):
    tmp=OUT/(name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)

def digest_row(line,label,relative,sha):
    return (json.dumps([int(line),label,relative,sha],ensure_ascii=False,separators=(',',':'))+chr(10)).encode()
""")
md("""
## 2. Audit proof (do not edit)

The 62 evaluation exclusions and aggregate byte-hash fingerprints below were computed from your actual uploaded audit manifest. Confirming the original CSV fingerprints and the full ordered image-byte digests proves the same audited image bytes are being reused in all three splits (including training). The image-pixel duplicate conclusions therefore come from that original decoded-pixel audit, not from a fresh perceptual similarity check. This intentionally blocks on any mismatch instead of silently inventing a new split.
""")
# JSON string containing data; use repr which handles quotes.
code("AUDIT = json.loads("+repr(json.dumps(proof,ensure_ascii=False,separators=(',',':')))+")\nprint('Embedded audit:', AUDIT['audit_manifest_sha256'])\nprint('Exclusion records:', dict(collections.Counter(x['split'] for x in AUDIT['exclusions'])))")
code("""
# 3. Verify original CSVs, reconstruct paths exactly, verify ALL image bytes.
def load_original(split):
    p=CSV_ROOT/f'insect204_{split}.csv'
    got=file_sha(p)
    if got!=AUDIT['original_manifest_sha256'][split]:
        raise ValueError(f'{split}: original CSV SHA-256 mismatch: {got}. Attach the exact audited version; do not bypass.')
    raw=[]
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'filepath','label'}.issubset(reader.fieldnames or []):
            raise ValueError(f'{p}: missing filepath/label columns')
        for logical_line,r in enumerate(reader,2):
            y=(r['label'] or '').strip()
            original=(r['filepath'] or '').strip()
            parent=ntpath.basename(ntpath.dirname(original))
            name=ntpath.basename(original)
            if not y or not name or parent!=y or y in ('.','..') or '/' in y or chr(92) in y or name in ('.','..'):
                raise ValueError(f'{split} row {logical_line}: unexpected audited path/label')
            rel=y+'/'+name
            fp=IMAGE_TREE/y/name
            raw.append({'split':split,'line':logical_line,'csv_path':original,'label':y,'relative_image':rel,'filepath':str(fp)})
    if len(raw)!=AUDIT['original_split_counts'][split] or len({r['label'] for r in raw})!=204:
        raise ValueError(f'{split}: unexpected row count or label set')
    return raw

def verify_split(rows,split):
    h=hashlib.sha256()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i,(r,sha) in enumerate(zip(rows, ex.map(file_sha,(r['filepath'] for r in rows))),1):
            r['sha256']=sha
            h.update(digest_row(r['line'],r['label'],r['relative_image'],sha))
            if i%10000==0: print(f'{split}: byte-verified {i:,}/{len(rows):,}',flush=True)
    got=h.hexdigest()
    if got!=AUDIT['ordered_image_byte_digest'][split]:
        raise ValueError(f'{split}: image-byte digest mismatch. Current images are not proven identical to the audited dataset.')
    print(f'{split}: PASS — {len(rows):,} original image bytes match the prior audit.',flush=True)
    return got

def filter_evaluation(data,exclusions,expected_counts):
    drop={(x['split'],int(x['line'])):x for x in exclusions}
    if len(drop)!=len(exclusions): raise ValueError('Non-unique exclusion row IDs')
    observed=set(); result={}; removed=[]
    for sp in ('val','test'):
        keep=[]
        for row in data[sp]:
            key=(sp,int(row['line']))
            if key in drop:
                x=drop[key]
                if any(row[k]!=x[k] for k in ('label','relative_image','sha256')):
                    raise ValueError(f'Exclusion mapping does not match verified row: {key}')
                observed.add(key)
                removed.append({**row,**x,'reasons':';'.join(x['reasons']),'group_splits':';'.join(x['group_splits']),'group_labels':';'.join(x['group_labels'])})
            else: keep.append(row)
        if len(keep)!=expected_counts[sp]:
            raise ValueError(f'{sp}: filtered count {len(keep)} does not match {expected_counts[sp]}')
        result[sp]=keep
    if observed!=set(drop): raise ValueError('Not all exclusions matched the original manifests')
    return result,removed

CORRECTION_OK=False
save_json('correction_summary.json',{'status':'STARTED','exact_filter_verified':False})
try:
    started=time.monotonic()
    data={s:load_original(s) for s in ('train','val','test')}
    classes=sorted({r['label'] for r in data['train']})
    if any({r['label'] for r in data[s]}!=set(classes) for s in ('val','test')):
        raise ValueError('Original split label sets disagree')
    digests={s:verify_split(data[s],s) for s in ('train','val','test')}
    corrected,removed=filter_evaluation(data,AUDIT['exclusions'],AUDIT['filtered_counts'])
    # Verify again that filtered sets retain label coverage, disjoint paths and file hashes.
    # Pixel-exact disjointness is proven by audit exclusions + byte equality to that audit.
    for s in ('val','test'):
        keep=corrected[s]
        if {r['label'] for r in keep}!=set(classes): raise ValueError(f'{s}: lost taxon')
        if len({r['filepath'] for r in keep})!=len(keep) or len({r['sha256'] for r in keep})!=len(keep):
            raise ValueError(f'{s}: duplicate still present')
        other_bytes={r['sha256'] for t in ('train','val','test') if t!=s for r in data[t]}
        if any(r['sha256'] in other_bytes for r in keep): raise ValueError(f'{s}: remaining exact-byte leakage')
    fields=['filepath','label','split','line','relative_image','sha256','csv_path']
    write_csv('insect204_val_exact_filtered.csv',corrected['val'],fields)
    write_csv('insect204_test_exact_filtered.csv',corrected['test'],fields)
    write_csv('evaluation_exclusions.csv',removed,fields+['pixel_sha256','reasons','group_splits','group_labels','group_size','retained_representative'])
    save_json('classes_sorted.json',classes)
    write_csv('class_counts.csv',[{'label':c,**{s+'_original':collections.Counter(r['label'] for r in data[s])[c] for s in ()}} for c in []],['label']) if False else None
    original_counts={s:collections.Counter(r['label'] for r in data[s]) for s in data}
    retained_counts={s:collections.Counter(r['label'] for r in corrected[s]) for s in corrected}
    write_csv('class_counts.csv',[{'label':c,'train_original':original_counts['train'][c],'val_original':original_counts['val'][c],'val_filtered':retained_counts['val'][c],'test_original':original_counts['test'][c],'test_filtered':retained_counts['test'][c]} for c in classes],['label','train_original','val_original','val_filtered','test_original','test_filtered'])
    report={'status':'PASS','exact_filter_verified':True,'audit_manifest_sha256':AUDIT['audit_manifest_sha256'],
            'verified_original_manifest_sha256':AUDIT['original_manifest_sha256'],'verified_ordered_image_byte_digest':digests,
            'original_counts':{s:len(data[s]) for s in data},'filtered_evaluation_counts':{s:len(corrected[s]) for s in corrected},
            'excluded_counts':dict(collections.Counter(r['split'] for r in removed)),
            'exclusion_reason_counts':dict(collections.Counter(r['split']+': '+reason for x in AUDIT['exclusions'] for reason in x['reasons'] for r in [x])),
            'classes':len(classes),'output_sha256':{n:file_sha(OUT/n) for n in ['insect204_val_exact_filtered.csv','insect204_test_exact_filtered.csv','evaluation_exclusions.csv','classes_sorted.json','class_counts.csv']},
            'elapsed_seconds':time.monotonic()-started,'limitations':['No training change; train-only duplicates retained','Near-duplicate risk remains','Filtered test is historical and is NOT an independent new test set','Original validation was used for checkpoint selection; pilot is exploratory'],
            'test_inference_performed':False}
    save_json('correction_summary.json',report)
    CORRECTION_OK=True
    print(json.dumps(report,indent=2))
except Exception as exc:
    save_json('correction_summary.json',{'status':'BLOCKED','exact_filter_verified':False,'error':str(exc)})
    raise
""")
md("""
## 4. Optional smoke dependency setup

Only set INSTALL_ULTRALYTICS=True if RUN_SMOKE=True and Ultralytics is missing. Internet must be enabled to install packages from PyPI. If Kaggle cannot access the package index, attach an appropriate offline wheel/dependency dataset in a later step. No dependency installation runs during default CPU correction. This installs only if the package is absent, not an arbitrary upgrade to an existing Ultralytics installation.
""")
code("""
# 4. Optional install; guard model loading with explicit checkpoint trust.
SMOKE_READY=CORRECTION_OK and RUN_SMOKE and TRUST_OWN_WEIGHTS
if RUN_SMOKE and not SMOKE_READY:
    save_json('smoke_summary.json',{'status':'BLOCKED','reason':'Correction must pass and TRUST_OWN_WEIGHTS must be True for own verified checkpoints'})
    raise RuntimeError('Smoke blocked; verify your own checkpoint provenance before enabling trust.')
if SMOKE_READY:
    missing=[m for m in ('torch','torchvision','timm','numpy','PIL') if importlib.util.find_spec(m) is None]
    if missing:
        save_json('smoke_summary.json',{'status':'BLOCKED','reason':'Missing core packages','packages':missing})
        raise RuntimeError(f'Missing core packages: {missing}')
    if importlib.util.find_spec('ultralytics') is None:
        if not INSTALL_ULTRALYTICS:
            save_json('smoke_summary.json',{'status':'BLOCKED','reason':'Ultralytics missing; enable install and internet or attach compatible wheel'})
            raise RuntimeError('Ultralytics missing; enable INSTALL_ULTRALYTICS and internet or use compatible offline wheels.')
        try:
            subprocess.check_call([sys.executable,'-m','pip','install','ultralytics>=8.3,<9'])
        except Exception as e:
            save_json('smoke_summary.json',{'status':'BLOCKED','reason':'Ultralytics install failed','error':str(e)})
            raise
    save_json('smoke_summary.json',{'status':'READY_TO_LOAD','smoke_only':True})
else:
    save_json('smoke_summary.json',{'status':'NOT_REQUESTED','reason':'Default correction-only run; no checkpoint loaded, no images classified'})
    print('Correction only: no package install or model load.')
""")
md("""
## 5. Optional frozen-model checkpoint smoke test

The original Model A architecture is embedded verbatim from the supplied repository. Checkpoint loading must be strict; the class order must match the original training CSV. Detector labels must match the previously saved 12 AgroPest-12 categories. Smoke inference draws only 32 distinct validation images from the exact-filtered subset with a fixed seed, no test inference, no model updates, and no accuracy report. A run with zero valid crops reports incomplete instead of claiming the crop branch was tested.
""")
code("if SMOKE_READY:\n"+'\n'.join('    '+l if l else '' for l in source.splitlines()))
code("""
# 6. Smoke test; only after correction passes, explicitly selected mode, own trusted checkpoints.
if SMOKE_READY:
    try:
        import importlib.metadata as im
        import numpy as np
        import torch
        from PIL import Image
        import torchvision.transforms as T
        from ultralytics import YOLO
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
        if device=='cpu' and not ALLOW_CPU_SMOKE: raise RuntimeError('GPU not detected. Select Kaggle GPU or explicitly allow CPU smoke.')
        if not CLASSIFIER.is_file() or not DETECTOR.is_file(): raise FileNotFoundError('One or both paths to checkpoint files not found; attach exact versions.')
        ckpt_sha=file_sha(CLASSIFIER);det_sha=file_sha(DETECTOR)
        checkpoint=torch.load(CLASSIFIER,map_location='cpu',weights_only=True)
        if not isinstance(checkpoint,dict) or not {'state_dict','class_to_idx'}.issubset(checkpoint): raise ValueError('Unexpected classifier checkpoint layout')
        mapping=checkpoint['class_to_idx']
        if mapping!={c:i for i,c in enumerate(classes)}: raise ValueError('Checkpoint class order differs from audited original training labels')
        args=checkpoint.get('args',{}) or {}
        if args.get('img_size',224)!=224: raise ValueError('Unexpected classifier input size')
        model=EffB2Baseline(204,args.get('embed_dim',512),args.get('dropout',.4),False)
        state={k.removeprefix('module.'):v for k,v in checkpoint['state_dict'].items()}
        model.load_state_dict(state,strict=True)
        model=model.to(device).eval()
        for p in model.parameters(): p.requires_grad_(False)
        det=YOLO(str(DETECTOR))
        expected={'ants','bees','beetles','caterpillars','earthworms','earwigs','grasshoppers','moths','slugs','snails','wasps','weevils'}
        names={str(v).strip().lower() for v in (det.names.values() if isinstance(det.names,dict) else det.names)}
        if names!=expected or len(det.names)!=12: raise ValueError(f'Detector label mismatch: {det.names}')
        tf=T.Compose([T.Resize(255),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
        def predict(images):
            with torch.inference_mode():
                out=model(torch.stack([tf(x) for x in images]).to(device))
                if out.shape!=(len(images),204) or not torch.isfinite(out).all(): raise RuntimeError('Invalid classifier logits')
                pr=torch.softmax(out,dim=1).cpu().numpy()
            if not np.allclose(pr.sum(1),1,atol=1e-5): raise RuntimeError('Invalid probability sums')
            return pr
        def best_crop(result,size):
            if result.boxes is None or len(result.boxes)==0: return None,None
            j=int(result.boxes.conf.argmax().item())
            x1,y1,x2,y2=map(float,result.boxes.xyxy[j].cpu().tolist())
            conf=float(result.boxes.conf[j].item())
            if not all(np.isfinite([x1,y1,x2,y2,conf])): raise ValueError('Nonfinite detector box')
            w,h=size; bw=x2-x1; bh=y2-y1
            if bw<=0 or bh<=0: return None,None
            p=(int(max(0,x1-.1*bw)),int(max(0,y1-.1*bh)),int(min(w,x2+.1*bw)),int(min(h,y2+.1*bh)))
            if p[2]-p[0]<4 or p[3]-p[1]<4: return None,None
            return p,conf
        # Stratified smoke: choose distinct classes, then one validation image per class.
        if not 1<=SMOKE_N<=len(classes): raise ValueError('Smoke size must be between 1 and number of classes')
        by=collections.defaultdict(list)
        for r in corrected['val']: by[r['label']].append(r)
        rng=random.Random(SEED)
        selected=[rng.choice(by[c]) for c in rng.sample(sorted(by),SMOKE_N)]
        records=[]; global_probs=[]; local_probs=[]; detected_count=0; fallback_count=0
        started=time.monotonic()
        for offset in range(0,len(selected),BATCH):
            part=selected[offset:offset+BATCH]; images=[]
            for r in part:
                # Detect unexpected changes after verification (e.g. local mutable input).
                if file_sha(r['filepath'])!=r['sha256']: raise ValueError('Image changed after correction verification')
                with Image.open(r['filepath']) as im0:
                    if im0.size!=(224,224): raise ValueError('Unexpected image dimensions')
                    images.append(im0.convert('RGB'))
            G=predict(images); L=G.copy()
            output=det.predict(images,conf=.25,iou=.7,imgsz=640,device=device,verbose=False)
            if len(output)!=len(images): raise RuntimeError('Detector output count mismatch')
            boxes=[]; crops=[]; positions=[]
            for i,(res,image) in enumerate(zip(output,images)):
                box,conf=best_crop(res,image.size);boxes.append((box,conf))
                if box:
                    positions.append(i);crops.append(image.crop(box))
                else: fallback_count+=1
            if crops: L[positions]=predict(crops)
            detected_count+=len(crops)
            F=(G+L)/2
            for i,r in enumerate(part):
                box,conf=boxes[i]
                if box is None and not np.array_equal(G[i],L[i]): raise RuntimeError('Global fallback mismatch')
                if not np.isfinite(F[i]).all() or not np.isclose(F[i].sum(),1,atol=1e-5): raise RuntimeError('Invalid fused probabilities')
                records.append({'relative_image':r['relative_image'],'label':r['label'],'box':str(box) if box else '', 'detector_confidence':conf if box else '', 'global_class_idx':int(G[i].argmax()),'local_or_fallback_class_idx':int(L[i].argmax()),'fused_class_idx':int(F[i].argmax()),'global_fallback':box is None})
            global_probs.extend(G);local_probs.extend(L)
            print('Smoke images:',offset+len(part),'/',len(selected),flush=True)
        assert detected_count+fallback_count==len(selected)
        if np.allclose(np.array(global_probs),np.array(global_probs)[0],atol=1e-8,rtol=0) and len(selected)>1:
            raise RuntimeError('Classifier returned the same probability vector for all smoke images; check inputs/model.')
        write_csv('smoke_predictions.csv',records,['relative_image','label','box','detector_confidence','global_class_idx','local_or_fallback_class_idx','fused_class_idx','global_fallback'])
        np.savez_compressed(OUT/'smoke_probabilities.npz',global_prob=np.array(global_probs),local_prob=np.array(local_probs),paths=np.array([r['relative_image'] for r in selected],dtype=str),classes=np.array(classes,dtype=str))
        summary={'status':'PASS' if detected_count else 'INCOMPLETE_NO_VALID_CROPS','smoke_only':True,'device':device,'gpu_name':torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
                 'validation_images':len(selected),'test_images':0,'valid_crops':detected_count,'global_fallbacks':fallback_count,
                 'classifier_checkpoint_sha256':ckpt_sha,'detector_checkpoint_sha256':det_sha,'classifier_epoch':checkpoint.get('epoch'),'class_count':len(classes),'detector_labels':sorted(names),
                 'strict_checkpoint_loading':True,'validation_manifest_sha256':file_sha(OUT/'insect204_val_exact_filtered.csv'),'seed':SEED,
                 'detector_conf':.25,'detector_iou':.7,'detector_imgsz':640,'pad':.1,'elapsed_seconds':time.monotonic()-started,
                 'versions':{p:im.version(p) for p in ('torch','torchvision','timm','ultralytics','numpy','Pillow')},
                 'accuracy_reported':False,'notes':'Smoke validates execution/shape only; not performance or field localisation quality. Near duplicates remain unverified.'}
        save_json('smoke_summary.json',summary)
        print(json.dumps(summary,indent=2))
    except Exception as exc:
        save_json('smoke_summary.json',{'status':'BLOCKED','smoke_only':True,'error':str(exc),'exception':type(exc).__name__})
        raise
else:
    print('Smoke inference skipped. Review correction_summary.json before enabling.')
""")
md("""
## 7. Outputs and next step

**First CPU run:** send `correction_summary.json`, `evaluation_exclusions.csv`, and `class_counts.csv` (or the Kaggle output ZIP). The two filtered manifest files contain runtime paths into the original dataset. No test predictions are created.

**Optional smoke run after correction passes:** send `smoke_summary.json`, and if needed `smoke_predictions.csv`. No smoke accuracy is estimated. Then we can implement the exploratory gain estimator on the filtered validation subset (fit/tuning/internal holdout; the validation data previously selected the classifier), followed by a separate independent evaluation with better provenance and perturbation analysis.

Do not use this exact filtering as a new benchmark protocol for final claims. Train-only duplicates and near-duplicate risks remain. Do not train or tune on the historical test set.
""")
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=4)
# Clean up generator-only no-op and simplify reason counter before save.
for c in cells:
    if c['cell_type']=='code':
        s=''.join(c['source'])
        s='\n'.join(l for l in s.splitlines() if 'if False else None' not in l)
        s=s.replace("r['split']+': '+reason for x in AUDIT['exclusions'] for reason in x['reasons'] for r in [x]","x['split']+': '+reason for x in AUDIT['exclusions'] for reason in x['reasons']")
        c['source']=s.splitlines(True)
for i,c in enumerate(cells):
    if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
p=base/'LightPestFormer_Phase3C_Clean_Manifest_Smoke.ipynb'
p.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
print(p, len(cells),'cells',p.stat().st_size,'bytes')
print('Exclusions:',collections.Counter(r['split'] for r in excluded))
print('Expected retained:',collections.Counter(r['split'] for r in retain))
