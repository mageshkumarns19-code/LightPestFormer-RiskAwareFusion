from pathlib import Path
from textwrap import dedent
import zipfile, json, csv, io, hashlib, collections, random

base=Path(__file__).parent
root=base.parent
p=next((root/'upload').glob('*Exact-duplicate-Results.zip'))
with zipfile.ZipFile(p) as z:
    corr=json.loads(z.read('phase3c/correction_summary.json'))
    manifest=z.read('phase3c/insect204_val_exact_filtered.csv')
    vals=list(csv.DictReader(io.StringIO(manifest.decode('utf-8-sig'))))
    classes=json.loads(z.read('phase3c/classes_sorted.json'))
    excluded=list(csv.DictReader(io.StringIO(z.read('phase3c/evaluation_exclusions.csv').decode('utf-8-sig'))))
    assert corr['status']=='PASS' and corr['exact_filter_verified'] and len(vals)==15577
    assert hashlib.sha256(manifest).hexdigest()==corr['output_sha256']['insect204_val_exact_filtered.csv']
    assert not ({r['filepath'] for r in vals}&{r['filepath'] for r in excluded})
    assert sorted({r['label'] for r in vals})==classes and len(classes)==204
    assert len({r['sha256'] for r in vals})==len(vals)
    by=collections.defaultdict(list)
    for r in vals:
        assert r['split']=='val' and r['sha256'] and r['relative_image']
        by[r['label']].append(r)
    seed=42
    rng=random.Random(seed)
    chosen=[rng.choice(by[c]) for c in rng.sample(sorted(by),32)]
    samples=[{k:r[k] for k in ['label','relative_image','line','sha256','split']} for r in chosen]
    assert len({r['label'] for r in samples})==32
    PROOF={'source_correction_summary_sha256':hashlib.sha256(z.read('phase3c/correction_summary.json')).hexdigest(),
           'filtered_val_manifest_sha256':corr['output_sha256']['insect204_val_exact_filtered.csv'],
           'original_manifest_sha256':corr['verified_original_manifest_sha256'],
           'prior_verified_image_byte_digest':corr['verified_ordered_image_byte_digest'],
           'source_audit_manifest_sha256':corr['audit_manifest_sha256'],
           'validation_count':len(vals),'seed':seed,'classes':classes,'sample':samples}
with zipfile.ZipFile(next((root/'project_sources').glob('*.zip'))) as z:
    source=z.read('LightPestFormer_github/src/models_baseline.py').decode()
    source_hash=hashlib.sha256(source.encode()).hexdigest()
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':dedent(s).strip().splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':dedent(s).strip().splitlines(True)})
md("""
# LightPestFormer — Phase 3D: GPU checkpoint smoke test

**Purpose:** verify that the original EfficientNet-B2 Model A classifier and YOLO11n detector run on the existing, exact-filtered validation data. This is not a training run and does not report accuracy.

### Kaggle setup
1. Create a **new private** notebook named `LightPestFormer_Phase3D_GPU_Smoke`; import this file.
2. Attach the same audited versions of **insect204-preprocessed**, **lpf-ablation-ckpts**, and **lpf-e2e-files**. AgroPest-12 can optionally remain attached but is not needed for this inference.
3. Select a **GPU** accelerator (one GPU is sufficient; on a T4 ×2 session this notebook uses only GPU 0). Enable internet if the Ultralytics package must be installed.
4. Edit the first code cell, changing `TRUST_OWN_WEIGHTS = True` only if these are your own verified checkpoint files. PyTorch-based YOLO loading can execute checkpoint code. Leave all other settings unchanged; `INSTALL_ULTRALYTICS_IF_MISSING=True` installs only if absent.
5. Save & Run All (Commit). Share the output ZIP, especially `smoke_summary.json`.

The 32 validation examples (32 different taxa, seed 42) and SHA-256 fingerprints were extracted from your actual passing Phase 3C output. No need to attach the previous results ZIP. The notebook checks source CSV hashes, all 32 selected image bytes and the class mapping; **it does not rehash all 104,632 images**. The other images' exact-duplicate integrity is not reverified here and remains contingent on using the same audited Kaggle dataset versions. The previous checkpoint binary hashes were not recorded; this run records those hashes for subsequent runs.

Smoke test checks frozen model loading, 204-class probability arrays, detection/crop/fallback and fusion. No test images loaded, no checkpoint saved or modified, no model accuracy reported. Near-duplicate risk remains; the old validation split previously selected the classifier checkpoint. Therefore neither this smoke test nor the upcoming pilot is independent final evidence.
""")
code("""
# 1. CONFIGURATION
from pathlib import Path
import os, csv, json, hashlib, sys, subprocess, importlib.util, random, time, collections
DATA_ROOT = Path('/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed')
CSV_ROOT = DATA_ROOT / 'INSECT204'
IMAGE_TREE = CSV_ROOT / 'INSECT204-A Novel Large-Scale Benchmark Dataset fo' / 'INSECT204'
CLASSIFIER = Path('/kaggle/input/datasets/mageshkumarnagappan/lpf-ablation-ckpts/best_effnetb2_baseline.pth')
DETECTOR = Path('/kaggle/input/datasets/mageshkumarnagappan/lpf-e2e-files/best.pt')
OUT = Path('/kaggle/working/phase3d')
TRUST_OWN_WEIGHTS = False   # Change True only after confirming BOTH files are your own trusted checkpoints.
INSTALL_ULTRALYTICS_IF_MISSING = True
ALLOW_CPU_SMOKE = False     # Default expects a GPU; CPU fallback only by explicit choice.
BATCH = 8
OUT.mkdir(parents=True,exist_ok=True)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def save_json(name,data):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    tmp.replace(OUT/name)

def save_csv(name,rows,fields):
    tmp=OUT/(name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)

# Start a fresh run status even if later validation fails.
save_json('smoke_summary.json',{'status':'STARTED','accuracy_reported':False,'train_images_inferred':0,'test_images_inferred':0})
""")
md("""
## 2. Embedded Phase 3C evidence

This evidence is a compact deterministic sample of the verified, exact-filtered validation manifest. The full split hashes and previous validation-manifest fingerprint are included for provenance. Do not edit the proof or sample selection.
""")
code("PROOF=json.loads("+repr(json.dumps(PROOF,ensure_ascii=False,separators=(',',':')))+")\nMODEL_SOURCE_SHA256="+repr(source_hash)+"\nprint('Filtered evaluation parent: ',PROOF['validation_count'],'validation images; smoke sample:',len(PROOF['sample']))")
code("""
# 3. Preflight — source CSV checks and selected validation-image byte verification.
def validate_inputs():
    import ntpath
    original_manifest_sha256={}
    for s in ('train','val','test'):
        path=CSV_ROOT/f'insect204_{s}.csv'
        actual=sha256(path)
        if actual!=PROOF['original_manifest_sha256'][s]:
            raise ValueError(f'{s}: original CSV digest mismatch; attach the audited version.')
        original_manifest_sha256[s]=actual
    classes=PROOF['classes']
    if len(classes)!=204 or len(set(classes))!=204 or classes!=sorted(classes):
        raise ValueError('Invalid embedded training class order')
    with (CSV_ROOT/'insect204_train.csv').open(encoding='utf-8-sig',newline='') as f:
        train_labels={r['label'].strip() for r in csv.DictReader(f)}
    if train_labels!=set(classes): raise ValueError('Original train CSV label set mismatch')
    with (CSV_ROOT/'insect204_val.csv').open(encoding='utf-8-sig',newline='') as f:
        validation_map={i:r for i,r in enumerate(csv.DictReader(f),2)}
    sample=PROOF['sample']
    if len(sample)!=32 or len({r['relative_image'] for r in sample})!=32 or len({r['label'] for r in sample})!=32:
        raise ValueError('Embedded sample must contain 32 distinct validation images/taxa')
    verified=[]
    for r in sample:
        if r['split']!='val' or r['label'] not in train_labels:
            raise ValueError('Unexpected sample source or taxon')
        cv=validation_map.get(int(r['line']))
        if not cv: raise ValueError('Selected source validation row missing')
        label=cv['label'].strip()
        historical_path=cv['filepath'].strip()
        relative=label+'/'+ntpath.basename(historical_path)
        if (label!=r['label'] or relative!=r['relative_image'] or
            ntpath.basename(ntpath.dirname(historical_path))!=label):
            raise ValueError(f'Selected row does not match source validation row {r["line"]}')
        path=IMAGE_TREE / Path(relative)
        tree=IMAGE_TREE.resolve()
        if not path.resolve().is_relative_to(tree):
            raise ValueError('Sample path escaped original image tree')
        actual=sha256(path)
        if actual!=r['sha256']: raise ValueError(f'Selected image digest mismatch: {relative}')
        verified.append({**r,'filepath':str(path)})
    if not CLASSIFIER.is_file() or not DETECTOR.is_file(): raise FileNotFoundError('One or both original checkpoint files missing')
    info={'status':'PASS','source_csv_hashes':original_manifest_sha256,'prior_filtered_val_manifest_sha256':PROOF['filtered_val_manifest_sha256'],
          'source_correction_summary_sha256':PROOF['source_correction_summary_sha256'],'previously_audited_validation_count':PROOF['validation_count'],
          'verified_sample_images':len(verified),'distinct_taxa':len({r['label'] for r in verified}),
          'checkpoint_paths':{'classifier':str(CLASSIFIER),'detector':str(DETECTOR)},
          'full_image_audit_repeated':False}
    save_json('preflight.json',info)
    save_csv('verified_smoke_sample.csv',verified,['split','line','label','relative_image','filepath','sha256'])
    print(json.dumps(info,indent=2)); return verified

try:
    selected=validate_inputs()
    if not TRUST_OWN_WEIGHTS:
        raise RuntimeError('Checkpoints not yet trusted. Confirm both files are your own and set TRUST_OWN_WEIGHTS=True in cell 1.')
except Exception as e:
    save_json('smoke_summary.json',{'status':'BLOCKED','stage':'preflight_or_trust','error':str(e),'accuracy_reported':False,'train_images_inferred':0,'test_images_inferred':0})
    raise
""")
md("""
## 4. GPU and dependency verification
Only install Ultralytics if it is missing. Do not upgrade PyTorch, timm or torchvision manually. Capture exact runtime versions. If installation fails, share the blocked report rather than switching checkpoint versions.
""")
code("""
# 4. Dependency setup and GPU readiness.
try:
    core=('torch','torchvision','timm','numpy','PIL')
    missing=[m for m in core if importlib.util.find_spec(m) is None]
    if missing: raise RuntimeError(f'Core packages missing: {missing}; use a standard Kaggle GPU image')
    import torch
    if not torch.cuda.is_available() and not ALLOW_CPU_SMOKE:
        raise RuntimeError('No CUDA GPU detected. Enable Kaggle GPU accelerator; CPU requires explicit ALLOW_CPU_SMOKE=True.')
    if importlib.util.find_spec('ultralytics') is None:
        if not INSTALL_ULTRALYTICS_IF_MISSING: raise RuntimeError('Ultralytics absent; enable install and Kaggle internet or attach compatible offline wheels')
        subprocess.check_call([sys.executable,'-m','pip','install','ultralytics>=8.3,<9'])
    import importlib.metadata as im
    import numpy as np
    import torchvision.transforms as T
    from PIL import Image
    from ultralytics import YOLO
    import timm
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    versions={p:im.version(p) for p in ('torch','torchvision','timm','ultralytics','numpy','Pillow')}
    runtime={'device':device,'cuda_device_count':torch.cuda.device_count(),'gpu_name':torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
             'torch_cuda_runtime':torch.version.cuda,'packages':versions}
    save_json('runtime.json',runtime);print(json.dumps(runtime,indent=2))
except Exception as e:
    save_json('smoke_summary.json',{'status':'BLOCKED','stage':'runtime_setup','error':str(e),'accuracy_reported':False,'train_images_inferred':0,'test_images_inferred':0})
    raise
""")
md("""
## 5. Load the original classifier definition

The model definition below is copied verbatim from your original `src/models_baseline.py` in the LightPestFormer repository. The classifier is instantiated with pretrained=False, loaded strictly from your local trained checkpoint, frozen and set to evaluation mode.
""")
code(source)
code("""
# 6. Checkpoint verification and strict model loading.
try:
    random.seed(PROOF['seed']);np.random.seed(PROOF['seed']);torch.manual_seed(PROOF['seed'])
    if device.startswith('cuda'): torch.cuda.manual_seed_all(PROOF['seed'])
    checkpoint_hash=sha256(CLASSIFIER)
    detector_hash=sha256(DETECTOR)
    ckpt=torch.load(CLASSIFIER,map_location='cpu',weights_only=True)
    if not isinstance(ckpt,dict) or not {'state_dict','class_to_idx'}.issubset(ckpt):
        raise ValueError('Unexpected classifier checkpoint layout; original checkpoint must contain state_dict and class_to_idx')
    expected_map={c:i for i,c in enumerate(PROOF['classes'])}
    if ckpt['class_to_idx']!=expected_map: raise ValueError('Checkpoint class map differs from original train label order')
    args=ckpt.get('args',{}) or {}
    if args.get('img_size',224)!=224: raise ValueError('Original classifier checkpoint image size not 224')
    model=EffB2Baseline(num_classes=204,embed_dim=args.get('embed_dim',512),dropout=args.get('dropout',.4),pretrained=False)
    state={k.removeprefix('module.'):v for k,v in ckpt['state_dict'].items()}
    if len(state)!=len(ckpt['state_dict']): raise ValueError('Duplicate state keys after prefix normalization')
    loaded=model.load_state_dict(state,strict=True)
    model=model.to(device).eval().requires_grad_(False)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    del state
    det=YOLO(str(DETECTOR))
    names={str(v).strip().lower() for v in (det.names.values() if isinstance(det.names,dict) else det.names)}
    expected={'ants','bees','beetles','caterpillars','earthworms','earwigs','grasshoppers','moths','slugs','snails','wasps','weevils'}
    if names!=expected or len(det.names)!=12: raise ValueError(f'Unexpected detector class names: {det.names}')
    if getattr(det,'task',None)!='detect':raise ValueError('Expected an object-detection checkpoint')
    tf=T.Compose([T.Resize(255),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    info={'status':'PASS','classifier_checkpoint_sha256':checkpoint_hash,'detector_checkpoint_sha256':detector_hash,
          'model_source_sha256':MODEL_SOURCE_SHA256,'classifier_epoch':ckpt.get('epoch'),'classifier_strict_load':True,
          'class_to_idx_matches_original_train':True,'detector_names':det.names,'detector_task':det.task,
          'classifier_param_count':sum(p.numel() for p in model.parameters()),'classifier_frozen':True,
          'runtime':runtime}
    save_json('checkpoint_verification.json',info);print(json.dumps(info,indent=2))
    del ckpt
except Exception as e:
    save_json('smoke_summary.json',{'status':'BLOCKED','stage':'checkpoint_loading','error':str(e),'accuracy_reported':False,'train_images_inferred':0,'test_images_inferred':0})
    raise
""")
md("""
## 7. Frozen inference on 32 filtered-validation images

Use the highest confidence detector box at confidence ≥0.25, NMS IoU 0.7 and detector size 640. Pad each side by 10%, clip to the original image boundary and crop. If there is no valid crop, use the original global probabilities. For smoke only, the fusion candidate is the fixed equal probability average (not the proposed learned gain estimator). All 204-dimensional probability arrays must be finite and normalised. The classifier remains frozen.
""")
code("""
# 7a. Inference functions
def best_crop(result,size,pad=.1):
    import math
    if result.boxes is None or len(result.boxes)==0:
        return None,None
    j=int(result.boxes.conf.argmax().item())
    x1,y1,x2,y2=map(float,result.boxes.xyxy[j].cpu().tolist())
    conf=float(result.boxes.conf[j].item())
    if not all(math.isfinite(a) for a in (x1,y1,x2,y2,conf)):raise ValueError('Non-finite detector output')
    if not 0<=conf<=1: raise ValueError('Invalid detector confidence')
    w,h=size;bw=x2-x1;bh=y2-y1
    if bw<=0 or bh<=0:return None,None
    box=(int(max(0,x1-pad*bw)),int(max(0,y1-pad*bh)),
         int(min(w,x2+pad*bw)),int(min(h,y2+pad*bh)))
    if box[2]-box[0]<4 or box[3]-box[1]<4:return None,None
    return box,conf

def classify_batch(images):
    with torch.inference_mode():
        logits=model(torch.stack([tf(im) for im in images]).to(device))
        if logits.shape!=(len(images),204) or not torch.isfinite(logits).all():
            raise ValueError('Invalid classifier logit shape or values')
        p=torch.softmax(logits,dim=1).cpu().numpy()
    check_probability(p)
    return p

def check_probability(p):
    import numpy as np
    if p.ndim!=2 or p.shape[1]!=204 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError('Invalid probability matrix')

def fuse_views(g,l):
    check_probability(g);check_probability(l)
    if g.shape!=l.shape:raise ValueError('Mismatched global/local shape')
    f=.5*g+.5*l
    check_probability(f)
    return f
""")
code("""
# 7b. Run smoke; no training and no test images.
try:
    start=time.monotonic()
    records=[];all_g=[];all_l=[];all_f=[];all_d=[];all_boxes=[];all_conf=[]
    for off in range(0,len(selected),BATCH):
        part=selected[off:off+BATCH];images=[]
        for r in part:
            if sha256(r['filepath'])!=r['sha256']: raise ValueError('Validation image changed since preflight')
            with Image.open(r['filepath']) as im0:
                if im0.size!=(224,224):raise ValueError('Unexpected source dimensions')
                images.append(im0.convert('RGB'))
        g=classify_batch(images); l=g.copy()
        with torch.inference_mode():
            preds=det.predict(images,conf=.25,iou=.7,imgsz=640,device=device,verbose=False)
        if len(preds)!=len(images):raise RuntimeError('Detection/image count mismatch')
        crops=[];indices=[];meta=[]
        for i,(prediction,im0) in enumerate(zip(preds,images)):
            box,conf=best_crop(prediction,im0.size);meta.append((box,conf))
            if box:
                indices.append(i);crops.append(im0.crop(box))
        if crops:l[indices]=classify_batch(crops)
        f=fuse_views(g,l)
        for i,r in enumerate(part):
            box,conf=meta[i]
            valid=box is not None
            if not valid and (not np.array_equal(l[i],g[i]) or not np.allclose(f[i],g[i],atol=1e-7)):
                raise RuntimeError('Global fallback did not preserve global output')
            all_d.append(valid); all_boxes.append(box if valid else [-1]*4);all_conf.append(float(conf) if valid else 0.)
            # Labels and predictions are diagnostic only; do not estimate accuracy from this tiny smoke sample.
            records.append({'validation_line':r['line'],'relative_image':r['relative_image'],'label':r['label'],
                'valid_crop':valid,'global_fallback':not valid,'box':json.dumps(box) if valid else '',
                'detector_confidence':float(conf) if valid else '',
                'global_prediction':PROOF['classes'][int(g[i].argmax())],
                'local_or_fallback_prediction':PROOF['classes'][int(l[i].argmax())],
                'equal_fused_prediction':PROOF['classes'][int(f[i].argmax())],
                'global_top_probability':float(g[i].max()),'local_top_probability':float(l[i].max())})
        all_g.extend(g);all_l.extend(l);all_f.extend(f)
        print(f'Smoke validation only: {off+len(part)}/{len(selected)}; valid crops so far {sum(all_d)}',flush=True)
    G=np.asarray(all_g,dtype=np.float32);L=np.asarray(all_l,dtype=np.float32);F=np.asarray(all_f,dtype=np.float32);D=np.asarray(all_d,dtype=bool)
    for a in [G,L,F]:
        if a.shape!=(32,204):raise ValueError('Expected shape (32,204)')
        check_probability(a)
    if np.allclose(G,G[0],atol=1e-8,rtol=0): raise ValueError('Identical global probability outputs for all 32 distinct images; investigate data or model')
    # Explicit regression check of mathematical fallback, even if all actual images have detections.
    assert np.array_equal(G[~D],L[~D])
    assert np.allclose(fuse_views(G[:1],G[:1]),G[:1],atol=1e-7)
    if device.startswith('cuda'):torch.cuda.synchronize()
    save_csv('smoke_predictions.csv',records,['validation_line','relative_image','label','valid_crop','global_fallback','box','detector_confidence','global_prediction','local_or_fallback_prediction','equal_fused_prediction','global_top_probability','local_top_probability'])
    np.savez_compressed(OUT/'smoke_probabilities.npz',global_prob=G,local_or_fallback_prob=L,equal_fused_prob=F,valid_crop=D,boxes=np.array(all_boxes,dtype=int),detector_confidence=np.array(all_conf,dtype=float),
                        labels=np.array([r['label'] for r in selected],dtype=str),paths=np.array([r['relative_image'] for r in selected],dtype=str),classes=np.array(PROOF['classes'],dtype=str))
    n=int(D.sum())
    report={'status':'PASS' if n>0 else 'INCOMPLETE_NO_VALID_CROPS','smoke_only':True,
            'classifier_strict_load':True,'detector_loaded':True,'classifier_checkpoint_sha256':checkpoint_hash,'detector_checkpoint_sha256':detector_hash,
            'model_source_sha256':MODEL_SOURCE_SHA256,'prior_filtered_validation_manifest_sha256':PROOF['filtered_val_manifest_sha256'],
            'validation_images':len(selected),'distinct_validation_taxa':len({r['label'] for r in selected}),'train_images_inferred':0,'test_images_inferred':0,
            'image_hashes_verified':True,'valid_crops':n,'global_fallbacks':32-n,'actual_fallback_exercised':n<32,'simulated_fallback_check':'PASS',
            'global_prob_shape':list(G.shape),'local_prob_shape':list(L.shape),'equal_fused_prob_shape':list(F.shape),
            'seed':PROOF['seed'],'detector_confidence_threshold':.25,'detector_iou':.7,'detector_size':640,'box_padding':.1,
            'accuracy_reported':False,'training_performed':False,'runtime':runtime,'smoke_wall_seconds':time.monotonic()-start,
            'limitations':['Tiny smoke sample; not accuracy/throughput benchmark','No new independent test data','Near-duplicate risks remain','Only 32 image bytes reverified in this run; use the same previously audited inputs','Checkpoint SHA recorded now; no previous checkpoint file SHA available for comparison']}
    save_json('smoke_summary.json',report);print(json.dumps(report,indent=2))
except Exception as e:
    save_json('smoke_summary.json',{'status':'BLOCKED','stage':'inference_smoke','error':str(e),'type':type(e).__name__,'accuracy_reported':False,'test_images_inferred':0})
    raise
""")
md("""
## 8. Share results

Download the Kaggle output ZIP or provide these files:
- **smoke_summary.json** (main result)
- **preflight.json**
- **runtime.json**
- **checkpoint_verification.json**
- **smoke_predictions.csv**

The probability cache is optional diagnostic data. A PASS confirms only that the tested checkpoint pipeline executed, not improved accuracy. If status is BLOCKED, send the report and notebook error log; if status is INCOMPLETE_NO_VALID_CROPS, the crop classifier path has not been exercised. Next: fit gain estimators on the full filtered **validation** subset, with disjoint fit/tune/internal holdout. Final independent evaluation and robustness experiments remain separate.
""")
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=4)
p=base/'LightPestFormer_Phase3D_GPU_Smoke.ipynb'
for i,c in enumerate(cells):
    if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print(p,p.stat().st_size,len(cells),'cells')
print('Sample:',len(samples),'images,',len({r['label'] for r in samples}),'distinct taxa, seed',seed)
