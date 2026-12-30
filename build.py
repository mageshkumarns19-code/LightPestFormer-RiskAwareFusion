import json, zipfile
from pathlib import Path
from textwrap import dedent
base=Path(__file__).parent
z=zipfile.ZipFile(next((base.parent/'project_sources').glob('*.zip')))
source=z.read('LightPestFormer_github/src/models_baseline.py').decode()
cells=[]
def md(s): cells.append(dict(cell_type='markdown',metadata={},source=dedent(s).strip().splitlines(True)))
def code(s): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=dedent(s).strip().splitlines(True)))
md("""
# LightPestFormer — Phase 3: Resource recovery, data integrity and recognition-gain pilot

**Run from top to bottom.** This notebook is standalone; it includes the original Model A definition from the supplied repository. It never writes to input data and never downloads data, creates substitute splits, or trains a new backbone automatically.

### Start here (no GPU or datasets required)
1. In Kaggle, create a notebook and import this .ipynb. Attach existing private datasets and your own trusted checkpoints using the Input panel. Keep the notebook private unless you intend to share it.
2. Run the first two code cells. Read the printed inventory and download `phase3_inventory.json` from the output directory.
3. If resources are present, set the paths in the configuration cell (or keep unique auto-discovery), then set `RUN_AUDIT=True`. Re-run from the start.
4. Only after an audit passes, attach the original weights, set `TRUST_OWN_WEIGHTS=True` and `PILOT_MODE="smoke"`. Select a GPU in Kaggle notebook settings if available. Smoke inference checks 32 validation images and does NOT estimate performance.
5. For the actual exploratory pilot, set `PILOT_MODE="full"` and re-run. This freezes both networks and uses only the original validation images for fitting, tuning and an internal holdout. **Do not present this holdout as independent final test evidence**: the original classifier checkpoint was selected using that validation split.

### Resource recovery
- First look in your own Kaggle datasets, prior notebook output versions and GitHub releases for **insect204_train.csv**, **insect204_val.csv**, **insect204_test.csv**, the matching prepared images, **best_effnetb2_baseline.pth** and **best.pt**. The repository archive contains no image data or checkpoint binaries.
- Original dataset: https://data.mendeley.com/datasets/g7zs2wfmf3/1 (DOI 10.17632/g7zs2wfmf3.1)
- Detector dataset: https://www.kaggle.com/datasets/rupankarmajumdar/crop-pests-dataset
- Independent benchmark with boxes: https://github.com/xpwu95/IP102
- Kaggle notebooks: https://www.kaggle.com/docs/notebooks
- **Provenance discrepancy:** the current INSECT204 landing page describes 108,999 images and a 60/10/30 official split. The supplied manuscript/repository instead reports 108,270 raw images, 104,632 after deduplication, and a custom 73,146 / 15,606 / 15,880 split. Do not assume a fresh download is identical. Recover exact old manifests for reproduction; if unavailable, document a new dataset version and define new splits before retraining. Never reuse an old checkpoint as though it was trained on a newly created split.
- For historical replication, use the exact centre-cropped images and manifests. For new localisation experiments, preserve native-resolution input and create an independently validated, group-deduplicated split. IP102 and AgroPest-12 are not required for this frozen-checkpoint pilot; IP102 box annotations are needed in a later localisation experiment.

**Scope:** nominal highest-confidence detector box plus 10% padding; global/crop/fused probabilities; correction/neutral/corruption estimation. Full perturbation training, IP102 detection annotation parsing, multi-backbone/multi-seed training and final tests are deliberately deferred.
""")
code("""
# 1. CONFIGURATION — edit only when needed, then rerun from the top.
from pathlib import Path
import os, sys, json, csv, hashlib, importlib.util, subprocess, collections, warnings, platform
INPUT = Path('/kaggle/input') if Path('/kaggle/input').is_dir() else Path('input')
OUT = Path('/kaggle/working/phase3') if Path('/kaggle/working').is_dir() else Path('phase3_outputs')
OUT.mkdir(parents=True, exist_ok=True)

# Empty strings = auto-discover only if unambiguous. Use extracted datasets, not ZIPs.
IMAGE_ROOT = ''       # root that contains class folders for ORIGINAL preprocessed INSECT204 images
TRAIN_CSV = ''
VAL_CSV = ''
TEST_CSV = ''
CLASSIFIER = ''
DETECTOR = ''
RAW_IMAGE_ROOT = ''   # optional native-resolution copy, NOT used by historical pilot
IP102_ROOT = ''       # optional, inventory only
AGROPEST_ROOT = ''    # optional, inventory only
RUN_AUDIT = False     # full exact-hash + image decoding audit, all three splits
RUN_NEAR_DUPLICATE_SCREEN = False  # optional sampled cross-split dHash screen; NOT exhaustive
TRUST_OWN_WEIGHTS = False  # set True only for checkpoints you own/verified; YOLO checkpoint loading can execute code
PILOT_MODE = 'off'    # 'off', 'smoke', or 'full'
ALLOW_CPU_FULL = False
SEED = 42
EXPECTED = {'train':73146,'val':15606,'test':15880}
NUM_CLASSES = 204
DETECT_CONF = 0.25
DETECT_IOU = 0.7
BOX_PAD = 0.10
DETECT_SIZE = 640
BATCH = 16
NEAR_SAMPLE_PER_SPLIT = 1500
assert PILOT_MODE in ('off','smoke','full')
def save_json(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')
def sha256(path):
    h=hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
""")
code("""
# 2. INVENTORY — safe to run without anything attached. No model imports or network.
targets = {'train':'insect204_train.csv','val':'insect204_val.csv','test':'insect204_test.csv',
           'classifier':'best_effnetb2_baseline.pth','detector':'best.pt'}
matches = {k:[] for k in targets}
archives = []
for dp, dirs, names in os.walk(INPUT):
    for name in names:
        for k, v in targets.items():
            if name.lower()==v.lower(): matches[k].append(str(Path(dp)/name))
        if name.lower().endswith(('.zip','.tar','.tar.gz','.7z','.rar')) and len(archives)<100:
            archives.append(str(Path(dp)/name))
def select(k, value):
    if value: return str(Path(value)) if Path(value).is_file() else None
    return matches[k][0] if len(matches[k])==1 else None
paths = {k:select(k,v) for k,v in {'train':TRAIN_CSV,'val':VAL_CSV,'test':TEST_CSV,'classifier':CLASSIFIER,'detector':DETECTOR}.items()}
mounts = sorted(str(p) for p in INPUT.iterdir()) if INPUT.is_dir() else []
# Intentionally do not silently guess among several dataset trees.
# When all CSVs are in one folder, its parent is a possible index root; user must confirm.
suggested_root = None
if all(paths[k] for k in ('train','val','test')):
    parents = {Path(paths[k]).parent for k in ('train','val','test')}
    if len(parents)==1: suggested_root = str(next(iter(parents)).parent)
try:
    r = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
    gpu = r.stdout.strip() if r.returncode == 0 else 'not detected'
except (FileNotFoundError, subprocess.TimeoutExpired): gpu = 'not detected'
pkg = {m:bool(importlib.util.find_spec(m)) for m in ['numpy','pandas','PIL','sklearn','torch','torchvision','timm','ultralytics']}
report = {'input_root':str(INPUT),'mounts':mounts,'candidates':matches,'selected':paths,
          'configured_paths':{'train':TRAIN_CSV,'val':VAL_CSV,'test':TEST_CSV,'classifier':CLASSIFIER,'detector':DETECTOR},
          'image_root':IMAGE_ROOT,'image_root_exists':bool(IMAGE_ROOT and Path(IMAGE_ROOT).is_dir()),'suggested_image_root_needs_confirmation':suggested_root,
          'raw_root_present':bool(RAW_IMAGE_ROOT and Path(RAW_IMAGE_ROOT).is_dir()),
          'ip102_root_present':bool(IP102_ROOT and Path(IP102_ROOT).is_dir()),
          'agropest_root_present':bool(AGROPEST_ROOT and Path(AGROPEST_ROOT).is_dir()),
          'archives_not_extracted':archives,'gpu':gpu,'packages':pkg}
save_json('phase3_inventory.json',report)
print(json.dumps(report,indent=2))
missing = [k for k,v in paths.items() if not v]
if not IMAGE_ROOT or not Path(IMAGE_ROOT).is_dir(): missing.append('IMAGE_ROOT (confirm extracted preprocessed image directory)')
print('Missing/ambiguous:', missing or 'none')
print('Inventory saved:', OUT/'phase3_inventory.json')
""")
md("""
## Exact integrity audit
This checks CSV structure, label set and counts, path resolution (including Windows paths), ambiguous image matches, missing/corrupt/constant images, image dimensions, exact byte duplicates and exact decoded RGB pixel duplicates. Cross-split duplicates and conflicting labels are blockers. Within-split duplicates are reported (not automatically removed). Since historical images were centre-cropped in place, the historical pilot requires 224×224 files.

The optional dHash screen is a **sampled diagnostic** only. A flagged pair needs human review; a clean sample cannot prove absence of near-duplicate leakage. For the final revised dataset, use exhaustive near-duplicate grouping before splitting, including between INSECT204, IP102 and detector data. Preserve all native-resolution source files.
""")
code("""
# 3. AUDIT FUNCTIONS (definitions only; no data processing unless RUN_AUDIT).
import ntpath
from concurrent.futures import ThreadPoolExecutor
EXT = {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
def read_rows(path, split):
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or not {'filepath','label'}.issubset(reader.fieldnames):
            raise ValueError(f'{path}: expected filepath,label CSV columns')
        rows=[]
        for line,r in enumerate(reader,2):
            p=(r.get('filepath') or '').strip(); y=(r.get('label') or '').strip()
            if not p or not y: raise ValueError(f'{path}:{line}: empty path or label')
            rows.append({'split':split,'csv_path':p,'label':y,'line':line})
        return rows

def make_index(root):
    index=collections.defaultdict(list)
    for dp,dirs,files in os.walk(root):
        for name in files:
            p=Path(dp)/name
            if p.suffix.lower() in EXT: index[(p.parent.name,name)].append(p)
    return index

def resolve_row(row,root,index):
    root=root.resolve()
    path=row['csv_path']; parent=ntpath.basename(ntpath.dirname(path)); name=ntpath.basename(path)
    if not parent:
        parent=row['label']
    # Exact path and relative path under explicitly chosen root; otherwise parent/filename.
    direct=Path(path) if Path(path).is_absolute() else root/Path(path.replace(chr(92),'/'))
    if direct.is_file() and direct.resolve().is_relative_to(root):
        cand=[direct.resolve()]
    else:
        cand=sorted({p.resolve() for p in index.get((parent,name),[]) if p.resolve().is_relative_to(root)})
    if len(cand)!=1: raise ValueError(f'{"missing" if not cand else "ambiguous"}: {path} -> {[str(p) for p in cand[:5]]}')
    # Historical image directories use class-folder names matching the manifest labels.
    if cand[0].parent.name!=row['label']: raise ValueError(f'label/folder mismatch: {row["label"]!r} != {cand[0].parent.name!r}')
    return str(cand[0])

def inspect_image(path):
    from PIL import Image
    import numpy as np
    try:
        digest=sha256(path)
        with Image.open(path) as img:
            rgb=img.convert('RGB'); rgb.load()
            a=np.asarray(rgb); w,h=rgb.size
            pix=hashlib.sha256(f'{w}x{h}:RGB:'.encode()+a.tobytes()).hexdigest()
            # Constant spatial pixels (including uniform coloured images, not just grey).
            const=bool(np.all(a==a[0,0,:]))
            tiny=rgb.convert('L').resize((9,8))
            t=np.array(tiny); dh=int(''.join('1' if x else '0' for x in (t[:,1:]>t[:,:-1]).ravel()),2)
        return {'sha256':digest,'pixel_sha256':pix,'w':w,'h':h,'constant':const,'dhash64':dh}
    except Exception as e: return {'error':f'{type(e).__name__}: {e}'}

def write_rows(path,rows,fields):
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def exact_audit(root,manifest_paths,expected,num_classes):
    issues=[]; rows=[]
    def issue(kind,detail,severity='BLOCK'):
        issues.append({'severity':severity,'kind':kind,'detail':str(detail)})
    for split in ('train','val','test'):
        try: rr=read_rows(manifest_paths[split],split)
        except Exception as e: issue('bad_manifest',e); continue
        rows.extend(rr)
        if len(rr)!=expected[split]: issue('unexpected_count',f'{split}: {len(rr)} != {expected[split]}')
    train_labels={r['label'] for r in rows if r['split']=='train'}
    if len(train_labels)!=num_classes: issue('class_count',f'{len(train_labels)} != {num_classes}')
    for split in ('val','test'):
        lbl={r['label'] for r in rows if r['split']==split}
        if lbl!=train_labels: issue('label_set',f'{split} missing={sorted(train_labels-lbl)} extra={sorted(lbl-train_labels)}')
    index=make_index(root); print('Indexed images:',sum(map(len,index.values())))
    for r in rows:
        try: r['resolved_path']=resolve_row(r,root,index)
        except Exception as e: issue('path_resolution',f'{r["split"]}: {e}')
    path_groups=collections.defaultdict(list)
    for r in rows:
        if 'resolved_path' in r: path_groups[r['resolved_path']].append(r)
    for p,grp in path_groups.items():
        if len(grp)>1: issue('repeated_path',f'{p}: {[(r["split"],r["line"]) for r in grp]}')
    paths_local=list(path_groups)
    results={}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i,(p,x) in enumerate(zip(paths_local,ex.map(inspect_image,paths_local)),1):
            results[p]=x
            if i%10000==0: print('Audited',i,'/',len(paths_local))
    for r in rows:
        x=results.get(r.get('resolved_path'),{})
        r.update(x)
        if 'error' in x: issue('decode_error',f'{r["resolved_path"]}: {x["error"]}')
        elif x:
            if x['constant']: issue('constant_image',r['resolved_path'])
            if (x['w'],x['h'])!=(224,224): issue('unexpected_dimensions',f'{r["resolved_path"]}: {x["w"]}x{x["h"]}')
    for key in ('sha256','pixel_sha256'):
        groups=collections.defaultdict(list)
        for r in rows:
            if r.get(key): groups[r[key]].append(r)
        for g,rs in groups.items():
            if len(rs)<2: continue
            splits={r['split'] for r in rs}; labels={r['label'] for r in rs}
            severity='BLOCK' if len(splits)>1 or len(labels)>1 else 'WARN'
            issue(key+'_duplicate',f'{g} n={len(rs)} splits={sorted(splits)} labels={sorted(labels)} examples={[r["resolved_path"] for r in rs[:5]]}',severity)
    return rows,issues

def near_screen(rows, per_split, seed, distance=3):
    # All pairs among deterministic bounded sample, excluding exact RGB matches.
    import random
    rng=random.Random(seed); by={}
    for s in ('train','val','test'):
        v=[r for r in rows if r['split']==s and 'dhash64' in r]
        by[s]=rng.sample(v,min(len(v),per_split))
    flags=[]; truncated=False
    for i,s in enumerate(('train','val','test')):
        for t in ('train','val','test')[i+1:]:
            for a in by[s]:
                for b in by[t]:
                    if a['pixel_sha256']==b['pixel_sha256']: continue
                    d=(a['dhash64']^b['dhash64']).bit_count()
                    if d<=distance:
                        flags.append({'split_a':s,'split_b':t,'path_a':a['resolved_path'],'path_b':b['resolved_path'],'label_a':a['label'],'label_b':b['label'],'hamming':d})
                        if len(flags)>=10000: return flags,True
    return flags,truncated
""")
code("""
# 4. RUN THE AUDIT — set RUN_AUDIT=True after confirming paths.
AUDIT_OK = False
audited = []
if RUN_AUDIT:
    if not all(paths[k] for k in ('train','val','test')) or not IMAGE_ROOT or not Path(IMAGE_ROOT).is_dir():
        print('AUDIT BLOCKED: supply the three original CSVs and confirm IMAGE_ROOT.')
    elif not pkg['PIL'] or not pkg['numpy']:
        print('AUDIT BLOCKED: install Pillow and NumPy in your environment.')
    else:
        audited, issues=exact_audit(Path(IMAGE_ROOT),paths,EXPECTED,NUM_CLASSES)
        blocks=sum(x['severity']=='BLOCK' for x in issues)
        AUDIT_OK=blocks==0
        summary={'pass_exact_audit':AUDIT_OK,'blocking_issues':blocks,'warnings':len(issues)-blocks,
                 'split_counts':dict(collections.Counter(r['split'] for r in audited)),
                 'manifest_sha256':{k:sha256(paths[k]) for k in ('train','val','test')},
                 'dimension_counts':{f'{w}x{h}':v for (w,h),v in collections.Counter((r['w'],r['h']) for r in audited if 'w' in r).items()},
                 'near_duplicate_screen':'not run; near-duplicate risk remains'}
        write_rows(OUT/'audit_issues.csv',issues,['severity','kind','detail'])
        write_rows(OUT/'resolved_manifest.csv',audited,['split','csv_path','label','line','resolved_path','sha256','pixel_sha256','w','h','constant','dhash64','error'])
        if RUN_NEAR_DUPLICATE_SCREEN:
            flags,truncated=near_screen(audited,NEAR_SAMPLE_PER_SPLIT,SEED)
            write_rows(OUT/'near_duplicate_candidates.csv',flags,['split_a','split_b','path_a','path_b','label_a','label_b','hamming'])
            summary['near_duplicate_screen']={'sample_limit_per_split':NEAR_SAMPLE_PER_SPLIT,'threshold_hamming':3,'flags':len(flags),'truncated':truncated,'status':'manual review required; not exhaustive'}
        save_json('audit_summary.json',summary)
        print(json.dumps(summary,indent=2)); print('See audit_issues.csv. Do NOT train if there are blockers.')
else:
    print('Audit not requested. Set RUN_AUDIT=True after recovering and confirming the original files.')
""")
md("""
## Frozen-model inference pilot
Installation (only if the inventory says packages are missing): use a separate Kaggle code cell with `%pip install timm ultralytics` and restart if required. Do not replace Kaggle's PyTorch/CUDA stack unnecessarily. Record exact package versions. The original code used timm EfficientNet-B2 and the checkpoint dictionary with `state_dict`, `class_to_idx`, and `args`.

No new backbone training takes place. Use the original 224×224 data and the original preprocessing (resize shorter side to 255; centre crop 224; ImageNet normalisation). New original-resolution experiments must be treated separately. No detection is a strict global fallback, not evidence of a successful localisation. No test image is classified in this pilot.
""")
code("""
# 5. MODEL READINESS / LOADING — copied Model A architecture verbatim from supplied ZIP.
READY = AUDIT_OK and all(paths[k] for k in ('classifier','detector')) and TRUST_OWN_WEIGHTS and all(pkg[m] for m in ('torch','torchvision','timm','ultralytics','numpy','pandas','sklearn','PIL'))
if PILOT_MODE!='off' and not READY:
    print('PILOT BLOCKED: requires passing audit, both checkpoints, installed dependencies and TRUST_OWN_WEIGHTS=True.')
if PILOT_MODE=='off': print('Inference disabled by configuration.')
""")
# verbatim source executed only after readiness gate. Never import timm when off.
code("if PILOT_MODE!='off' and READY:\n"+'\n'.join('    '+l if l else '' for l in source.splitlines())+'''
    import torch
    import torchvision.transforms as T
    from ultralytics import YOLO
    import numpy as np
    from PIL import Image
    import random, time, importlib.metadata as im
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if PILOT_MODE=='full' and DEVICE=='cpu' and not ALLOW_CPU_FULL:
        raise RuntimeError('Full pilot needs GPU or explicit ALLOW_CPU_FULL=True (CPU inference is slow).')
    ckpt = torch.load(paths['classifier'],map_location='cpu',weights_only=True)
    if not isinstance(ckpt,dict) or not {'state_dict','class_to_idx'}.issubset(ckpt): raise ValueError('Unexpected classifier checkpoint layout')
    mapping=ckpt['class_to_idx']
    expected_labels={r['label'] for r in audited if r['split']=='train'}
    if set(mapping)!=expected_labels or sorted(mapping.values())!=list(range(NUM_CLASSES)):
        raise ValueError('Checkpoint class map differs from audited train labels or indices')
    if mapping!={c:i for i,c in enumerate(sorted(expected_labels))}: raise ValueError('Checkpoint class order differs from original sorted mapping')
    args=ckpt.get('args',{})
    if args.get('img_size',224)!=224: raise ValueError('Unexpected checkpoint input size')
    model=EffB2Baseline(NUM_CLASSES,args.get('embed_dim',512),args.get('dropout',.4),False)
    sd={k.removeprefix('module.'):v for k,v in ckpt['state_dict'].items()}
    model.load_state_dict(sd,strict=True)
    model=model.to(DEVICE).eval()
    for p in model.parameters(): p.requires_grad_(False)
    det=YOLO(paths['detector'])
    detector_labels={'ants','bees','beetles','caterpillars','earthworms','earwigs','grasshoppers','moths','slugs','snails','wasps','weevils'}
    det_labels={str(v).strip().lower() for v in (det.names.values() if isinstance(det.names,dict) else det.names)}
    if det_labels!=detector_labels: raise ValueError('Detector labels differ from saved AgroPest-12 results; verify best.pt')
    print('Detector classes:',det.names)
    tf=T.Compose([T.Resize(255),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    print('Checkpoint loaded strictly; device:',DEVICE,'epoch:',ckpt.get('epoch'))
    save_json('run_provenance.json',{'classifier_sha256':sha256(paths['classifier']),'detector_sha256':sha256(paths['detector']),'class_to_idx':mapping,'seed':SEED,'device':DEVICE,'mode':PILOT_MODE,'detector_names':det.names,'det_conf':DETECT_CONF,'iou':DETECT_IOU,'pad':BOX_PAD,'imgsz':DETECT_SIZE,'batch':BATCH,'manifest_sha256':{k:sha256(paths[k]) for k in ('train','val','test')},'versions':{p:im.version(p) for p in ('torch','torchvision','timm','ultralytics','numpy','scikit-learn')},'validation_previously_used_for_checkpoint_selection':True})
''')
code("""
# 6. INFERENCE — validation only, cache probabilities and geometry.
def choose_box(result, size, pad):
    import numpy as np
    if result.boxes is None or len(result.boxes)==0: return None, None
    j=int(result.boxes.conf.argmax().item())
    x1,y1,x2,y2=map(float,result.boxes.xyxy[j].cpu().tolist()); conf=float(result.boxes.conf[j].item())
    w,h=size
    bw=x2-x1; bh=y2-y1
    if bw<=0 or bh<=0: return None,None
    expanded=[x1-pad*bw,y1-pad*bh,x2+pad*bw,y2+pad*bh]
    clipped=[max(0,expanded[0]),max(0,expanded[1]),min(w,expanded[2]),min(h,expanded[3])]
    # truncation to ints matches repository pipeline.
    b=tuple(map(int,clipped))
    if b[2]-b[0]<4 or b[3]-b[1]<4: return None,None
    geom=[conf,(b[2]-b[0])*(b[3]-b[1])/(w*h),np.log((b[2]-b[0])/(b[3]-b[1])),float(any(abs(a-c)>1e-6 for a,c in zip(expanded,clipped)))]
    return b,geom
if PILOT_MODE!='off' and READY:
    import time
    val=[r for r in audited if r['split']=='val']
    if PILOT_MODE=='smoke':
        val=random.Random(SEED).sample(val,min(32,len(val)))
    def predict(images):
        with torch.inference_mode():
            return torch.softmax(model(torch.stack([tf(x) for x in images]).to(DEVICE)),dim=1).cpu().numpy()
    all_g=[]; all_l=[]; all_meta=[]; all_found=[]; all_y=[]; all_paths=[]; all_boxes=[]
    start=time.monotonic()
    for off in range(0,len(val),BATCH):
        part=val[off:off+BATCH]
        ims=[]
        for r in part:
            with Image.open(r['resolved_path']) as f: ims.append(f.convert('RGB'))
        g=predict(ims)
        dets=det.predict(ims,conf=DETECT_CONF,iou=DETECT_IOU,imgsz=DETECT_SIZE,device=DEVICE,verbose=False)
        if len(dets)!=len(ims): raise RuntimeError('Detector returned unexpected number of results')
        l=g.copy(); meta=np.zeros((len(part),4)); found=np.zeros(len(part),dtype=bool); boxes=np.full((len(part),4),-1)
        crops=[]; positions=[]
        for i,(im,d) in enumerate(zip(ims,dets)):
            box,geom=choose_box(d,im.size,BOX_PAD)
            if box is not None:
                found[i]=True; boxes[i]=box; meta[i]=geom; crops.append(im.crop(box)); positions.append(i)
        if crops: l[positions]=predict(crops)
        all_g.extend(g); all_l.extend(l); all_meta.extend(meta); all_found.extend(found); all_boxes.extend(boxes)
        all_y.extend(mapping[r['label']] for r in part); all_paths.extend(r['resolved_path'] for r in part)
        if off % (BATCH*50)==0: print(f'{off+len(part)}/{len(val)} validation images')
    G=np.array(all_g,dtype=np.float32); L=np.array(all_l,dtype=np.float32); M=np.array(all_meta); D=np.array(all_found,dtype=bool); Y=np.array(all_y,dtype=int)
    if not (np.isfinite(G).all() and np.isfinite(L).all() and np.allclose(G.sum(1),1,atol=1e-5) and np.allclose(L.sum(1),1,atol=1e-5)):
        raise RuntimeError('Invalid classifier probabilities')
    assert np.allclose(G[~D],L[~D]), 'No detection must preserve global prediction'
    np.savez_compressed(OUT/f'validation_{PILOT_MODE}_predictions.npz',G=G,L=L,M=M,D=D,Y=Y,boxes=np.array(all_boxes),paths=np.array(all_paths,dtype=str))
    save_json('inference_summary.json',{'mode':PILOT_MODE,'images':len(Y),'detected':int(D.sum()),'elapsed_seconds':time.monotonic()-start,'note':'Wall time for total batched processing; not comparable to original per-image latency.'})
    print('Prediction cache saved. Images:',len(Y),'detections:',int(D.sum()))
    if PILOT_MODE=='smoke': print('Smoke completed. No performance statistics are estimated; set PILOT_MODE=full for exploratory internal validation.')
""")
md("""
## 7. Recognition gain pilot: internal validation only

A deterministic per-class split of validation gives approximately 60% gain-estimator fit, 20% selection/tuning and 20% internal holdout (all disjoint). Use a multinomial logistic regression baseline (standardised descriptors) to predict correction (+1), neutral (0), or corruption (−1) for the crop and equal fusion candidates. Use expected net gain, q(+1)−q(−1), and select a positive-margin alternative; tune margin on tuning partition only. For no detection use the global prediction. Compare against full-image, crop, detector-confidence routing, max-confidence selection, equal fusion, and validation-tuned fixed fusion. Do not rank by or tune on holdout metrics. Use paired bootstrap intervals on the holdout; these quantify image sampling, not training-seed variation.

Only nominal crops are used here; full perturbation stability, risk calibration, learned aggregation competitors, more backbones and an independent untouched benchmark remain later work. No claim of superiority or novelty follows from this pilot alone.
""")
code("""
# 7a. Pilot helper functions. These are also exercised by synthetic offline tests.
def partition_validation(y, seed):
    import numpy as np
    rng=np.random.default_rng(seed); fit=[]; tune=[]; hold=[]
    for c in np.unique(y):
        ids=rng.permutation(np.where(y==c)[0])
        if len(ids)<3: raise ValueError(f'class {c} has fewer than 3 validation samples')
        nfit=max(1,int(.6*len(ids))); ntune=max(1,int(.2*len(ids)))
        if nfit+ntune>=len(ids): nfit=len(ids)-ntune-1
        fit.extend(ids[:nfit]); tune.extend(ids[nfit:nfit+ntune]); hold.extend(ids[nfit+ntune:])
    a,b,c=map(lambda x:np.array(sorted(x),dtype=int),(fit,tune,hold))
    assert len(set(a)&set(b))==len(set(a)&set(c))==len(set(b)&set(c))==0 and len(a)+len(b)+len(c)==len(y)
    return a,b,c

def feature_matrix(G,L,M):
    import numpy as np
    def entropy(p): return -(p*np.log(np.clip(p,1e-12,1))).sum(1)/np.log(p.shape[1])
    def margin(p):
        top=np.sort(p,axis=1)[:,-2:]
        return top[:,1]-top[:,0]
    def kl(a,b): return (a*(np.log(np.clip(a,1e-12,1))-np.log(np.clip(b,1e-12,1)))).sum(1)
    mix=(G+L)/2
    return np.column_stack([M,G.max(1),L.max(1),entropy(G),entropy(L),margin(G),margin(L),(G.argmax(1)==L.argmax(1)).astype(float),(kl(G,mix)+kl(L,mix))/2])

def gain_targets(P,G,Y):
    return (P.argmax(1)==Y).astype(int)-(G.argmax(1)==Y).astype(int)

def metric_row(name,pred,baseline,y,classes,seed):
    import numpy as np
    from sklearn.metrics import f1_score
    a=pred==y; b=baseline==y; delta=a.astype(int)-b.astype(int)
    rng=np.random.default_rng(seed)
    diffs=np.array([delta[rng.integers(0,len(y),len(y))].mean()*100 for _ in range(1000)])
    return {'method':name,'n':len(y),'top1_pct':100*a.mean(),'macro_f1_pct':100*f1_score(y,pred,labels=np.arange(classes),average='macro',zero_division=0),
            'corrected':int((a&~b).sum()),'corrupted':int((~a&b).sum()),'gain_pp':delta.mean()*100,'ci95_low_pp':np.quantile(diffs,.025),'ci95_high_pp':np.quantile(diffs,.975)}

def run_gain_pilot(G,L,M,D,Y,seed):
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    fit,tune,hold=partition_validation(Y,seed)
    X=feature_matrix(G,L,M)
    F=(G+L)/2
    gp=G.argmax(1); lp=L.argmax(1); fp=F.argmax(1)
    assert np.array_equal(gp[~D],lp[~D])
    score=[]; probabilities=[]; states=[]; fit_counts={}
    for name,P in [('crop',L),('fusion',F)]:
        t=gain_targets(P,G,Y); f=fit[D[fit]]
        counts={str(k):int((t[f]==k).sum()) for k in (-1,0,1)}
        fit_counts[name]=counts
        if min(counts.values())<10:
            raise ValueError(f'Not enough gain outcomes for {name} fit: {counts}; collect additional validation data.')
        # No class weighting: estimated probabilities should reflect outcome prevalence.
        est=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed))
        est.fit(X[f],t[f])
        q=est.predict_proba(X); cls=est[-1].classes_
        q=q[:,[list(cls).index(k) for k in (-1,0,1)]]
        score.append(q[:,2]-q[:,0]); probabilities.append(q); states.append(t)
    S=np.stack(score,axis=1); S[~D]=-np.inf
    choices=S.argmax(1); best=S.max(1); alt=np.where(choices==0,lp,fp)
    # Fixed parameter grids. Use only tune labels, choose more conservative threshold on ties.
    detector_thresholds=[.25,.35,.5,.6,.7,.8,.9,1.01]
    route=lambda t:np.where(D&(M[:,0]>=t),lp,gp)
    dt=max(detector_thresholds,key=lambda t:(((route(t)[tune])==Y[tune]).mean(),t))
    weights=[0,.25,.5,.75,1.]
    mix_pred=lambda w:((1-w)*G+w*L).argmax(1)
    weight=max(weights,key=lambda w:((mix_pred(w)[tune]==Y[tune]).mean(),-w))
    thresholds=[0,.01,.025,.05,.1,.2,.5,1.]
    selected=lambda th:np.where(D&(best>th),alt,gp)
    threshold=max(thresholds,key=lambda th:((selected(th)[tune]==Y[tune]).mean(),th))
    preds={'full_image':gp,'detector_crop_fallback':lp,'detector_confidence_tuned':route(dt),
           'max_class_confidence':np.where(D&(L.max(1)>G.max(1)),lp,gp),
           'equal_fusion':fp,'tuned_fixed_fusion':mix_pred(weight),'recognition_gain':selected(threshold)}
    metrics=pd.DataFrame([metric_row(name,p[hold],gp[hold],Y[hold],G.shape[1],seed) for name,p in preds.items()])
    dh=hold[D[hold]]
    calibration={}
    if len(dh):
        for name,q,t in zip(('crop','fusion'),probabilities,states):
            labels=(t[dh]+1).astype(int)
            brier=np.mean(np.sum((q[dh]-np.eye(3)[labels])**2,axis=1))
            calibration[name]={'multiclass_brier':float(brier),'nll':float(log_loss(labels,q[dh],labels=[0,1,2])),'n':len(dh)}
    info={'partition_sizes':{'fit':len(fit),'tune':len(tune),'internal_holdout':len(hold)},'gain_fit_counts':fit_counts,'chosen_detector_threshold':dt,'chosen_fixed_fusion_weight':weight,'chosen_gain_threshold':threshold,'gain_probability_diagnostics_internal_holdout':calibration,'exploratory_only':True}
    return metrics,info,(fit,tune,hold),preds,probabilities
""")
code("""
# 7b. Full pilot only. Save all chosen parameters and held-out predictions for review.
if PILOT_MODE=='full' and READY:
    metrics,info,parts,preds,qs=run_gain_pilot(G,L,M,D,Y,SEED)
    metrics.to_csv(OUT/'pilot_internal_holdout_metrics.csv',index=False)
    save_json('pilot_selection.json',info)
    fit,tune,hold=parts
    np.savez_compressed(OUT/'pilot_partitions.npz',fit=fit,tune=tune,holdout=hold)
    write_rows(OUT/'pilot_holdout_predictions.csv',
               [dict(path=all_paths[i],true_idx=int(Y[i]),detected=int(D[i]),**{name:int(p[i]) for name,p in preds.items()}) for i in hold],
               ['path','true_idx','detected']+list(preds))
    np.savez_compressed(OUT/'gain_probabilities.npz',crop=qs[0],fusion=qs[1])
    print(metrics.round(4).to_string(index=False)); print(json.dumps(info,indent=2))
    print('Exploratory only: this validation split previously selected the classifier checkpoint.')
else:
    print('Gain model not fitted. Requires PILOT_MODE=full and readiness checks.')
""")
md("""
## 8. What to send back

- First: **phase3_inventory.json** (even if every resource is missing).
- If audit runs: **audit_summary.json** and **audit_issues.csv**. Do not repair by silently changing splits or replacing damaged images.
- If smoke runs: **run_provenance.json** and **inference_summary.json**.
- If full pilot runs: **pilot_internal_holdout_metrics.csv**, **pilot_selection.json**, **run_provenance.json**, and optionally **pilot_holdout_predictions.csv**. The compressed caches can remain in private Kaggle outputs.

### If old resources cannot be recovered
Acquire the published dataset versions, preserve their original-resolution images, record hashes and licensing, audit all splits and near-duplicate groups, choose an auditable new train/validation/calibration/independent test protocol, then train Model A and a detector with explicitly documented provenance. Never infer old validation performance from the paper's test CSV or use that CSV to train/tune the gain estimator. The original results remain historical, not new pilot results. Phase 4 will implement perturbation-aware training, explicit IoU-based robustness studies and broader comparisons only after the resource and integrity gates are resolved.
""")
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=4)
p=base/'LightPestFormer_Phase3_Kaggle.ipynb'
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
for i,c in enumerate(cells):
    if c['cell_type']=='code': compile(''.join(c['source']),f'cell{i}','exec')
print(p,len(cells),'cells',p.stat().st_size,'bytes')
