from pathlib import Path
from textwrap import dedent
import zipfile, csv, json, io, gzip, base64, hashlib, ast
base=Path(__file__).parent
root=base.parent
h=lambda b:hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(root/'upload'/'LightPestFormer — Phase 3C Exact-duplicate-Results.zip') as z:
    assert z.testzip() is None
    raw=z.read('phase3c/insect204_val_exact_filtered.csv')
    corr=json.loads(z.read('phase3c/correction_summary.json'))
    classes=json.loads(z.read('phase3c/classes_sorted.json'))
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert corr['status']=='PASS' and corr['exact_filter_verified'] and len(rows)==15577
    assert h(raw)==corr['output_sha256']['insect204_val_exact_filtered.csv']
    assert len(classes)==204 and sorted(set(r['label'] for r in rows))==classes
    assert all(r['split']=='val' for r in rows)
    assert len(set(r['relative_image'] for r in rows))==len(set(r['sha256'] for r in rows))==len(rows)
    corr_sha=h(z.read('phase3c/correction_summary.json'))
with zipfile.ZipFile(root/'upload'/'LightPestFormer_Phase3D_GPU_Smoke-Results.zip') as z:
    assert z.testzip() is None
    smoke=json.loads(z.read('phase3d/smoke_summary.json'))
    preflight=json.loads(z.read('phase3d/preflight.json'))
    ck=json.loads(z.read('phase3d/checkpoint_verification.json'))
    samples=list(csv.DictReader(io.StringIO(z.read('phase3d/verified_smoke_sample.csv').decode())))
    assert smoke['status']==preflight['status']==ck['status']=='PASS'
    assert smoke['prior_filtered_validation_manifest_sha256']==h(raw)
    assert preflight['source_correction_summary_sha256']==corr_sha
    assert preflight['source_csv_hashes']==corr['verified_original_manifest_sha256']
    assert smoke['validation_images']==len(samples)==32 and smoke['test_images_inferred']==0
    lookup={r['line']:r for r in rows}
    for s in samples: assert all(lookup[s['line']][k]==s[k] for k in ('line','label','relative_image','sha256','split'))
    assert all(smoke[k]==ck[k] for k in ('classifier_checkpoint_sha256','detector_checkpoint_sha256','model_source_sha256'))
    smoke_sha=h(z.read('phase3d/smoke_summary.json'))
with zipfile.ZipFile(next((root/'project_sources').glob('*.zip'))) as z:
    model_source=z.read('LightPestFormer_github/src/models_baseline.py').decode()
assert h(model_source.encode())==smoke['model_source_sha256']
proof={'validation_count':15577,'classes':classes,'seed':42,'filtered_val_manifest_sha256':h(raw),
       'source_correction_summary_sha256':corr_sha,'source_smoke_summary_sha256':smoke_sha,
       'original_manifest_sha256':corr['verified_original_manifest_sha256'],
       'smoke_rows':[{'line':int(s['line']),'sha256':s['sha256'],'relative_image':s['relative_image']} for s in samples],
       'classifier_checkpoint_sha256':smoke['classifier_checkpoint_sha256'],
       'detector_checkpoint_sha256':smoke['detector_checkpoint_sha256'],
       'model_source_sha256':smoke['model_source_sha256'],'previous_runtime':smoke['runtime']}
# Embed raw manifest losslessly; avoids extra Kaggle dataset attachment.
packed=base64.b64encode(gzip.compress(raw,mtime=0)).decode()
nb3d=json.loads((root/'phase3d'/'LightPestFormer_Phase3D_GPU_Smoke.ipynb').read_text())
old=lambda i:''.join(nb3d['cells'][i]['source'])
cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':dedent(s).strip().splitlines(True)})
def code(s): cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':dedent(s).strip().splitlines(True)})
md("""
# LightPestFormer — Phase 3E: Recognition-gain pilot

**Exploratory research only.** Use the frozen original EfficientNet-B2 classifier and YOLO11n detector to determine when a detected crop or equal-view probability fusion corrects or corrupts global image classification. No backbone/detector training, and **no test-set inference**. The original validation set was used for selecting the original classifier checkpoint, so the internal holdout is not independent final test evidence. Previously identified exact duplicates were removed; near-duplicates and detector/classifier dataset overlap are not ruled out. No methodological novelty or superiority is established by this notebook.

### Kaggle instructions
1. Import into a new private Kaggle notebook named **LightPestFormer_Phase3E_Recognition_Gain_Pilot**.
2. Attach the **same versions** of `insect204-preprocessed`, `lpf-ablation-ckpts`, and `lpf-e2e-files`. No separate Phase 3C or 3D upload needed. The exact verified 15,577-row validation CSV is embedded. AgroPest-12 is optional and unused.
3. Select a GPU (Tesla T4 or equivalent). If Ultralytics is absent, enable Internet; the notebook will install the same version recorded in Phase 3D. Keep the original checkpoints unchanged.
4. Set `TRUST_OWN_WEIGHTS = True` only if these are your own trusted files. Run using Save & Run All (Commit). This is a full validation inference run, not a 32-image smoke test. Do not interrupt simply because it is slower. Progress is printed every 256 images.
5. Download and send the output ZIP (or, if large, just the JSON reports, metrics, partitions, and holdout predictions listed at the end).

### Predeclared protocol
- Exact same source CSVs, classifier/detector checkpoint hashes and model implementation as Phase 3D.
- Per-taxon deterministic fit (~60%), tune (~20%), internal holdout (~20%) split; the **32 smoke images are forced into fit**. Every validation image belongs to exactly one partition. Holdout labels cannot select models or margins.
- Original 224×224 prepared images only; original classifier transform; highest-confidence detector box, confidence 0.25, NMS IoU 0.7, size 640, 10% padding. Missing/invalid box: global fallback. Full-frame padded box: explicitly reuse global probabilities rather than repeat an identical input. Only spatially reduced crops are eligible for learned routing.
- Two unweighted multinomial logistic regressions estimate crop/fusion correction (+1), neutral (0), and corruption (-1) relative to global top-1 correctness, using label-free output/geometry descriptors. Choose an alternative only if expected signed gain exceeds a margin selected on tune. Include a same-feature direct correctness logistic router as a stronger conventional comparator.
- Fit regression parameters only on fit; choose thresholds and fixed fusion weights only on tune. Select the competing reference method by tune accuracy, not holdout accuracy. Evaluate the fixed choices once on the internal holdout. Report accuracy, macro-F1, balanced accuracy, correction/corruption counts, paired image-level bootstrap intervals, and diagnostics. These intervals do not measure model-seed variability.
""")
config=old(1)
config=config.replace('/kaggle/working/phase3d','/kaggle/working/phase3e').replace('ALLOW_CPU_SMOKE = False     # Default expects a GPU; CPU fallback only by explicit choice.','ALLOW_CPU_SMOKE = False     # Do not change for the full pilot.')
config=config[:config.index('# Start a fresh run status')] + """
# Separate output directory; avoid mixing results from distinct runs.
if any(OUT.iterdir()):
    raise RuntimeError('Phase 3E output directory is not empty. Use a fresh Kaggle commit/session or archive old outputs before rerunning.')
save_json('pilot_summary.json',{'status':'STARTED','exploratory_only':True,'test_images_inferred':0})
def blocked(stage,e):
    save_json('pilot_summary.json',{'status':'BLOCKED','stage':stage,'error_type':type(e).__name__,'error':str(e),
              'exploratory_only':True,'test_images_inferred':0})
    raise e
"""
code(config)
md("""
## 2. Embedded verified evidence

This cell contains the exact original Phase 3C filtered validation manifest (compressed, not modified) and the passing Phase 3D checkpoint fingerprints. It is large; do not edit or expand it unnecessarily. No test manifest rows or test images are embedded.
""")
code('import base64, gzip, io, ntpath\nPROOF=json.loads('+repr(json.dumps(proof,ensure_ascii=False,separators=(',',':')))+')\nMODEL_SOURCE_SHA256=PROOF["model_source_sha256"]\n# Lossless gzip/base64 representation of the original Phase 3C CSV.\nMANIFEST_B64 = (\n'+'\n'.join('    '+repr(packed[i:i+1024]) for i in range(0,len(packed),1024))+'\n)\nMANIFEST_BYTES=gzip.decompress(base64.b64decode(MANIFEST_B64,validate=True))\ndel MANIFEST_B64\nassert hashlib.sha256(MANIFEST_BYTES).hexdigest()==PROOF["filtered_val_manifest_sha256"]\nprint("Embedded verified validation rows:",PROOF["validation_count"])')
md("## 3. Verify original manifests, image paths, and checkpoint hashes")
code("""
def validate_inputs():
    original={}
    for s in ('train','val','test'):
        p=CSV_ROOT/f'insect204_{s}.csv'
        original[s]=sha256(p)
        if original[s]!=PROOF['original_manifest_sha256'][s]:
            raise ValueError(f'{s} CSV fingerprint mismatch; attach the audited dataset version')
    classes=PROOF['classes']
    if len(classes)!=204 or classes!=sorted(set(classes)): raise ValueError('Wrong training class order')
    with (CSV_ROOT/'insect204_train.csv').open(encoding='utf-8-sig',newline='') as f:
        train_labels={r['label'].strip() for r in csv.DictReader(f)}
    if train_labels!=set(classes):raise ValueError('Original train labels changed')
    with (CSV_ROOT/'insect204_val.csv').open(encoding='utf-8-sig',newline='') as f:
        val_original={i:r for i,r in enumerate(csv.DictReader(f),2)}
    filtered=list(csv.DictReader(io.StringIO(MANIFEST_BYTES.decode('utf-8-sig'))))
    if len(filtered)!=PROOF['validation_count'] or set(r['label'] for r in filtered)!=set(classes):
        raise ValueError('Filtered validation row count or class coverage mismatch')
    if (len({r['relative_image'] for r in filtered})!=len(filtered) or
        len({r['sha256'] for r in filtered})!=len(filtered) or len({r['line'] for r in filtered})!=len(filtered)):
        raise ValueError('Repeated path, original row or image hash in filtered manifest')
    verified=[]
    tree=IMAGE_TREE.resolve()
    for r in filtered:
        if r['split']!='val':raise ValueError('Unexpected split in embedded manifest')
        cv=val_original.get(int(r['line']))
        if cv is None:raise ValueError('Missing original validation row')
        label=cv['label'].strip(); rawpath=cv['filepath'].strip()
        relative=label+'/'+ntpath.basename(rawpath)
        if label!=r['label'] or relative!=r['relative_image'] or ntpath.basename(ntpath.dirname(rawpath))!=label:
            raise ValueError(f'Original validation row mismatch: {r["line"]}')
        path=(IMAGE_TREE/relative).resolve()
        if not path.is_relative_to(tree) or not path.is_file():raise ValueError(f'Invalid or missing image: {relative}')
        verified.append({**r,'filepath':str(path)})
    smoke_lines={int(r['line']):r for r in PROOF['smoke_rows']}
    forced=[]
    for i,r in enumerate(verified):
        s=smoke_lines.get(int(r['line']))
        if s:
            if s['sha256']!=r['sha256'] or s['relative_image']!=r['relative_image']:
                raise ValueError('Prior smoke sample changed')
            forced.append(i)
    if len(forced)!=32:raise ValueError('Missing prior smoke images')
    for path,key in [(CLASSIFIER,'classifier_checkpoint_sha256'),(DETECTOR,'detector_checkpoint_sha256')]:
        if sha256(path)!=PROOF[key]:raise ValueError(f'Checkpoint file differs from passing Phase 3D: {path.name}')
    report={'status':'PASS','originating_phase3c_summary_sha256':PROOF['source_correction_summary_sha256'],
            'originating_phase3d_summary_sha256':PROOF['source_smoke_summary_sha256'],
            'filtered_validation_sha256':PROOF['filtered_val_manifest_sha256'],'source_csv_hashes':original,
            'validation_images':len(verified),'taxa':len(classes),'forced_smoke_fit_images':len(forced),
            'classifier_checkpoint_sha256':PROOF['classifier_checkpoint_sha256'],
            'detector_checkpoint_sha256':PROOF['detector_checkpoint_sha256'],
            'byte_verification':'Every selected validation image checked during inference; no train/test images read'}
    save_json('preflight.json',report);print(json.dumps(report,indent=2))
    return verified,forced
try:
    selected,forced_fit=validate_inputs()
    if not TRUST_OWN_WEIGHTS:raise RuntimeError('Confirm both checkpoint files are yours and set TRUST_OWN_WEIGHTS=True in configuration cell.')
except Exception as e:blocked('preflight_or_trust',e)
""")
md("## 4. GPU environment and model loading")
runtime=old(6).replace("core=('torch','torchvision','timm','numpy','PIL')","core=('torch','torchvision','timm','numpy','PIL','sklearn','pandas')").replace("'ultralytics>=8.3,<9'","'ultralytics=='+PROOF['previous_runtime']['packages']['ultralytics']").replace("'numpy','Pillow')","'numpy','Pillow','scikit-learn','pandas')").replace("save_json('runtime.json',runtime);", "runtime['differences_from_phase3d']={k:{'phase3d':v,'phase3e':versions.get(k)} for k,v in PROOF['previous_runtime']['packages'].items() if versions.get(k)!=v}\n    save_json('runtime.json',runtime);").replace("save_json('smoke_summary.json',{'status':'BLOCKED','stage':'runtime_setup','error':str(e),'accuracy_reported':False,'train_images_inferred':0,'test_images_inferred':0})\n    raise","blocked('runtime_setup',e)")
code(runtime)
code(model_source)
loading=old(9).replace("detector_hash=sha256(DETECTOR)","detector_hash=sha256(DETECTOR)\n    if checkpoint_hash!=PROOF['classifier_checkpoint_sha256'] or detector_hash!=PROOF['detector_checkpoint_sha256']:\n        raise ValueError('Checkpoint changed since preflight')").replace("del ckpt","del ckpt\n    torch.backends.cudnn.benchmark=False").replace("save_json('smoke_summary.json',{'status':'BLOCKED','stage':'checkpoint_loading','error':str(e),'accuracy_reported':False,'train_images_inferred':0,'test_images_inferred':0})\n    raise","blocked('checkpoint_loading',e)")
code(loading)
md("""
## 5. Freeze the analysis protocol and partitions

Only the fitting/tuning subsets affect routing decisions. The 32 smoke samples are assigned to fit. Partitions are generated before running the models. The learned correctness comparator and gain estimator use identical fit indices, label-free features, fixed regularization and candidate actions. No hyperparameter optimization on holdout.
""")
code((base/'pilot_functions.py').read_text())
code("""
try:
    c2i={c:i for i,c in enumerate(PROOF['classes'])}
    Y=np.array([c2i[r['label']] for r in selected],dtype=int)
    parts=partition_validation(Y,forced_fit,PROOF['seed'])
    fit,tune,hold=parts
    membership=np.empty(len(Y),dtype='<U16')
    for idx,part in zip(parts,['fit','tune','internal_holdout']):membership[idx]=part
    if np.any(membership[forced_fit]!='fit'):raise ValueError('Smoke leakage into tuning/holdout')
    partition_rows=[{'index':i,'line':r['line'],'relative_image':r['relative_image'],'label':r['label'],'sha256':r['sha256'],
                     'partition':membership[i],'prior_smoke':i in set(forced_fit)} for i,r in enumerate(selected)]
    save_csv('pilot_partitions.csv',partition_rows,['index','line','relative_image','label','sha256','partition','prior_smoke'])
    partition_hash=sha256(OUT/'pilot_partitions.csv')
    save_json('protocol.json',{'partition_sha256':partition_hash,'partition_counts':dict(zip(['fit','tune','internal_holdout'],map(len,parts))),
          'partition_class_counts':dict(zip(['fit','tune','internal_holdout'],[len(np.unique(Y[i])) for i in parts])),
          'seed':42,'forced_smoke_rows':32,'detector_confidence':.25,'nms_iou':.7,'detector_size':640,
          'padding_fraction_each_side':.1,'minimum_crop_side':4,'full_frame_policy':'reuse global probabilities',
          'min_events_per_outcome':10,'regression_C':1.0,'bootstrap_replicates':2000,
          'holdout_used_for_selection':False,'test_images_inferred':0})
    print('Locked partition sizes:',len(fit),len(tune),len(hold))
except Exception as e:blocked('partitioning',e)
""")
md("""
## 6. Full validation-only frozen inference

This cell verifies the SHA-256 of all 15,577 selected validation image files immediately before decoding their exact bytes. It does not repeat the full 104,632-image audit, or read train/test images. Every image is inferred once globally; only spatially reduced crops are inferred again. The full-frame policy avoids tiny numeric changes from classifying an identical image in a different batch. A successful result saves a compressed probability cache for reproducibility. If there is an error, download the blocked summary; do not silently skip any image.
""")
code(old(11))
code("""
def infer_validation(rows):
    start=time.monotonic()
    n=len(rows); K=len(PROOF['classes'])
    G=np.empty((n,K),dtype=np.float32);L=np.empty_like(G)
    valid=np.zeros(n,dtype=bool);eligible=np.zeros(n,dtype=bool)
    boxes=np.full((n,4),-1,dtype=int);confidence=np.zeros(n,dtype=float)
    for off in range(0,n,BATCH):
        part=rows[off:off+BATCH];images=[]
        for r in part:
            b=Path(r['filepath']).read_bytes()
            if hashlib.sha256(b).hexdigest()!=r['sha256']:raise ValueError(f'Validation image bytes differ from Phase 3C: {r["relative_image"]}')
            with Image.open(io.BytesIO(b)) as im:
                if im.size!=(224,224):raise ValueError(f'Wrong prepared image dimensions: {r["relative_image"]}')
                images.append(im.convert('RGB'))
        gp=classify_batch(images);lp=gp.copy()
        with torch.inference_mode():
            dp=det.predict(images,conf=.25,iou=.7,imgsz=640,device=device,verbose=False)
        if len(dp)!=len(images):raise RuntimeError('Detection/image count mismatch')
        crops=[];ids=[]
        for j,(p,im) in enumerate(zip(dp,images)):
            box,co=best_crop(p,im.size)
            if box is not None:
                k=off+j
                if co < .25-1e-6:raise ValueError('Detector returned a confidence below configured threshold')
                valid[k]=True;boxes[k]=box;confidence[k]=co
                if tuple(box)!=(0,0,224,224):
                    eligible[k]=True;ids.append(j);crops.append(im.crop(box))
        if crops:lp[ids]=classify_batch(crops)
        G[off:off+len(part)]=gp;L[off:off+len(part)]=lp
        done=off+len(part)
        if done%256==0 or done==n:
            print(f'Validation {done}/{n}, valid detections {valid[:done].sum()}, spatially reduced crops {eligible[:done].sum()}, elapsed {(time.monotonic()-start)/60:.1f} min',flush=True)
    if device.startswith('cuda'):torch.cuda.synchronize()
    check_probability(G);check_probability(L)
    if G.shape!=(n,204) or L.shape!=G.shape:raise ValueError('Wrong full prediction shapes')
    if not np.array_equal(G[~eligible],L[~eligible]):raise ValueError('Fallback/full-frame global probability mismatch')
    if np.allclose(G,G[0],atol=1e-8,rtol=0):raise ValueError('All global distributions are identical')
    if np.any(eligible&~valid):raise ValueError('Invalid reduced crop mask')
    report={'status':'PASS','num_validation_inferred':n,'verified_validation_image_bytes':n,
            'valid_detections':int(valid.sum()),'reduced_crops':int(eligible.sum()),'full_frame_detections':int((valid&~eligible).sum()),
            'no_valid_crop':int((~valid).sum()),'global_prob_shape':list(G.shape),'crop_prob_shape':list(L.shape),
            'backbone_training_performed':False,'detector_training_performed':False,'train_images_inferred':0,'test_images_inferred':0,
            'elapsed_seconds':time.monotonic()-start,'partition_sha256':partition_hash}
    save_json('inference_summary.json',report)
    np.savez_compressed(OUT/'frozen_validation_probabilities.npz',global_prob=G,local_or_fallback_prob=L,
          valid_crop=valid,reduced_crop=eligible,boxes=boxes,detector_confidence=confidence,y=Y,
          paths=np.array([r['relative_image'] for r in rows],dtype=str),classes=np.array(PROOF['classes'],dtype=str),
          partition=membership)
    print(json.dumps(report,indent=2))
    return G,L,boxes,confidence,valid,eligible
try:
    G,L,boxes,conf,valid,eligible=infer_validation(selected)
except Exception as e:blocked('frozen_inference',e)
""")
md("""
## 7. Fit routing estimators, select on tune, and evaluate the internal holdout

The primary comparison is recognition-gain routing versus the tune-selected conventional reference and the global-only baseline. Candidate actions are global, crop, and equal probability fusion. The gain estimator predicts three outcomes with target `correct(candidate) - correct(global)`. A conservative margin is selected by tune accuracy (larger threshold wins ties). The oracle diagnostic is an upper bound using ground truth, never a deployable method. If either learned model lacks sufficient fitting events or fails convergence, the report is INCONCLUSIVE rather than a claimed positive result.

The holdout is evaluated once for all fixed methods. Intervals are paired, unadjusted exploratory image-level bootstrap intervals, not inferential evidence of independent generalization or training seed robustness.
""")
code("""
try:
    if sha256(OUT/'pilot_partitions.csv')!=partition_hash:raise ValueError('Locked partition file changed')
    metrics,subsets,info,pred,q,choices,models,direct=run_pilot(G,L,boxes,conf,valid,eligible,Y,parts,seed=42,nboot=2000,min_events=10)
    metrics.to_csv(OUT/'internal_holdout_metrics.csv',index=False)
    subsets.to_csv(OUT/'internal_holdout_crop_strata.csv',index=False)
    save_json('routing_selection.json',info)
    save_json('routing_models.json',{'feature_names':FEATURE_NAMES,'models':models})
    hp=[]
    for i in hold:
        r=selected[i]
        record={'index':int(i),'line':r['line'],'relative_image':r['relative_image'],'label':r['label'],
              'valid_crop':bool(valid[i]),'reduced_crop':bool(eligible[i]),'box':json.dumps(boxes[i].tolist()),'detector_confidence':float(conf[i])}
        for k,p in pred.items():record[k]=PROOF['classes'][int(p[i])]
        for k,v in choices.items():record[k+'_action']=str(v[i])
        for k,v in q.items():
            for j,name in enumerate(('corruption','neutral','correction')):record[k+'_q_'+name]=float(v[i,j]) if eligible[i] else ''
        hp.append(record)
    save_csv('internal_holdout_predictions.csv',hp,list(hp[0]))
    # Per-class counts and accuracy, for transparent macro-level analysis without additional selection.
    pc=[]
    for c,label in enumerate(PROOF['classes']):
        idx=hold[Y[hold]==c]
        for k,p in pred.items():
            pc.append({'label':label,'method':k,'support':len(idx),'correct':int((p[idx]==Y[idx]).sum()),'top1_pct':100*float((p[idx]==Y[idx]).mean())})
    pd.DataFrame(pc).to_csv(OUT/'internal_holdout_per_class.csv',index=False)
    save_json('pilot_summary.json',{'status':info['status'],'exploratory_only':True,'n_validation_images':len(Y),
          'n_internal_holdout':len(hold),'partition_sha256':partition_hash,'sample_reverification':'all selected image bytes matched',
          'reference_selected_on_tune':info['reference_selected_on_tune'],'selected_parameters':info['selected_parameters'],
          'model_issues':info['model_issues'],'heldout_results':metrics.to_dict('records'),
          'classifier_checkpoint_sha256':PROOF['classifier_checkpoint_sha256'],'detector_checkpoint_sha256':PROOF['detector_checkpoint_sha256'],
          'classifier_training_performed':False,'detector_training_performed':False,'routing_estimators_fitted':list(models),
          'train_images_inferred':0,'test_images_inferred':0,'holdout_used_for_selection':False,
          'limitations':['Original validation selected classifier checkpoint; internal holdout is not independent test',
                         'Near-duplicates and cross-dataset overlap unresolved','Prepared 224x224 source only',
                         'Single frozen classifier and detector training instance; no multi-backbone or multi-seed evidence',
                         'Nominal crop only; no perturbation robustness evidence',
                         'A PASS confirms execution, not a statistically significant gain or methodological novelty']})
    print(metrics.round(4).to_string(index=False))
    print('Pilot status:',info['status'],'; reference chosen on tune:',info['reference_selected_on_tune'])
    print('No test-set inference. Treat all results as exploratory.')
except Exception as e:blocked('routing_fit_or_holdout_evaluation',e)
""")
md("""
## 8. Send results for review

Send the Kaggle output ZIP, or at minimum these files:
- `pilot_summary.json`, `preflight.json`, `runtime.json`, `checkpoint_verification.json`, `inference_summary.json`, `protocol.json`
- `pilot_partitions.csv`, `routing_selection.json`, `routing_models.json`
- `internal_holdout_metrics.csv`, `internal_holdout_predictions.csv`, `internal_holdout_crop_strata.csv`, `internal_holdout_per_class.csv`
- `frozen_validation_probabilities.npz` (larger, useful for independent verification; may be uploaded separately if needed).

If blocked, send `pilot_summary.json` and the error log. Do not change data, checkpoint files, method grids or partition based on the holdout. A positive pilot is a reason to design a genuinely independent, near-duplicate-controlled, multi-backbone and multi-seed study. A neutral or negative pilot is evidence to redesign or reject the method before costly experiments.
""")
for i,c in enumerate(cells):
    if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    c['id']=f'phase3e-{i:02d}'
notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
path=base/'LightPestFormer_Phase3E_Recognition_Gain_Pilot.ipynb'
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf8')
print(path, path.stat().st_size, 'bytes,',len(cells),'cells')
