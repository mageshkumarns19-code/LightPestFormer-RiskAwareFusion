from pathlib import Path
import json,csv,io,zipfile,hashlib,sys,tempfile,types,contextlib
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent))
from pilot_functions import partition_validation, run_pilot, feature_matrix
p=Path(__file__).parent
nb=json.loads((p/'LightPestFormer_Phase3E_Recognition_Gain_Pilot_V2.ipynb').read_text())
src=lambda i:''.join(nb['cells'][i]['source'])
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(src(i),f'cell{i}','exec')
print('Notebook code compiled; cell count',len(nb['cells']),flush=True)
with tempfile.TemporaryDirectory() as d:
 root=Path(d)
 ns={}
 exec(src(1).replace("Path('/kaggle/working/phase3e')",f"Path({str(root/'out')!r})"),ns)
 exec(src(3),ns)
 proof=ns['PROOF']
 pre=next(src(i) for i,c in enumerate(nb['cells']) if c['cell_type']=='code' and 'def validate_inputs()' in src(i))
 exec(pre.split('try:\n    selected,forced_fit=validate_inputs()')[0],ns)
 with zipfile.ZipFile(p.parent/'upload'/'LightPestFormer — Phase 3C Exact-duplicate-Results.zip') as z:
  manifest=z.read('phase3c/insect204_val_exact_filtered.csv')
  real_rows=list(csv.DictReader(io.StringIO(manifest.decode())))
  hist={int(r['line']):{'label':r['label'],'filepath':r['csv_path']} for r in real_rows}
  assert ns['reconstruct_manifest'](hist)==manifest
 rows=list(csv.DictReader(io.StringIO(manifest.decode())))
 y=np.array([proof['classes'].index(r['label']) for r in rows])
 forced_lines={str(r['line']) for r in proof['smoke_rows']}
 forced=[i for i,r in enumerate(rows) if r['line'] in forced_lines]
 parts=partition_validation(y,forced)
 print('Exact original manifest bytes, all classes; actual locked split counts',list(map(len,parts)),flush=True)
 assert len(forced)==32 and set(forced).issubset(parts[0])
 assert all(len(np.unique(y[i]))==204 for i in parts)
 # Exercise validation logic with synthetic 204-class fixture.
 classes=proof['classes']
 ns['CSV_ROOT']=root/'csv';ns['CSV_ROOT'].mkdir()
 ns['IMAGE_TREE']=root/'images';ns['IMAGE_TREE'].mkdir()
 ns['CLASSIFIER']=root/'classifier.pth';ns['CLASSIFIER'].write_bytes(b'fixture checkpoint')
 ns['DETECTOR']=root/'detector.pt';ns['DETECTOR'].write_bytes(b'fixture detector')
 fixture=[]
 for i,c in enumerate(classes):
  rel=c+'/example.png';path=ns['IMAGE_TREE']/rel;path.parent.mkdir(exist_ok=True)
  im=np.zeros((224,224,3),dtype=np.uint8);im[0,0,0]=i
  Image.fromarray(im).save(path)
  fixture.append({'line':str(i+2),'label':c,'split':'val','relative_image':rel,'sha256':ns['sha256'](path),'filepath':str(path),'csv_path':'E:\\data\\'+c+'\\example.png'})
 for s in ('train','val','test'):
  with (ns['CSV_ROOT']/f'insect204_{s}.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,['filepath','label']);w.writeheader();w.writerows({'filepath':r['csv_path'],'label':r['label']} for r in fixture)
 buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=['filepath','label','split','line','relative_image','sha256','csv_path']);w.writeheader();w.writerows(fixture)
 import struct
 ns['PACKED_ROWS']=b''.join(struct.pack('<H32s',int(r['line']),bytes.fromhex(r['sha256'])) for r in fixture)
 ns['PROOF']={**proof,'validation_count':204,'classes':classes,'historical_manifest_root':str(ns['IMAGE_TREE']),'filtered_val_manifest_sha256':hashlib.sha256(buf.getvalue().encode()).hexdigest(),'original_manifest_sha256':{s:ns['sha256'](ns['CSV_ROOT']/f'insect204_{s}.csv') for s in ('train','val','test')},
              'smoke_rows':[{k:r[k] for k in ('line','relative_image','sha256')} for r in fixture[:32]],
              'classifier_checkpoint_sha256':ns['sha256'](ns['CLASSIFIER']),'detector_checkpoint_sha256':ns['sha256'](ns['DETECTOR'])}
 # read function definitions only
 pre=next(src(i) for i,c in enumerate(nb['cells']) if c['cell_type']=='code' and 'def validate_inputs()' in src(i))
 exec(pre.split('try:\n    selected,forced_fit=validate_inputs()')[0],ns)
 rr,ff=ns['validate_inputs']();assert len(rr)==204 and ff==list(range(32))
 cp=ns['DETECTOR'];old=cp.read_bytes();cp.write_bytes(b'tampered')
 try:ns['validate_inputs']()
 except ValueError as e: assert 'checkpoint' in str(e).lower()
 else:raise AssertionError('Tampered checkpoint not rejected')
 cp.write_bytes(old)
 print('Positive preflight and checkpoint mismatch blocking: PASS',flush=True)
 # Infer validation fixture with mocks; exercise all three crop cases.
 infer=next(src(i) for i,c in enumerate(nb['cells']) if c['cell_type']=='code' and 'def infer_validation(' in src(i))
 exec(infer.split('try:\n    G,L,boxes,conf,valid,eligible=infer_validation(selected)')[0],ns)
 class FakeTorch:
  def inference_mode(self):return contextlib.nullcontext()
 class FakeDet:
  def predict(self,imgs,**kw):
   return [i%3 for i in range(len(imgs))]
 rng=np.random.default_rng(1)
 def mock_classify(imgs):
  a=rng.random((len(imgs),204),dtype=np.float32);return a/a.sum(1,keepdims=True)
 def mock_box(p,sz):
  return [(None,None),((0,0,224,224),.8),((10,20,180,200),.8)][p]
 def check_prob(a):assert a.shape[1]==204 and np.allclose(a.sum(1),1)
 rr=rr[:32];ns.update(np=np,Image=Image,torch=FakeTorch(),det=FakeDet(),classify_batch=mock_classify,best_crop=mock_box,
       check_probability=check_prob,device='cpu',partition_hash='fixture',Y=np.arange(len(rr)),membership=np.array(['fit']*len(rr)))
 G,L,boxes,co,valid,eligible=ns['infer_validation'](rr)
 assert valid.sum()>eligible.sum()>0 and (~valid).sum()>0 and np.array_equal(G[~eligible],L[~eligible])
 img=Path(rr[0]['filepath']);old=img.read_bytes();img.write_bytes(b'tampered')
 try:ns['infer_validation'](rr)
 except ValueError as e:assert 'image bytes differ' in str(e)
 else:raise AssertionError('Tampered image not blocked')
 img.write_bytes(old)
 print('Mock full frozen inference: PASS; full-frame and no detection fallback exact, byte tampering blocked',flush=True)

# Synthetic realistic outcomes: class-conditional score/confidence variation, all gain states present.
rng=np.random.default_rng(42)
k=204;n=204*30
Y=np.repeat(np.arange(k),30)
G=rng.uniform(.001,.01,(n,k)).astype(np.float32)
L=rng.uniform(.001,.01,(n,k)).astype(np.float32)
wrong=(Y+rng.integers(1,k,n))%k
gok=rng.random(n)<.73
lok=rng.random(n)<.73
gidx=np.where(gok,Y,wrong);lidx=np.where(lok,Y,wrong)
G[np.arange(n),gidx]=rng.uniform(.35,1.4,n);L[np.arange(n),lidx]=rng.uniform(.35,1.4,n)
G/=G.sum(1,keepdims=True);L/=L.sum(1,keepdims=True)
valid=rng.random(n)<.9;elig=valid&(rng.random(n)<.7)
boxes=np.tile([20,30,190,200],(n,1));boxes[valid&~elig]=[0,0,224,224];boxes[~valid]=-1
co=np.where(valid,rng.uniform(.25,.95,n),0)
L[~elig]=G[~elig]
parts=partition_validation(Y,list(range(0,32*30,30)))
# fit and evaluate fully
result=run_pilot(G,L,boxes,co,valid,elig,Y,parts,nboot=100)
met,subsets,info,pred,q,choices,models,direct=result
assert info['status']=='PASS',info['model_issues']
assert len(met)==8 and len(info['gain_fit_event_counts'])==2
assert all(np.all(p[~elig]==G.argmax(1)[~elig]) for p in pred.values())
assert all(np.allclose(a.sum(1),1) for a in q.values())
assert np.allclose(met.gain_vs_global_pp,(met.corrected_vs_global-met.corrupted_vs_global)*100/met.n)
# Check estimator fits and selected hyperparameters are unaffected by changing ONLY held-out labels.
changed=Y.copy();changed[parts[2]]=(changed[parts[2]]+1)%k
result2=run_pilot(G,L,boxes,co,valid,elig,changed,parts,nboot=40)
assert info['selected_parameters']==result2[2]['selected_parameters']
assert info['reference_selected_on_tune']==result2[2]['reference_selected_on_tune']
assert info['tune_method_top1_pct']==result2[2]['tune_method_top1_pct']
assert models==result2[6]
assert all(np.array_equal(pred[a],result2[3][a]) for a in pred)
# Inconclusive cases must not fabricate gain model outputs.
sparse=run_pilot(G,G.copy(),boxes,co,valid,elig,Y,parts,nboot=20)
assert sparse[2]['status']=='INCONCLUSIVE' and 'recognition_gain' not in sparse[3]
print('Synthetic eight-method gain pilot, fit-only preprocessing, tune-only selection, no holdout leakage regression: PASS',flush=True)
print('Insufficient gain events handled as INCONCLUSIVE: PASS',flush=True)
print(met[['method','top1_pct','gain_vs_global_pp']].round(3).to_string(index=False),flush=True)
print('ALL LOCAL CHECKS PASSED. No real Kaggle model inference tested.',flush=True)
