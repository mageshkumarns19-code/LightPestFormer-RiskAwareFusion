from pathlib import Path
import tempfile,json,zipfile,csv,io,hashlib,contextlib,types
import numpy as np
from PIL import Image
p=Path(__file__).parent
nb=json.loads((p/'LightPestFormer_Phase3D_GPU_Smoke.ipynb').read_text())
src=lambda i:''.join(nb['cells'][i]['source'])
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(src(i),str(i),'exec')
with tempfile.TemporaryDirectory() as d:
 root=Path(d)
 ns={};exec(src(1).replace("Path('/kaggle/working/phase3d')",f"Path({str(root/'out')!r})"),ns);exec(src(3),ns)
 proof=ns['PROOF']
 z=zipfile.ZipFile(next((p.parent/'upload').glob('*Exact-duplicate-Results.zip')))
 content=z.read('phase3c/insect204_val_exact_filtered.csv')
 assert hashlib.sha256(content).hexdigest()==proof['filtered_val_manifest_sha256']
 vals=list(csv.DictReader(io.StringIO(content.decode())))
 lookup={r['relative_image']:r for r in vals}
 assert len(proof['sample'])==32 and len({r['label'] for r in proof['sample']})==32
 for s in proof['sample']:
  r=lookup[s['relative_image']]
  assert all(r[k]==s[k] for k in ('line','label','relative_image','split','sha256'))
 print('Actual filtered manifest membership, hashes, unique taxa, validation only: PASS')
 # Synthetic full 204-class train roster and 32 distinct sample images.
 classes=[f'taxon_{i:03}' for i in range(204)];ns['CSV_ROOT']=root/'csvs';ns['CSV_ROOT'].mkdir()
 ns['IMAGE_TREE']=root/'images';ns['IMAGE_TREE'].mkdir()
 ns['CLASSIFIER']=root/'classifier.pth';ns['CLASSIFIER'].write_bytes(b'fixture checkpoint')
 ns['DETECTOR']=root/'detector.pt';ns['DETECTOR'].write_bytes(b'fixture detector')
 fixture=[]
 rng=np.random.default_rng(42)
 for i,c in enumerate(classes[:32],2):
  rel=c+'/sample.png';target=ns['IMAGE_TREE']/rel;target.parent.mkdir()
  Image.fromarray(rng.integers(0,256,(224,224,3),dtype=np.uint8)).save(target)
  fixture.append({'relative_image':rel,'line':str(i),'label':c,'sha256':ns['sha256'](target),'split':'val'})
 for s,rr in [('train',classes),('val',classes[:32]),('test',classes)]:
  with (ns['CSV_ROOT']/f'insect204_{s}.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,['filepath','label']);w.writeheader()
   for c in rr:w.writerow({'filepath':'E:\\source\\'+c+'\\sample.png','label':c})
 ns['PROOF']={**proof,'classes':classes,'sample':fixture,'original_manifest_sha256':{s:ns['sha256'](ns['CSV_ROOT']/f'insect204_{s}.csv') for s in ('train','val','test')}}
 # Execute definitions, invoke both positive and tampered image checks.
 exec(src(4).split('try:\n    selected=validate_inputs()')[0],ns)
 selected=ns['validate_inputs']();assert len(selected)==32
 target=Path(selected[0]['filepath']);original=target.read_bytes();target.write_bytes(b'changed')
 try:ns['validate_inputs']()
 except ValueError: print('Selected image digest mismatch correctly blocked: PASS')
 else:raise AssertionError('Tampering not detected')
 target.write_bytes(original)
 exec(src(11),ns)
 # Validate best-crop behavior with a test object mimicking detection result structure.
 class Arr:
  def __init__(self,a):self.a=np.asarray(a)
  def __getitem__(self,j):return Arr(self.a[j])
  def argmax(self):return self.a.argmax()
  def item(self):return self.a.item()
  def cpu(self):return self
  def tolist(self):return self.a.tolist()
 class Boxes:
  def __init__(self,xy,co):self.xyxy=Arr(xy);self.conf=Arr(co)
  def __len__(self):return len(self.conf.a)
 boxes=Boxes([[2,2,20,20],[10,20,80,100]],[.2,.9])
 got,conf=ns['best_crop'](types.SimpleNamespace(boxes=boxes),(224,224))
 assert got==(3,12,87,108) and abs(conf-.9)<1e-8,(got,conf)
 assert ns['best_crop'](types.SimpleNamespace(boxes=None),(224,224))==(None,None)
 print('Highest-confidence box, padding and fallback functions: PASS')
 # Exercise smoke orchestration with fake, distinguishable normalised predictions and fake detector only.
 class FakeDet:
  def predict(self,imgs,**kw):return [types.SimpleNamespace(boxes=boxes if i%2==0 else None) for i,_ in enumerate(imgs)]
 class FakeTorch:
  def inference_mode(self):return contextlib.nullcontext()
 ns.update({'selected':selected,'device':'cpu','runtime':{'device':'synthetic fixture'},'np':np,'Image':Image,'torch':FakeTorch(),'det':FakeDet(),
            'checkpoint_hash':'synthetic','detector_hash':'synthetic'})
 def synthetic_classify(imgs):
  a=rng.random((len(imgs),204),dtype=np.float32)
  return a/a.sum(1,keepdims=True)
 ns['classify_batch']=synthetic_classify
 exec(src(12),ns)
 out=json.loads((ns['OUT']/'smoke_summary.json').read_text())
 assert out['status']=='PASS' and out['valid_crops']==16 and out['global_fallbacks']==16 and out['global_prob_shape']==[32,204]
 assert out['test_images_inferred']==0 and out['accuracy_reported'] is False
 a=np.load(ns['OUT']/'smoke_probabilities.npz',allow_pickle=False)
 assert np.array_equal(a['global_prob'][~a['valid_crop']],a['local_or_fallback_prob'][~a['valid_crop']])
 print('Synthetic full smoke orchestration with mock model/detector: PASS. Real model inference not tested.')
