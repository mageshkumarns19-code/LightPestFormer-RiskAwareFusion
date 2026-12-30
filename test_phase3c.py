import json, csv, io, zipfile, collections, tempfile, hashlib, pathlib, copy
from pathlib import Path
parent=Path(__file__).parent
nb=json.loads((parent/'LightPestFormer_Phase3C_Clean_Manifest_Smoke.ipynb').read_text())
def src(i):return ''.join(nb['cells'][i]['source'])
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(src(i),str(i),'exec')
with tempfile.TemporaryDirectory() as tmp:
 tmp=Path(tmp)
 ns={}
 exec(src(1).replace("Path('/kaggle/working/phase3c')",repr(str(tmp/'outputs')).join(['Path(',')'])),ns)
 exec(src(3),ns)
 # Compile helpers from correction cell without its top-level execution.
 exec(src(4).split('CORRECTION_OK=False')[0],ns)
 with zipfile.ZipFile(next((parent.parent/'upload').glob('*Phase3c*Results.zip'))) as z:
  rr=list(csv.DictReader(io.TextIOWrapper(z.open('phase3/resolved_manifest.csv'),encoding='utf-8-sig')))
 data={}
 for s in ['train','val','test']:
  subset=[]
  for r in rr:
   if r['split']!=s:continue
   subset.append({**r,'line':int(r['line']),'relative_image':'/'.join(Path(r['resolved_path']).parts[-2:]),'filepath':r['resolved_path']})
  data[s]=subset
  dig=hashlib.sha256()
  for r in subset:dig.update(ns['digest_row'](r['line'],r['label'],r['relative_image'],r['sha256']))
  assert dig.hexdigest()==ns['AUDIT']['ordered_image_byte_digest'][s]
 filt,removed=ns['filter_evaluation'](data,ns['AUDIT']['exclusions'],ns['AUDIT']['filtered_counts'])
 assert len(filt['val'])==15577 and len(filt['test'])==15847 and len(removed)==62
 for s in filt:
  keep=filt[s]
  assert len({r['pixel_sha256'] for r in keep})==len(keep)
  assert len({r['label'] for r in keep})==204
  assert not ({r['pixel_sha256'] for r in keep}&{r['pixel_sha256'] for t in data if t!=s for r in data[t]})
 print('Actual full audit records: matched embedded digests, filtered counts, class coverage, no retained exact-pixel cross-split leakage: PASS')
 # Verify actual file-hash code and blocking behavior on miniature fixture.
 tiny=tmp/'fixture.bin';tiny.write_bytes(b'audited bytes');sha=ns['file_sha'](tiny)
 row={'line':2,'label':'A','relative_image':'A/fixture.bin','filepath':str(tiny)}
 ns['AUDIT']['ordered_image_byte_digest']['val']=hashlib.sha256(ns['digest_row'](2,'A','A/fixture.bin',sha)).hexdigest()
 ns['verify_split']([row],'val')
 tiny.write_bytes(b'changed bytes')
 try:ns['verify_split']([row],'val')
 except ValueError: print('Modified image byte detection: PASS')
 else: raise AssertionError('mismatch not detected')
 # Test full top-level CPU flow using synthetic file fixtures and 204 class names.
 # Includes one cross-split val/test duplicate and one within-val redundancy. All original files preserved.
 ns['CSV_ROOT']=tmp/'csvs';ns['CSV_ROOT'].mkdir()
 ns['IMAGE_TREE']=tmp/'images';ns['IMAGE_TREE'].mkdir()
 labs=[f'class_{i:03d}' for i in range(204)]
 fix={};digests={};csvhash={};drop=[]
 for s in ['train','val','test']:
  ss=[]
  for label in labs:
   for k in range(2):
    rel=label+'/'+s+str(k)+'.bin';ip=ns['IMAGE_TREE']/rel;ip.parent.mkdir(exist_ok=True)
    # Distinct bytes, except within-val pair (class_000) and train/val cross (class_001 first).
    payload=rel.encode()
    if s=='val' and label=='class_000' and k==1:payload=(label+'/val0.bin').encode()
    if s=='val' and label=='class_001' and k==0:payload=(label+'/train0.bin').encode()
    if s=='test' and label=='class_002' and k==0:payload=(label+'/train0.bin').encode()
    ip.write_bytes(payload)
    ss.append({'filepath':'E:\\dataset\\'+label+'\\'+ip.name,'label':label,'relative_image':rel,'sha256':ns['file_sha'](ip),'line':len(ss)+2,'split':s})
  path=ns['CSV_ROOT']/f'insect204_{s}.csv'
  with path.open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,['filepath','label'],extrasaction='ignore');w.writeheader();w.writerows(ss)
  csvhash[s]=ns['file_sha'](path)
  h=hashlib.sha256()
  for r in ss:h.update(ns['digest_row'](r['line'],r['label'],r['relative_image'],r['sha256']))
  digests[s]=h.hexdigest();fix[s]=ss
 for s,rel,reason,splits in [('val','class_000/val1.bin','within_split_redundant_exact_pixel',['val']),('val','class_001/val0.bin','cross_split_exact_pixel',['train','val']),('test','class_002/test0.bin','cross_split_exact_pixel',['train','test'])]:
  r=next(r for r in fix[s] if r['relative_image']==rel)
  drop.append({**r,'pixel_sha256':'fixture','reasons':[reason],'group_splits':splits,'group_labels':[r['label']],'group_size':2,'retained_representative':None})
 ns['AUDIT']={'original_manifest_sha256':csvhash,'original_split_counts':{s:408 for s in fix},'ordered_image_byte_digest':digests,'filtered_counts':{'val':406,'test':407},'exclusions':drop,'audit_manifest_sha256':'fixture'}
 exec(src(4),ns)
 assert ns['CORRECTION_OK']
 for i in (6,8,9):exec(src(i),ns)
 assert json.loads((ns['OUT']/'smoke_summary.json').read_text())['status']=='NOT_REQUESTED'
 assert json.loads((ns['OUT']/'correction_summary.json').read_text())['status']=='PASS'
 assert all(ns['file_sha'](ns['CSV_ROOT']/f'insect204_{s}.csv')==csvhash[s] for s in fix)
 print('End-to-end correction-only synthetic fixture: PASS; original CSVs unmodified, CPU smoke disabled.')
