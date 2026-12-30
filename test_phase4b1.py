from pathlib import Path
import sys,tempfile,hashlib,csv,json,io,collections,zipfile
import numpy as np
from PIL import Image
import audit_helpers as h
p=Path(__file__).resolve().parent
nb=json.loads((p/'LightPestFormer_Phase4B1_IP102_Overlap_Audit.ipynb').read_text())
meta=json.loads((p/'cache_proof.json').read_text())
cache,ref=h.resolve_cache([],str(p/'Phase4B1_INSECT204_Overlap_Reference.zip'),meta['cache_csv_sha256'])
assert len(ref)==104632 and dict(collections.Counter(x['new_role'] for x in ref))==meta['role_counts']
print('Actual reference archive and pinned roles: PASS',flush=True)
del ref
rng=np.random.default_rng(333)
# Exhaustive radius-4 comparison for synthetic hash pairs including deliberately perturbed bits.
vals=[int(x) for x in rng.integers(0,2**64-1,size=150,dtype=np.uint64)]
for i in range(20):vals[80+i]=vals[i]^(1<<i)^(1<<(i+20))
edges=set();stats={'max_bucket':0,'matrix_checks':0,'completed_bands':[]}
ok,_=h.radius4(vals,80,edges,stats,'fixture',10**8,100000)
assert ok and edges=={(a,b) for a in range(len(vals)) for b in range(a+1,len(vals)) if b>=80 and (vals[a]^vals[b]).bit_count()<=4}
assert not h.radius4(vals,80,set(),{'max_bucket':0,'matrix_checks':0,'completed_bands':[]},'low-budget',0,10000)[0]
print('Radius-4 exhaustive comparison and budget guard: PASS',flush=True)
with tempfile.TemporaryDirectory() as td:
 root=Path(td);inputdir=root/'input';inputdir.mkdir();ip=inputdir/'ip02-dataset';ip.mkdir();nested=ip/'nested'/'photos';nested.mkdir(parents=True)
 rows=[]
 data=rng.integers(0,256,(224,224,3),dtype=np.uint8)
 pp=nested/'000.jpg';Image.fromarray(data).save(pp)
 info=h.fingerprint({'_path':str(pp)})
 sys.path.insert(0,str(p.parent/'phase4a'))
 from near_duplicate_helpers import image_fingerprints
 old=image_fingerprints(pp.read_bytes())
 assert old[:2]==(info['sha256'],info['pixel_sha256']) and old[2:]==(int(info['dhash'],16),int(info['phash'],16))
 print('Exact historical fingerprint compatibility: PASS',flush=True)
 probe,problems,rep=h.scan_paths(ip,[{'listed_image':'000.jpg'}])
 assert not problems and probe[0]['relative_image']=='nested/photos/000.jpg'
 (ip/'duplicate').mkdir();(ip/'duplicate'/'000.jpg').write_bytes(pp.read_bytes())
 assert h.scan_paths(ip,[{'listed_image':'000.jpg'}])[1][0]['problem']=='AMBIGUOUS'
 (ip/'duplicate'/'000.jpg').unlink()
 assert h.scan_paths(ip,[{'listed_image':'nonexistent.jpg'}])[1][0]['problem']=='MISSING'
 print('Nested-path, ambiguity and missing-file checks: PASS',flush=True)
 # Generate IP102 miniature fixture with all 102 IDs and three splits. Force one exact duplicate across train/test.
 hashes={};counts={}
 for s in ['train','val','test']:
  f=ip/(s+'.txt');ls=[]
  for i in range(102):
   name=f'{s}_{i}.jpg';q=nested/name
   if i==0 and s in ('train','test'):q.write_bytes(pp.read_bytes())
   else:Image.fromarray(rng.integers(0,256,(18,26,3),dtype=np.uint8)).save(q)
   ls.append(f'{name} {i}\n')
  f.write_text(''.join(ls));hashes[s]=h.sha(f.read_bytes());counts[s]=len(ls)
 (ip/'classes.txt').write_text(''.join(f'{i} class{i}\n' for i in range(102)))
 agro=inputdir/'agropest12'/'AgroPest-12'
 for s in ['train','valid','test']:
  (agro/s/'images').mkdir(parents=True);(agro/s/'labels').mkdir()
  (agro/s/'images'/'1.jpg').write_bytes(pp.read_bytes());(agro/s/'labels'/'1.txt').write_text('0 0.5 0.5 0.3 0.3\n')
 # Build small cache with the duplicated native pixels and one indirectly linked reference row.
 rf=[{k:v for k,v in info.items() if k in ['sha256','pixel_sha256','dhash','phash']}|{'index':str(i),'split':'train','label':'fixture','relative_image':f'fixture/{i}.jpg','candidate_group_id':'0','new_role':'backbone_train'} for i in range(2)]
 c=inputdir/'lpf-phase4b1-cache';c.mkdir();f=c/'insect204_overlap_reference.csv'
 with f.open('w',newline='') as w:
  dw=csv.DictWriter(w,fieldnames=rf[0].keys());dw.writeheader();dw.writerows(rf)
 config=''.join(nb['cells'][1]['source']).replace("Path('/kaggle/input')",f'Path({str(inputdir)!r})').replace("Path('/kaggle/working/phase4b1')",f'Path({str(root/"out")!r})').replace("Path('/kaggle/input/datasets/rtlmhjbn/ip02-dataset')",f'Path({str(ip)!r})')
 ns={};exec(config,ns);exec(''.join(nb['cells'][2]['source']),ns);exec(''.join(nb['cells'][3]['source']),ns)
 ns['REFERENCE_PROOF']={'cache_csv_sha256':h.sha(f.read_bytes()),'rows':2,'role_counts':{'backbone_train':2},'allocation_sha256':'fixture'}
 ns['IP102_LIST_HASHES']=hashes;ns['IP102_COUNTS']=counts
 exec(''.join(nb['cells'][5]['source']),ns)
 report=ns['report']
 assert report['status']=='SCREEN_COMPLETE_REVIEW_REQUIRED',report
 assert report['ip102_resolved_rows']==306
 assert report['screen']['agropest_screened']
 assert report['screen']['ip102_component_flags_by_split']['test']['linked_insect204_development']>=1
 assert report['screen']['ip102_component_flags_by_split']['test']['linked_agropest_train']>=1
 assert report['screen']['ip102_component_flags_by_split']['test']['linked_ip102_train_or_val']>=1
 assert report['approved_for_training'] is False and report['independent_benchmark_approved'] is False
 assert report['input_files_modified'] is False
 print('Synthetic whole-notebook test (306 IP102, 3 AgroPest, linked duplicates): PASS',flush=True)
 print('ALL LOCAL TESTS PASSED. Actual Kaggle layout, data provenance and overlap results remain pending.',flush=True)
