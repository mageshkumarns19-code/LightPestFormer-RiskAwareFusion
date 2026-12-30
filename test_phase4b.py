from pathlib import Path
import zipfile,json,io,hashlib,csv,tempfile,base64,gzip,struct,collections
import pandas as pd
import numpy as np
from PIL import Image
from group_manifest_helpers import *
from benchmark_inventory import ip102_inventory
root=Path(__file__).parent
nb=json.loads((root/'LightPestFormer_Phase4B_GroupControlled_Readiness.ipynb').read_text());src=lambda i:''.join(nb['cells'][i]['source'])
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(src(i),f'cell{i}','exec')
ns={'json':json,'hashlib':hashlib,'base64':base64,'gzip':gzip,'struct':struct}
exec(src(3),ns);proof=ns['PROOF'];pairs=ns['pairs']
with zipfile.ZipFile(root/'Phase4B_GroupControlled_Reference_Manifests.zip') as zz:
 ref=pd.read_csv(io.BytesIO(zz.read('group_controlled_reference_manifest.csv.gz')),compression='gzip')
 rr=ref.to_dict('records')
 reconstructed,g=make_manifest(rr,[(a,b) for a,b,e in pairs],[(a,b) for a,b,e in pairs if e],proof['seed'])
 assert pd.DataFrame(reconstructed).equals(ref[pd.DataFrame(reconstructed).columns])
 assert validate_manifest(rr,reconstructed,proof['classes'])==proof['allocation_validation']
 assert allocation_digest(reconstructed)==proof['allocation_sha256']
 for role in ACTIVE_ROLES:
  h=hashlib.sha256()
  for r in ref[ref.new_role==role].to_dict('records'):h.update(byte_row(r,r['expected_image_sha256']))
  assert h.hexdigest()==proof['expected_active_role_byte_digests'][role]
print('Actual full reference allocation, group disjointness, class coverage, role byte evidence: PASS',flush=True)
with tempfile.TemporaryDirectory() as td:
 r=Path(td);ns={}
 exec(src(1).replace("Path('/kaggle/working/phase4b')",f'Path({str(r/"out")!r})'),ns)
 ns['CSV_ROOT']=r/'csv';ns['CSV_ROOT'].mkdir();ns['IMAGE_TREE']=r/'imgs';ns['IMAGE_TREE'].mkdir()
 ns['VERIFY_ALL_ACTIVE_IMAGE_BYTES']=True
 rr=[];hashes={};classes=['alpha','beta']
 for split,n in [('train',18),('val',6),('test',4)]:
  f=ns['CSV_ROOT']/f'insect204_{split}.csv'
  with f.open('w',encoding='utf8',newline='') as stream:
   w=csv.DictWriter(stream,['filepath','label']);w.writeheader()
   j=2
   for y in classes:
    for k in range(n):
     i=len(rr);rel=y+'/'+split+str(k)+'.jpg';p=ns['IMAGE_TREE']/rel;p.parent.mkdir(exist_ok=True);p.write_bytes(f'fixture image bytes {i}'.encode())
     w.writerow({'filepath':'E:\\source\\'+y+'\\'+p.name,'label':y})
     rr.append({'index':i,'split':split,'line':j,'label':y,'relative_image':rel,'phase3c_retained':True,'sha256':sha256_file(p)})
     j+=1
  hashes[split]=sha256_file(f)
 # Exact group in development; development linked to historical test;
 # multi-label conflict in train; all classes sufficiently supported.
 ntr=36;test_start=48
 pairs=[(0,1,1),(2,test_start,0),(3,18,0),(4,5,0)]
 pairs=sorted(pairs);edges=[(a,b) for a,b,e in pairs];exact=[(a,b) for a,b,e in pairs if e]
 # Make the exact fixture's byte equality true too.
 p=ns['IMAGE_TREE']/rr[1]['relative_image'];p.write_bytes((ns['IMAGE_TREE']/rr[0]['relative_image']).read_bytes());rr[1]['sha256']=sha256_file(p)
 a,g=make_manifest(rr,edges,exact)
 assert a[1]['assignment_reason']=='REDUNDANT_EXACT_PIXEL_DEVELOPMENT'
 assert a[2]['assignment_reason']=='DEVELOPMENT_LINKED_TO_ORIGINAL_TEST'
 assert a[3]['assignment_reason']==a[18]['assignment_reason']=='CANDIDATE_COMPONENT_DIFFERING_LABELS'
 assert a[test_start]['new_role']=='quarantined'
 val=validate_manifest(rr,a,classes)
 samples={};dig={}
 for role in ACTIVE_ROLES:
  sub=[x for x in a if x['new_role']==role];h=hashlib.sha256()
  for x in sub:h.update(byte_row(x,rr[x['index']]['sha256']))
  dig[role]=h.hexdigest();samples[role]=[{'index':x['index'],'relative_image':x['relative_image'],'sha256':rr[x['index']]['sha256']} for x in sub[:2]]
 ns['pairs']=pairs;ns['PROOF']={'phase3c_exclusions':[],'source_csv_hashes':hashes,'original_counts':{'train':36,'val':12,'test':8},
   'classes':classes,'expected_exact_pairs':1,'expected_linked_groups':4,'seed':42,'allocation_validation':val,'allocation_sha256':allocation_digest(a),
   'sample_image_hashes':samples,'expected_active_role_byte_digests':dig,'phase4a2_summary_sha256':'fixture','phase4a2_group_manifest_gz_sha256':'fixture',
   'phase4a2_scores_gz_sha256':'fixture','phase4a_fingerprints_gz_sha256':'fixture'}
 # Synthetic optional IP102 structure (tiny, therefore known mismatch with published counts).
 ip=r/'ip102';ip.mkdir();imdir=ip/'images';imdir.mkdir();rng=np.random.default_rng(42)
 for split in ('train','val','test'):
  with (ip/f'{split}.txt').open('w') as f:
   for k in (0,1):
    name=f'{split}{k}.jpg';Image.fromarray(rng.integers(0,256,(32,48,3),dtype=np.uint8)).save(imdir/name);f.write(f'{name} {k}\n')
 (ip/'classes.txt').write_text('0 alpha\n1 beta\n')
 result=ip102_inventory([ip])
 assert result['status']=='STRUCTURE_MISMATCH_OR_VERSION_UNVERIFIED' and result['missing_files']==0 and result['independent_test_approved'] is False
 assert ip102_inventory([])['status']=='NOT_ATTACHED_OR_NOT_DISCOVERED'
 ns['IP102_ROOT']=str(ip)
 for i in range(4,len(nb['cells'])):
  if nb['cells'][i]['cell_type']=='code':exec(src(i),ns)
 result=json.loads((ns['OUT']/'phase4b_summary.json').read_text())
 assert result['status']=='GROUP_CONTROLLED_MANIFEST_READY_REVIEW_REQUIRED' and result['image_integrity_status']=='PASS_FULL_ACTIVE_BYTES' and result['approved_for_training'] is False
 assert json.loads((ns['OUT']/'image_integrity.json').read_text())['actual_full_role_byte_digests']==dig
 assert result['ip102_inventory_status']=='STRUCTURE_MISMATCH_OR_VERSION_UNVERIFIED'
 assert json.loads((ns['OUT']/'independent_benchmark_readiness.json').read_text())['ip102']['missing_files']==0
 print('Synthetic full notebook, group quarantine allocation, full byte verification and optional IP102 readiness inventory: PASS',flush=True)
 # Tamper source manifest and verify source hash failure (without rerunning notebook).
 p=ns['CSV_ROOT']/'train.csv' if (ns['CSV_ROOT']/'train.csv').exists() else ns['CSV_ROOT']/'insect204_train.csv';p.write_bytes(p.read_bytes()+b'\n')
 try:ns['load_rows']()
 except ValueError as e:assert 'CSV differs' in str(e)
 else:raise AssertionError('Tampered source CSV was accepted')
 print('Tampering blocked: PASS',flush=True)
print('ALL LOCAL TESTS PASSED. Actual Kaggle mount verification and IP102 availability remain unverified.',flush=True)
