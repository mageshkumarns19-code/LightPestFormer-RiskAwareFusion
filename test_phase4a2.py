from pathlib import Path
import csv,io,json,hashlib,zipfile,tempfile,struct,sys
import numpy as np
import pandas as pd
from PIL import Image
from triage_helpers import *
root=Path(__file__).parent
nb=json.loads((root/'LightPestFormer_Phase4A2_Duplicate_Triage.ipynb').read_text())
src=lambda i:''.join(nb['cells'][i]['source'])
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(src(i),f'cell{i}','exec')
print('Notebook syntax, cell count',len(nb['cells']),flush=True)
# Check real embedded graph and prior candidate byte digest against actual saved evidence.
ns={'json':json,'hashlib':hashlib,'gzip':__import__('gzip'),'base64':__import__('base64'),'struct':struct}
exec(src(3),ns)
p=ns['PROOF'];pairs=ns['pairs']
with zipfile.ZipFile(root.parent/'upload'/'LightPestFormer_Phase4A_NearDuplicate_Audit-Results.zip') as z:
 f=pd.read_csv(io.BytesIO(z.read('phase4a/image_fingerprints.csv.gz')),compression='gzip')
 cp=pd.read_csv(io.BytesIO(z.read('phase4a/candidate_pairs.csv.gz')),compression='gzip')
 assert pairs==list(zip(cp.a_index,cp.b_index,cp.dhash_distance,cp.phash_distance))
 ep=sorted({i for a,b,_,_ in pairs for i in (a,b)})
 h=hashlib.sha256()
 rows=f.to_dict('records')
 for i in ep:h.update(proof_line(rows[i],rows[i]['sha256'],rows[i]['pixel_sha256']))
 assert h.hexdigest()==p['expected_subset_digest']
 table,groups,_=historical_proposal(rows,[(a,b) for a,b,_,_ in pairs],[])
 assert len([g for g in groups.values() if len(g)>1])==9293
 d=pd.DataFrame(table)
 assert d[d.historical_proposal_keep].groupby('split').size().to_dict()==p['expected_historical_draft_counts']
print('Real 20,408 pairs, 23,110 endpoints and historical counts: exact replay PASS',flush=True)
# SSIM sanity checks and threshold distinction.
rng=np.random.default_rng(42)
a=rng.integers(0,256,(224,224,3),dtype=np.uint8);same=a.copy()
assert aligned_luminance_ssim(a,same)>0.9999999
assert similarity_tier(aligned_metrics(a,same,True),True,0,0)=='EXACT_PIXEL_EQUAL'
b=a.copy();b[5,5,0]^=1
assert similarity_tier(aligned_metrics(a,b,False),False,0,0)=='VERY_HIGH_ALIGNED_CANDIDATE'
c=rng.integers(0,256,(224,224,3),dtype=np.uint8)
m=aligned_metrics(a,c,False);assert m['ssim_luma']<.2 and similarity_tier(m,False,0,0)=='OTHER_UNREVIEWED_CANDIDATE'
assert abs(aligned_luminance_ssim(a,c)-aligned_luminance_ssim(c,a))<1e-10
print('Aligned SSIM identity, symmetry, near/random fixtures: PASS',flush=True)
# Execute full notebook with 12 synthetic images, including exact and high near matches.
with tempfile.TemporaryDirectory() as td:
 r=Path(td);ns={}
 exec(src(1).replace("Path('/kaggle/working/phase4a2')",f'Path({str(r/"out")!r})'),ns)
 ns['CSV_ROOT']=r/'csv';ns['CSV_ROOT'].mkdir();ns['IMAGE_TREE']=r/'images';ns['IMAGE_TREE'].mkdir()
 rr=[];hashes={}
 for split in ('train','val','test'):
  f=ns['CSV_ROOT']/f'insect204_{split}.csv'
  with f.open('w',newline='',encoding='utf8') as stream:
   w=csv.DictWriter(stream,['filepath','label']);w.writeheader()
   for j,y in enumerate(['alpha','alpha','beta','beta']):
    i=len(rr);rel=y+'/'+split+str(j)+'.png';target=ns['IMAGE_TREE']/rel;target.parent.mkdir(exist_ok=True)
    pix=a if i in (0,8) else b if i==4 else rng.integers(0,256,(224,224,3),dtype=np.uint8)
    Image.fromarray(pix).save(target)
    w.writerow({'filepath':'E:\\data\\'+y+'\\'+target.name,'label':y})
    rr.append({'index':i,'split':split,'line':j+2,'label':y,'relative_image':rel,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'pixel_sha256':pixel_fingerprint(pix)})
  hashes[split]=hashlib.sha256(f.read_bytes()).hexdigest()
 pairs=[(0,4,0,0),(0,8,0,0),(1,3,0,0),(2,10,1,1)]
 ep=sorted({i for x,y,_,_ in pairs for i in (x,y)})
 h=hashlib.sha256()
 for i in ep:h.update(proof_line(rr[i],rr[i]['sha256'],rr[i]['pixel_sha256']))
 ns['pairs']=pairs
 ns['PROOF']={'source_phase4a_summary_sha256':'fixture','source_phase4a_candidate_pairs_gz_sha256':'fixture','source_phase4a_image_fingerprints_gz_sha256':'fixture',
              'original_csv_sha256':hashes,'original_counts':{s:4 for s in hashes},'classes':['alpha','beta'],
              'phase3c_exclusions':[rr[8]],'expected_subset_count':len(ep),'expected_subset_digest':h.hexdigest(),'expected_pair_count':len(pairs),
              'expected_exact_pair_count':1,'expected_nonexact_cross_retained':2,'expected_nonexact_different_label':1,
              'expected_all_candidate_components':3,'expected_largest_component':3,'expected_historical_draft_counts':{'train':4,'val':3,'test':2}}
 for i in range(4,len(nb['cells'])):
  if nb['cells'][i]['cell_type']=='code':exec(src(i),ns)
 result=json.loads((ns['OUT']/'triage_summary.json').read_text())
 assert result['status']=='TRIAGE_COMPLETE_REVIEW_REQUIRED' and result['candidate_pairs_scored']==4
 assert result['draft_approved'] is False and not result['training_performed'] and not result['test_classification_performed']
 assert result['contact_sample_pairs']==3
 assert sum(x['pairs'] for x in result['tier_counts'])==4
 target=ns['IMAGE_TREE']/rr[0]['relative_image'];old=target.read_bytes();Image.fromarray(c).save(target)
 try:ns['verify_and_score']()
 except ValueError as e:assert 'aggregate differs' in str(e)
 else:raise AssertionError('Modified image bytes not blocked')
 target.write_bytes(old)
 print('Synthetic end-to-end verification/SSIM/grouping/contact sheets and tampered image blocking: PASS',flush=True)
print('ALL LOCAL TESTS PASSED. Actual candidate image SSIM scores require Kaggle inputs.',flush=True)
