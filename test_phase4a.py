import tempfile,io,csv,json,hashlib,contextlib,os
from pathlib import Path
import numpy as np
from PIL import Image
from near_duplicate_helpers import count_bits,screen_radius4,group_components,image_fingerprints
rng=np.random.default_rng(42)
# Complete candidate enumeration vs brute force including repeated, mutated, and different-block fingerprints.
h=rng.integers(0,2**64,size=180,dtype=np.uint64)
for j in range(0,40,2):
    h[j+1]=h[j]^np.uint64((1<<((j+2)%64))|(1<<((j+17)%64))|(1<<((j+31)%64))|(1<<((j+45)%64)))
h[44]=h[42]
expected={(a,b) for a in range(len(h)) for b in range(a+1,len(h)) if (int(h[a])^int(h[b])).bit_count()<=4}
assert list(count_bits(h))==[int(x).bit_count() for x in h]
edges=set();stats={'matrix_checks':0,'largest_bucket':0,'completed_bands':[]}
done,why=screen_radius4(h,edges,10**8,10**6,stats,'fixture',block=8)
assert done and edges==expected,(len(edges),len(expected))
print('Exact hash-radius search equals brute force:',len(edges),'pairs',flush=True)
dense=np.zeros(30,dtype=np.uint64);edges=set();stats={'matrix_checks':0,'largest_bucket':0,'completed_bands':[]}
done,why=screen_radius4(dense,edges,10**8,10,stats,'dense',block=8)
assert not done and len(edges)==10 and why
print('Candidate budget explicitly stops search: PASS',flush=True)
assert group_components(6,[(0,1),(1,2),(4,5)])==[[0,1,2],[4,5]]
# End-to-end notebook on tiny synthetic manifest (image bytes from synthetic fixture only).
p=Path(__file__).parent;nb=json.loads((p/'LightPestFormer_Phase4A_NearDuplicate_Audit.ipynb').read_text())
src=lambda i:''.join(nb['cells'][i]['source'])
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(src(i),str(i),'exec')
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);ns={}
    exec(src(1).replace("Path('/kaggle/working/phase4a')",f"Path({str(root/'out')!r})"),ns)
    ns['CSV_ROOT']=root/'csv';ns['CSV_ROOT'].mkdir();ns['IMAGE_TREE']=root/'images';ns['IMAGE_TREE'].mkdir()
    pix=rng.integers(0,256,(224,224,3),dtype=np.uint8)
    pix2=pix.copy();pix2[40,40,0]^=1
    classes=['alpha','beta'];meta=[];digests={}
    for split in ('train','val','test'):
        fp=ns['CSV_ROOT']/f'insect204_{split}.csv'
        dig=hashlib.sha256()
        with fp.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,['filepath','label']);w.writeheader()
            for i,c in enumerate(classes,2):
                name=split+'.png';rel=c+'/'+name;target=ns['IMAGE_TREE']/rel;target.parent.mkdir(exist_ok=True)
                a=pix if c=='alpha' and split!='val' else pix2 if c=='alpha' else rng.integers(0,256,(224,224,3),dtype=np.uint8)
                Image.fromarray(a).save(target)
                w.writerow({'filepath':'E:\\data\\'+c+'\\'+name,'label':c})
                sha,pixel,dh,ph=image_fingerprints(target.read_bytes())
                dig.update((json.dumps([i,c,rel,sha],ensure_ascii=False,separators=(',',':'))+'\n').encode())
                meta.append({'split':split,'line':i,'label':c,'relative_image':rel,'sha256':sha,'pixel_sha256':pixel})
        digests[split]=dig.hexdigest()
    ns['PROOF']={'phase3c_summary_sha256':'fixture','classes':classes,'original_counts':{s:2 for s in digests},'original_manifest_sha256':{s:hashlib.sha256((ns['CSV_ROOT']/f'insect204_{s}.csv').read_bytes()).hexdigest() for s in digests},
        'ordered_image_byte_digest':digests,'exclusions':[r for r in meta if r['split']=='test' and r['label']=='alpha']}
    # Execute helper and all remaining downstream notebook cells.
    for i in range(4,len(nb['cells'])):
        if nb['cells'][i]['cell_type']=='code':exec(src(i),ns)
    result=json.loads((ns['OUT']/'near_duplicate_summary.json').read_text())
    assert result['screen_complete'] and result['verified_images']==6 and result['known_exact_pixel_pairs_all']==1
    assert result['nonexact_candidate_pairs']>=2 and result['nonexact_cross_retained_split_pairs']>=1
    assert result['status']=='SCREEN_COMPLETE_REVIEW_REQUIRED'
    assert not result['training_performed'] and not result['test_classification_performed']
    print('Synthetic six-image end-to-end notebook, byte proof, exact and near flags, review outputs: PASS',flush=True)
print('ALL LOCAL TESTS PASSED; actual full Kaggle image screen not yet run.',flush=True)
