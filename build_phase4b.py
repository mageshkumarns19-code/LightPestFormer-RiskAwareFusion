from pathlib import Path
from textwrap import dedent
import io,zipfile,csv,json,hashlib,struct,gzip,base64,random
import pandas as pd
from group_manifest_helpers import *
root=Path(__file__).parent
a=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer_Phase4A_NearDuplicate_Audit-Results.zip')
z=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer_Phase4A2_Duplicate_Triage-Results.zip')
c=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer — Phase 3C Exact-duplicate-Results.zip')
h=lambda b:hashlib.sha256(b).hexdigest()
def rd(z,p,n):return pd.read_csv(io.BytesIO(z.read(p+'/'+n)),compression='gzip' if n.endswith('.gz') else None)
j=lambda z,p,n:json.loads(z.read(p+'/'+n))
f=rd(a,'phase4a','image_fingerprints.csv.gz');old=rd(a,'phase4a','candidate_pairs.csv.gz')
p=rd(z,'phase4a2','pair_similarity_scores.csv.gz');d=rd(z,'phase4a2','draft_candidate_group_manifest.csv.gz')
s=j(z,'phase4a2','triage_summary.json');pf=j(z,'phase4a2','preflight.json')
classes=json.loads(c.read('phase3c/classes_sorted.json'))
exc=list(csv.DictReader(io.StringIO(c.read('phase3c/evaluation_exclusions.csv').decode())))
assert s['status']=='TRIAGE_COMPLETE_REVIEW_REQUIRED' and s['draft_approved'] is False and s['candidate_pairs_scored']==20408
assert pf['source_phase4a_summary_sha256']==h(a.read('phase4a/near_duplicate_summary.json'))
assert pf['source_phase4a_candidate_pairs_gz_sha256']==h(a.read('phase4a/candidate_pairs.csv.gz'))
assert pf['source_phase4a_image_fingerprints_gz_sha256']==h(a.read('phase4a/image_fingerprints.csv.gz'))
assert p[old.columns].equals(old) and d[f.columns[:6]].equals(f[f.columns[:6]])
rows=f.to_dict('records')
packed_pairs=[(int(r.a_index),int(r.b_index),int(r.exact_pixel)) for r in p.itertuples()]
assert packed_pairs==sorted(packed_pairs) and len({(a,b) for a,b,e in packed_pairs})==len(packed_pairs)
edges=[(a,b) for a,b,e in packed_pairs];exact=[(a,b) for a,b,e in packed_pairs if e]
assert len(exact)==126
assigned,groups=make_manifest(rows,edges,exact,SEED)
validation=validate_manifest(rows,assigned,classes)
assert len([g for g in groups.values() if len(g)>1])==9293
historical=set(r['index'] for r in assigned if r['new_role']=='historical_test')
assert historical==set(d[(d.split=='test')&d.historical_proposal_keep]['index'])
expected_digest=allocation_digest(assigned)
role_dig={};sample={}
rng=random.Random(42)
for role in ACTIVE_ROLES:
 sub=[r for r in assigned if r['new_role']==role]
 digest=hashlib.sha256()
 for r in sub:digest.update(byte_row(r,rows[r['index']]['sha256']))
 role_dig[role]=digest.hexdigest()
 sample[role]=[{'index':r['index'],'relative_image':r['relative_image'],'sha256':rows[r['index']]['sha256']} for r in sorted(rng.sample(sub,12),key=lambda r:r['index'])]
b=b''.join(struct.pack('<IIB',a,b,e) for a,b,e in packed_pairs)
proof={'phase4a2_summary_sha256':h(z.read('phase4a2/triage_summary.json')),
       'phase4a2_group_manifest_gz_sha256':h(z.read('phase4a2/draft_candidate_group_manifest.csv.gz')),
       'phase4a2_scores_gz_sha256':h(z.read('phase4a2/pair_similarity_scores.csv.gz')),
       'phase4a_fingerprints_gz_sha256':pf['source_phase4a_image_fingerprints_gz_sha256'],
       'source_csv_hashes':pf['source_csv_hashes'],'original_counts':{'train':73146,'val':15606,'test':15880},
       'phase3c_exclusions':[{'split':r['split'],'line':int(r['line']),'label':r['label'],'relative_image':r['relative_image']} for r in exc],
       'classes':classes,'packed_pairs_sha256':h(b),'expected_pair_count':len(packed_pairs),'expected_exact_pairs':len(exact),
       'expected_linked_groups':9293,'allocation_sha256':expected_digest,'allocation_validation':validation,
       'expected_active_role_byte_digests':role_dig,'sample_image_hashes':sample,'seed':42}
packed=base64.b64encode(gzip.compress(b,mtime=0)).decode()

# Reference package: metadata only, full previously verified SHA and RGB pixel hash per source row.
summary={'status':'PROVISIONAL_GROUP_MANIFEST_GENERATED','approved_for_training':False,'independent_benchmark_approved':False,
         'allocation_sha256':expected_digest,'allocation_validation':validation,'seed':SEED,'development_target_fractions':dict(zip(ROLES,ROLE_FRACTIONS)),
         'expected_active_role_byte_digests':role_dig,'quarantine_and_assignment_reasons':dict(collections.Counter(r['assignment_reason'] for r in assigned)),
         'source_phase4a2_summary_sha256':proof['phase4a2_summary_sha256'],'source_csv_hashes':proof['source_csv_hashes'],
         'notes':['All nonexact candidate edges treated conservatively as provisional groups; not confirmed duplicates',
                  'No source files modified, no test inference, no model training',
                  'SHA fields copied from previously verified Phase4A fingerprints, not new image reads',
                  'Before training verify all active role image byte digests; independent IP102 and detector overlap gates remain']}
full=[{**r,'expected_image_sha256':rows[r['index']]['sha256'],'expected_pixel_sha256':rows[r['index']]['pixel_sha256']} for r in assigned]
def csv_bytes(rr):
 s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr);return s.getvalue().encode()
class_rows=[{'role':role,'label':cl,'images':sum(1 for r in [])} for role in [] for cl in []]
ct=collections.Counter((r['new_role'],r['label']) for r in assigned)
class_rows=[{'role':role,'label':cl,'images':ct[(role,cl)]} for role in (*ACTIVE_ROLES,'quarantined') for cl in classes]
reference=root/'Phase4B_GroupControlled_Reference_Manifests.zip'
with zipfile.ZipFile(reference,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zz:
 zz.writestr('group_controlled_reference_manifest.csv.gz',gzip.compress(csv_bytes(full),mtime=0))
 zz.writestr('manifest_summary.json',json.dumps(summary,indent=2))
 zz.writestr('class_counts.csv',csv_bytes(class_rows))
 zz.writestr('class_to_idx.json',json.dumps({cl:i for i,cl in enumerate(classes)},ensure_ascii=False,indent=2))
 zz.writestr('README.txt','Provisional metadata-only reference. All rows, original membership, candidate groups, role, reason, prior expected byte and pixel SHA-256. Filter new_role for backbone_train, checkpoint_val, router_fit, router_tune. historical_test is historical only, not independent test. quarantined rows excluded prospectively; no file deletion. Group policy not confirmed duplicate adjudication. Obtain author approval, verify active image bytes and independent dataset/detector provenance before training. Use Kaggle notebook to recreate and verify exact allocation.\n')
assert zipfile.ZipFile(reference).testzip() is None
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':dedent(s).strip().splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':dedent(s).strip().splitlines(True)})
md("""
# LightPestFormer — Phase 4B: Group-controlled development and benchmark readiness

**Metadata and integrity only; no training or test classification.** The complete verified Phase 4A.2 candidate graph is embedded. All nonexact edges are conservatively grouped, not declared confirmed duplicates. No image deletion or relabeling. Proposed manifests require author approval and stronger provenance review before experiments. The old test is historically inspected and is not an independent benchmark.

## Kaggle setup
1. Create a private notebook named **LightPestFormer_Phase4B_GroupControlled_Readiness**, import this file, and attach the same audited **insect204-preprocessed** dataset version. The previous results ZIP need not be attached.
2. Accelerator **None (CPU)**, Internet **Off**. Leave the first code cell at default. All original source CSVs are hash-checked, active paths checked, and 12 byte fingerprints per role checked. Full active image byte re-verification is optional (VERIFY_ALL_ACTIVE_IMAGE_BYTES=True; can take substantial time). Before actual training, every active development image's bytes must match its expected digest.
3. If you already have **IP102 v1.1**, optionally attach that original release as a separate dataset. The notebook will inspect its official-style metadata only. If auto-discovery fails, set IP102_ROOT/SPLIT_DIR/IMAGE_DIR/CLASS_FILE to actual mounted paths. If not attached, report NOT_ATTACHED_OR_NOT_DISCOVERED and continue. Native-resolution INSECT204 and original detector training dataset can optionally be attached for inventory; attachment names do not establish provenance.
4. Save & Run All (Commit), download output ZIP and send it for verification.

## Predeclared conservative group policy
- Preserve all 104,632 original rows and existing source CSV membership as provenance. Exclude Phase 3C exact-excluded rows; quarantine all candidate components with differing taxon labels, including training. Keep the Phase 4A.2 conservative historical test subset only (12,758 images); **no original test image or any original-test-linked component enters development**. Development can use original train and val because this is a new historical re-evaluation, not independent confirmation. Keep one deterministic representative per decoded exact-pixel group in eligible development. Never overwrite source files.
- Allocate the remaining one-label candidate groups by class with fixed seed 42, largest groups first, weighted squared target-size deviation and deterministic tie break. Approximate 70/10/10/10 image targets for backbone training, checkpoint selection, routing fit, and routing tune. Every group wholly within a single role, every role covers all 204 taxa. Candidate chains may over-group; low or absence of a hash match cannot prove source independence.
- Preserve original historical test data separately; it has been inspected before, and we do not load it for classification here. Future independent tests need untouched source families and cross-dataset/development/detector-training duplicate/provenance checks.
- IP102 structure reference: Wu et al., CVPR 2019 table 1 (45,095 train, 7,508 val, 22,619 test; 102 classes), https://openaccess.thecvf.com/content_CVPR_2019/papers/Wu_IP102_A_Large-Scale_Benchmark_Dataset_for_Insect_Pest_Recognition_CVPR_2019_paper.pdf ; official release https://github.com/xpwu95/IP102 . If lists differ, document dataset version rather than silently reconstruct official counts. Class index mapping and actual source/version/usage terms must be verified. No direct reuse of a 204-class checkpoint for 102 categories. The official IP102 release has bounding box annotations for a subset; detection provenance/annotation integrity needs its own audit.
""")
code("""
from pathlib import Path
import csv,io,json,hashlib,base64,gzip,struct,ntpath,collections,sys,time,os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

DATA_ROOT=Path('/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed')
CSV_ROOT=DATA_ROOT/'INSECT204'
IMAGE_TREE=CSV_ROOT/'INSECT204-A Novel Large-Scale Benchmark Dataset fo'/'INSECT204'
OUT=Path('/kaggle/working/phase4b')
CHECK_ALL_ACTIVE_PATHS=True
VERIFY_ALL_ACTIVE_IMAGE_BYTES=False  # Optional full verification. Later training must verify all development image bytes.
WORKERS=4
IP102_ROOT=''
IP102_SPLIT_DIR=''
IP102_IMAGE_DIR=''
IP102_CLASS_FILE=''
RAW_INSECT204_ROOT=''
DETECTOR_DATA_ROOT=''
OUT.mkdir(parents=True,exist_ok=True)
if any(OUT.iterdir()):raise RuntimeError('Use a fresh Kaggle commit/session, or archive prior output first.')
def save_json(name,obj):
    tmp=OUT/(name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8');tmp.replace(OUT/name)
def save_csv(name,rows,fields):
    tmp=OUT/(name+'.tmp')
    op=gzip.open if name.endswith('.gz') else open
    with op(tmp,'wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)
def blocked(stage,e):
    save_json('phase4b_summary.json',{'status':'BLOCKED','stage':stage,'error_type':type(e).__name__,'error':str(e),'training_performed':False,'test_classification_performed':False})
    raise e
save_json('phase4b_summary.json',{'status':'STARTED','training_performed':False,'test_classification_performed':False})
""")
md("## 2. Embedded verified Phase 4A.2 evidence (do not edit)")
code('PROOF=json.loads('+repr(json.dumps(proof,ensure_ascii=False,separators=(',',':')))+')\nPACKED_B64=(\n'+'\n'.join('    '+repr(packed[i:i+1024]) for i in range(0,len(packed),1024))+'\n)\npacked=gzip.decompress(base64.b64decode(PACKED_B64,validate=True))\ndel PACKED_B64\nif hashlib.sha256(packed).hexdigest()!=PROOF["packed_pairs_sha256"] or len(packed)!=9*PROOF["expected_pair_count"]:raise ValueError("Candidate graph fingerprint mismatch")\npairs=list(struct.iter_unpack("<IIB",packed))\ndel packed\nprint("Verified embedded graph:",len(pairs),"pairs")')
code((root/'group_manifest_helpers.py').read_text())
md("## 3. Source CSV integrity and deterministic allocation")
code("""
def load_rows():
    rows=[];hashes={};dropped={(r['split'],r['line']):r for r in PROOF['phase3c_exclusions']};matched=set()
    for split in ('train','val','test'):
        path=CSV_ROOT/f'insect204_{split}.csv';hashes[split]=sha256_file(path)
        if hashes[split]!=PROOF['source_csv_hashes'][split]:raise ValueError(f'{split} CSV differs from audited input')
        start=len(rows)
        with path.open(encoding='utf-8-sig',newline='') as f:
            for line,r in enumerate(csv.DictReader(f),2):
                y=(r['label'] or '').strip();old=(r['filepath'] or '').strip();name=ntpath.basename(old)
                if not y or not name or ntpath.basename(ntpath.dirname(old))!=y or y in ('.','..') or name in ('.','..') or '/' in y or chr(92) in y:raise ValueError(f'Invalid source row {split}:{line}')
                rel=y+'/'+name;key=(split,line)
                if key in dropped:
                    if dropped[key]['label']!=y or dropped[key]['relative_image']!=rel:raise ValueError('Phase3C exclusion row mismatch')
                    matched.add(key)
                rows.append({'index':len(rows),'split':split,'line':line,'label':y,'relative_image':rel,'phase3c_retained':key not in dropped})
        ss=rows[start:]
        if len(ss)!=PROOF['original_counts'][split] or sorted({r['label'] for r in ss})!=PROOF['classes']:raise ValueError('Source count/taxon mismatch')
    if matched!=set(dropped) or len({r['relative_image'] for r in rows})!=len(rows):raise ValueError('Source paths/exclusions mismatch')
    return rows,hashes
try:
    rows,csv_hashes=load_rows()
    if pairs!=sorted(pairs) or len({(a,b) for a,b,e in pairs})!=len(pairs) or any(not (0<=a<b<len(rows) and e in (0,1)) for a,b,e in pairs):raise ValueError('Invalid embedded candidate records')
    edges=[(a,b) for a,b,e in pairs];exact=[(a,b) for a,b,e in pairs if e]
    if len(exact)!=PROOF['expected_exact_pairs']:raise ValueError('Exact pixel pair count mismatch')
    assigned,groups=make_manifest(rows,edges,exact,PROOF['seed'])
    if sum(len(g)>1 for g in groups.values())!=PROOF['expected_linked_groups']:raise ValueError('Candidate grouping mismatch')
    proof_validation=validate_manifest(rows,assigned,PROOF['classes'])
    if proof_validation!=PROOF['allocation_validation'] or allocation_digest(assigned)!=PROOF['allocation_sha256']:
        raise ValueError('Allocation differs from independently derived Phase4B reference; stop')
    print(json.dumps(proof_validation,indent=2))
except Exception as e:blocked('source_or_group_allocation',e)
""")
md("""
## 4. Active image paths and byte verification

The original audited SHA-256 for every selected role is preserved as an ordered cryptographic digest. By default only 12 candidate image bytes per role (60 total) are reverified; the remaining image contents are not reread. Source CSV hashes and the image path checks do not replace whole-role byte verification. If enabled, the optional full integrity read checks all active image hashes; no image classification or decoding is performed.
""")
code("""
def checked_path(r):
    p=(IMAGE_TREE/r['relative_image']).resolve()
    if not p.is_relative_to(IMAGE_TREE.resolve()) or not p.is_file():raise ValueError(f'Missing or unsafe path: {r["relative_image"]}')
    return p
try:
    t0=time.monotonic()
    active=[r for r in assigned if r['new_role'] in ACTIVE_ROLES]
    if CHECK_ALL_ACTIVE_PATHS:
        # Path metadata only; no image decode or classification.
        for off in range(0,len(active),4096):
            for r in active[off:off+4096]:checked_path(r)
            if off%16384==0:print(f'Active paths checked {min(off+4096,len(active)):,}/{len(active):,}',flush=True)
    checks=[]
    for role in ACTIVE_ROLES:
        for proof in PROOF['sample_image_hashes'][role]:
            r=assigned[proof['index']]
            if r['new_role']!=role or r['relative_image']!=proof['relative_image']:raise ValueError('Byte sample membership mismatch')
            sha=sha256_file(checked_path(r))
            if sha!=proof['sha256']:raise ValueError(f'Sampled byte hash mismatch {r["relative_image"]}')
            checks.append({'index':r['index'],'new_role':role,'relative_image':r['relative_image'],'sha256':sha})
    save_csv('verified_byte_samples.csv',checks,list(checks[0]))
    actual={}
    if VERIFY_ALL_ACTIVE_IMAGE_BYTES:
        for role in ACTIVE_ROLES:
            subset=[r for r in active if r['new_role']==role];dig=hashlib.sha256()
            def digest_image(r):return sha256_file(checked_path(r))
            for off in range(0,len(subset),2048):
                part=subset[off:off+2048]
                with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                    for r,sha in zip(part,ex.map(digest_image,part)):dig.update(byte_row(r,sha))
                print(f'{role}: {min(off+len(part),len(subset)):,}/{len(subset):,} image byte hashes',flush=True)
            actual[role]=dig.hexdigest()
            if actual[role]!=PROOF['expected_active_role_byte_digests'][role]:raise ValueError(f'Full role byte digest mismatch: {role}')
    integrity={'status':'PASS_FULL_ACTIVE_BYTES' if VERIFY_ALL_ACTIVE_IMAGE_BYTES else 'PASS_SAMPLED_BYTES','active_rows':len(active),'active_paths_checked':len(active) if CHECK_ALL_ACTIVE_PATHS else 0,
               'sample_byte_hashes_verified':len(checks),'full_active_role_bytes_reverified':VERIFY_ALL_ACTIVE_IMAGE_BYTES,
               'expected_active_role_byte_digests':PROOF['expected_active_role_byte_digests'],'actual_full_role_byte_digests':actual,
               'elapsed_seconds':time.monotonic()-t0}
    save_json('image_integrity.json',integrity);print(json.dumps(integrity,indent=2))
except Exception as e:blocked('active_image_integrity',e)
""")
md("## 5. Write provisional group-controlled metadata manifests and class maps")
code("""
try:
    fields=list(assigned[0])
    save_csv('group_controlled_manifest.csv.gz',assigned,fields)
    for role in ACTIVE_ROLES:
        rr=[r for r in assigned if r['new_role']==role]
        save_csv(role+'_manifest.csv',rr,fields)
    save_csv('quarantine_manifest.csv.gz',[r for r in assigned if r['new_role']=='quarantined'],fields)
    ct=collections.Counter((r['new_role'],r['label']) for r in assigned)
    support=[{'role':role,'label':cl,'images':ct[(role,cl)]} for role in (*ACTIVE_ROLES,'quarantined') for cl in PROOF['classes']]
    save_csv('class_counts.csv',support,['role','label','images'])
    save_json('class_to_idx.json',{cl:i for i,cl in enumerate(PROOF['classes'])})
    save_json('allocation_proof.json',{'status':'PROVISIONAL_GROUP_MANIFEST_GENERATED','allocation_sha256':allocation_digest(assigned),
              'source_phase4a2_summary_sha256':PROOF['phase4a2_summary_sha256'],'source_phase4a2_group_manifest_gz_sha256':PROOF['phase4a2_group_manifest_gz_sha256'],
              'source_phase4a2_scores_gz_sha256':PROOF['phase4a2_scores_gz_sha256'],'source_phase4a_fingerprints_gz_sha256':PROOF['phase4a_fingerprints_gz_sha256'],
              'source_csv_hashes':csv_hashes,'seed':PROOF['seed'],'target_development_fractions':dict(zip(ROLES,ROLE_FRACTIONS)),
              'validation':proof_validation,'assignment_reasons':dict(collections.Counter(r['assignment_reason'] for r in assigned)),
              'active_role_expected_byte_digests':PROOF['expected_active_role_byte_digests'],'approved_for_training':False})
except Exception as e:blocked('write_provisional_manifests',e)
""")
md("""
## 6. Independent benchmark readiness (optional mounted resources)

No automatic downloads. Inventory IP102 official-style split metadata and class file, verify relative paths and compare counts with the published reference. Detection annotation folders are inventory only. Only training-image headers are sampled if IP102 is attached; no test image decoding/classification. Matching public counts does not prove the release is authentic, independent, or overlap-free. If missing, the notebook still completes INSECT204 metadata preparation.
""")
code((root/'benchmark_inventory.py').read_text())
code("""
try:
    mounts=mount_roots('/kaggle/input')
    readiness={'status':'INDEPENDENT_BENCHMARK_NOT_APPROVED','inventory_only':True,'mounted_sources':[str(p) for p in mounts],
               'ip102':ip102_inventory(mounts,IP102_ROOT,IP102_SPLIT_DIR,IP102_IMAGE_DIR,IP102_CLASS_FILE),
               'native_resolution_insect204':optional_resource_inventory(mounts,RAW_INSECT204_ROOT,['insect204raw','rawinsect204','insect204original','originalinsect204']),
               'detector_training_source':optional_resource_inventory(mounts,DETECTOR_DATA_ROOT,['agropest12','croppests']),
               'author_confirmation_required':['Actual IP102 version/license and whether official test has been used before','Native-resolution INSECT204 source availability',
                        'Detector training images/annotations/version; cross-dataset overlap check','Review or conservatively quarantine provisional candidate groups before approving training'],
               'no_test_classification':True,'no_training':True}
    save_json('independent_benchmark_readiness.json',readiness)
    print(json.dumps(readiness,indent=2))
except Exception as e:
    readiness={'status':'INDEPENDENT_BENCHMARK_INVENTORY_ERROR','error':str(e),'inventory_only':True}
    save_json('independent_benchmark_readiness.json',readiness)
""")
md("## 7. Stop before training")
code("""
report={'status':'GROUP_CONTROLLED_MANIFEST_READY_REVIEW_REQUIRED','allocation_sha256':allocation_digest(assigned),
        'allocation_validation':proof_validation,'assignment_reasons':dict(collections.Counter(r['assignment_reason'] for r in assigned)),
        'image_integrity_status':integrity['status'],'independent_benchmark_status':readiness['status'],
        'ip102_inventory_status':readiness.get('ip102',{}).get('status','UNKNOWN'),'approved_for_training':False,'independent_benchmark_approved':False,
        'training_performed':False,'test_classification_performed':False,'input_files_modified':False,
        'next_gates':['Review source/taxon issues and approve conservative policy','Full active development image byte verification before training',
                      'External benchmark and detector training group-overlap/provenance audit','Freeze training hyperparameters and seed plan on development only'],
        'limitations':['Provisional candidate graph, not all true duplicates confirmed; conservative grouping can over-quarantine',
                       'Cross-source and unseen near duplicates may remain','Historical INSECT204 is not untouched independent evaluation',
                       'Prepared 224x224; native resolution detector evidence not established','IP102 structure inventory is not an independence audit']}
save_json('phase4b_summary.json',report)
print(json.dumps(report,indent=2))
""")
md("""
Download output ZIP and upload here. Required: phase4b_summary.json, allocation_proof.json, image_integrity.json, independent_benchmark_readiness.json, group_controlled_manifest.csv.gz, role manifests, quarantine_manifest.csv.gz, class_counts.csv, class_to_idx.json, verified_byte_samples.csv. No training until policy, active-byte verification and detector-source provenance gates are addressed. The reference output is not a new independent test set.
""")
for i,ce in enumerate(cells):
 if ce['cell_type']=='code':compile(''.join(ce['source']),f'cell{i}','exec')
 ce['id']=f'phase4b-{i:02d}'
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
out=root/'LightPestFormer_Phase4B_GroupControlled_Readiness.ipynb';out.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
assert out.stat().st_size<800000
print(out,out.stat().st_size,'bytes',len(cells),'cells')
print(reference,reference.stat().st_size,'bytes')
print('Counts',validation)
