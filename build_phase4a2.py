from pathlib import Path
from textwrap import dedent
import zipfile,io,json,hashlib,csv,struct,gzip,base64
import pandas as pd
import numpy as np
from triage_helpers import proof_line, historical_proposal
root=Path(__file__).parent
z=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer_Phase4A_NearDuplicate_Audit-Results.zip')
c=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer — Phase 3C Exact-duplicate-Results.zip')
h=lambda b:hashlib.sha256(b).hexdigest()
rd=lambda name:pd.read_csv(io.BytesIO(z.read('phase4a/'+name)),compression='gzip' if name.endswith('.gz') else None)
s=json.loads(z.read('phase4a/near_duplicate_summary.json'));v=json.loads(z.read('phase4a/fingerprint_verification.json'))
pf=json.loads(z.read('phase4a/preflight.json'))
corr=json.loads(c.read('phase3c/correction_summary.json'))
classes=json.loads(c.read('phase3c/classes_sorted.json'))
ex=list(csv.DictReader(io.StringIO(c.read('phase3c/evaluation_exclusions.csv').decode('utf8'))))
assert z.testzip() is None and s['screen_complete'] and v['status']=='PASS' and len(ex)==62
assert pf['phase3c_summary_sha256']==s['phase3c_summary_sha256']==h(c.read('phase3c/correction_summary.json'))
assert pf['source_csv_hashes']==corr['verified_original_manifest_sha256']
assert v['ordered_image_byte_digest']==corr['verified_ordered_image_byte_digest']
f=rd('image_fingerprints.csv.gz');p=rd('candidate_pairs.csv.gz');g=rd('candidate_components.csv.gz')
assert len(f)==104632 and len(p)==20408 and np.array_equal(f['index'],np.arange(len(f)))
ep=sorted(set(p.a_index)|set(p.b_index));assert len(ep)==23110
assert all(int(a)<int(b) for a,b in zip(p.a_index,p.b_index))
pairs=list(zip(p.a_index.astype(int),p.b_index.astype(int),p.dhash_distance.astype(int),p.phash_distance.astype(int)))
assert pairs==sorted(pairs) and len({(a,b) for a,b,_,_ in pairs})==len(pairs)
assert all(min(d,ph)<=4 for _,_,d,ph in pairs)
assert set(ep)==set(g['index'])
dig=hashlib.sha256()
frows=f.to_dict('records')
for i in ep:
 r=frows[i];dig.update(proof_line(r,r['sha256'],r['pixel_sha256']))
b=b''.join(struct.pack('<IIBB',a,b,dd,pp) for a,b,dd,pp in pairs)
proof={'source_phase4a_summary_sha256':h(z.read('phase4a/near_duplicate_summary.json')),
       'source_phase4a_candidate_pairs_gz_sha256':h(z.read('phase4a/candidate_pairs.csv.gz')),
       'source_phase4a_image_fingerprints_gz_sha256':h(z.read('phase4a/image_fingerprints.csv.gz')),
       'source_phase3c_summary_sha256':s['phase3c_summary_sha256'],
       'original_csv_sha256':pf['source_csv_hashes'],'original_counts':s['original_counts'],'classes':classes,
       'phase3c_exclusions':[{'split':r['split'],'line':int(r['line']),'label':r['label'],'relative_image':r['relative_image']} for r in ex],
       'expected_subset_count':len(ep),'expected_subset_digest':dig.hexdigest(),'expected_pair_count':len(pairs),
       'packed_pair_sha256':h(b),'expected_exact_pair_count':126,'expected_nonexact_cross_retained':9300,'expected_nonexact_different_label':2713,
       'expected_all_candidate_components':9293,'expected_largest_component':134}
# Independently establish deterministic conservative proposal counts from the complete Phase4A graph.
tab,groups,_=historical_proposal(frows,[(a,b) for a,b,_,_ in pairs],[])
t=pd.DataFrame(tab);counts=t[t.historical_proposal_keep].groupby('split').size().to_dict()
assert counts=={'test':12758,'train':73146,'val':12485}
proof['expected_historical_draft_counts']=counts
packed=base64.b64encode(gzip.compress(b,mtime=0)).decode()
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':dedent(s).strip().splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':dedent(s).strip().splitlines(True)})
md("""
# LightPestFormer — Phase 4A.2: Candidate duplicate confirmation and triage

**No automatic confirmation of nonexact duplicates.** This follows the verified Phase 4A candidate screen (20,408 pairs, 23,110 involved images). Only exact decoded pixels are treated as established pixel equality. Other pairs receive reproducible aligned-image similarity scores and review priorities, not ground-truth duplicate decisions.

## Kaggle settings
1. Create a new private notebook called **LightPestFormer_Phase4A2_Duplicate_Triage** and import this file.
2. Attach the same version of **insect204-preprocessed** only. No previous output ZIP, model checkpoints or extra datasets needed: the complete Phase 4A candidate graph and cryptographic evidence are embedded compactly.
3. Accelerator **None (CPU)**, internet **Off**. Leave configuration unchanged. Save & Run All (Commit).
4. Only 23,110 candidate endpoint images are read and verified, rather than all 104,632. A temporary RGB image cache requires about 3.5 GB of available local temporary disk; it is removed after the calculation. Original CSV hashes are also verified. The other 81,522 image files are not re-read.
5. Send the output ZIP for further analysis. Do not delete images or train from draft manifests before author review.

## Scientific scope
- Exact pixel equality is established by the RGB hash and an array check. Aligned grayscale SSIM (7×7 uniform window), normalized RGB MAE/RMSE, PSNR and exact RGB pixel fraction are diagnostics. Predeclared high-score thresholds are **heuristic** and not calibrated duplicate classifiers. Low scores do not rule out same source/specimen, especially shifted/resized/rotated images. Similar backgrounds and visually similar species can give high scores.
- All original pairs and hash distances are preserved; no new similarity search, no label correction, no test classification, no training. Test images are accessed only for candidate integrity comparisons. Raw-source independence and cross-dataset overlap remain unresolved.
- Two group assignments are produced: all candidate edges (conservative complete graph from Phase 4A) and exact or very-high aligned edges (still provisional). Connected-component chains may over-group unrelated photographs. Keep all original training membership; compute a *draft historical evaluation quarantine* of evaluation members linked to original cross-split groups or differing-label groups, including Phase 3C exclusions. This is not a newly independent benchmark or an approved training split. Within-split candidates remain grouped for review and potential cluster-aware evaluation. No automatic file deletion.
""")
code("""
from pathlib import Path
import csv, json, hashlib, gzip, io, base64, struct, ntpath, collections, time, sys, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import scipy
from PIL import Image, ImageDraw

DATA_ROOT=Path('/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed')
CSV_ROOT=DATA_ROOT/'INSECT204'
IMAGE_TREE=CSV_ROOT/'INSECT204-A Novel Large-Scale Benchmark Dataset fo'/'INSECT204'
OUT=Path('/kaggle/working/phase4a2')
WORKERS=4
REVIEW_QUEUE_SIZE=500
CONTACT_PER_TIER=12
OUT.mkdir(parents=True,exist_ok=True)
if any(OUT.iterdir()):raise RuntimeError('Use a fresh commit/session; archive old output before rerunning.')
def save_json(name,obj):
    tmp=OUT/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding='utf8');tmp.replace(OUT/name)
def save_csv(name,rows,fields):
    tmp=OUT/(name+'.tmp')
    op=gzip.open if name.endswith('.gz') else open
    with op(tmp,'wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)
def blocked(stage,e):
    save_json('triage_summary.json',{'status':'BLOCKED','stage':stage,'error_type':type(e).__name__,'error':str(e),'training_performed':False,'test_classification_performed':False})
    raise e
save_json('triage_summary.json',{'status':'STARTED','training_performed':False,'test_classification_performed':False})
""")
md("## 2. Embedded verified candidate graph and evidence (do not edit)")
code('PROOF=json.loads('+repr(json.dumps(proof,ensure_ascii=False,separators=(',',':')))+')\nPACKED_B64=(\n'+'\n'.join('    '+repr(packed[i:i+1024]) for i in range(0,len(packed),1024))+'\n)\npacked=gzip.decompress(base64.b64decode(PACKED_B64,validate=True))\ndel PACKED_B64\nif hashlib.sha256(packed).hexdigest()!=PROOF["packed_pair_sha256"] or len(packed)!=10*PROOF["expected_pair_count"]:\n    raise ValueError("Embedded pair evidence changed")\npairs=list(struct.iter_unpack("<IIBB",packed))\ndel packed\nprint("Verified embedded pair count:",len(pairs))')
code((root/'triage_helpers.py').read_text())
md("## 3. Verify source CSVs, row identity, candidate graph and available disk")
code("""
def load_rows():
    rows=[];hashes={};dropped={(r['split'],r['line']):r for r in PROOF['phase3c_exclusions']};matched=set()
    for split in ('train','val','test'):
        path=CSV_ROOT/f'insect204_{split}.csv';hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[split]!=PROOF['original_csv_sha256'][split]:raise ValueError(f'{split} CSV differs from Phase4A audited input')
        start=len(rows)
        with path.open(encoding='utf-8-sig',newline='') as f:
            for line,r in enumerate(csv.DictReader(f),2):
                y=(r['label'] or '').strip();historical=(r['filepath'] or '').strip();name=ntpath.basename(historical)
                if not y or not name or ntpath.basename(ntpath.dirname(historical))!=y or y in ('.','..') or name in ('.','..') or '/' in y or chr(92) in y:raise ValueError(f'Invalid source row {split}:{line}')
                rel=y+'/'+name;key=(split,line)
                if key in dropped:
                    q=dropped[key]
                    if q['label']!=y or q['relative_image']!=rel:raise ValueError('Phase3C exact exclusion changed')
                    matched.add(key)
                rows.append({'index':len(rows),'split':split,'line':line,'label':y,'relative_image':rel,'phase3c_retained':key not in dropped})
        rr=rows[start:]
        if len(rr)!=PROOF['original_counts'][split] or sorted({r['label'] for r in rr})!=PROOF['classes']:raise ValueError('Count or taxa mismatch')
    if matched!=set(dropped) or len({r['relative_image'] for r in rows})!=len(rows):raise ValueError('Original row paths/exclusions mismatch')
    return rows,hashes
try:
    rows,csv_hashes=load_rows()
    if len(pairs)!=PROOF['expected_pair_count'] or pairs!=sorted(pairs) or len({(a,b) for a,b,_,_ in pairs})!=len(pairs):raise ValueError('Pair ordering or uniqueness mismatch')
    if any(not (0<=a<b<len(rows) and 0<=d<=64 and 0<=p<=64 and min(d,p)<=4) for a,b,d,p in pairs):raise ValueError('Invalid candidate pair')
    endpoints=sorted({i for a,b,_,_ in pairs for i in (a,b)})
    if len(endpoints)!=PROOF['expected_subset_count']:raise ValueError('Candidate endpoint count mismatch')
    cache_bytes=len(endpoints)*224*224*3
    temp_root=Path(tempfile.gettempdir())
    if shutil.disk_usage(temp_root).free<cache_bytes+512*1024*1024:raise RuntimeError(f'Local temp disk needs {cache_bytes+512*1024*1024:,} free bytes')
    save_json('preflight.json',{'status':'PASS','source_phase4a_summary_sha256':PROOF['source_phase4a_summary_sha256'],'source_phase4a_candidate_pairs_gz_sha256':PROOF['source_phase4a_candidate_pairs_gz_sha256'],
              'source_phase4a_image_fingerprints_gz_sha256':PROOF['source_phase4a_image_fingerprints_gz_sha256'],'source_csv_hashes':csv_hashes,
              'original_rows':len(rows),'candidate_pairs':len(pairs),'candidate_images':len(endpoints),'unread_image_count':len(rows)-len(endpoints),'temporary_rgb_cache_bytes':cache_bytes,
              'runtime':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'Pillow':Image.__version__}})
    print('Source CSVs verified; candidate image reads:',len(endpoints),'; pair scores:',len(pairs))
except Exception as e:blocked('preflight',e)
""")
md("""
## 4. Verify every candidate endpoint and compute aligned-image scores

A single temporary memmap avoids repeatedly reading slow input mounts for pairs sharing images. The ordered aggregate of every candidate endpoint's SHA-256 and RGB decoded fingerprint must exactly match the prior Phase 4A evidence before scoring. The cache is deleted after use (even if an exception occurs).
""")
code("""
def read_endpoint(i):
    r=rows[i];path=(IMAGE_TREE/r['relative_image']).resolve()
    if not path.is_relative_to(IMAGE_TREE.resolve()) or not path.is_file():raise ValueError(f'Missing or invalid candidate image: {r["relative_image"]}')
    data=path.read_bytes();sha=hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        if im.size!=(224,224):raise ValueError(f'Changed prepared dimensions: {r["relative_image"]}')
        a=np.asarray(im.convert('RGB'),dtype=np.uint8).copy()
    if np.all(a==a[0,0,:]):raise ValueError('Constant candidate image')
    return sha,pixel_fingerprint(a),a

def write_contact_sheets(scored,cache,loc):
    # Stratified high-priority samples, NOT random representative samples and NOT adjudication.
    tiers=['VERY_HIGH_ALIGNED_CANDIDATE','HIGH_ALIGNED_CANDIDATE','OTHER_UNREVIEWED_CANDIDATE']
    contact=[]
    for tier in tiers:
        eligible=[r for r in scored if r['similarity_tier']==tier]
        eligible.sort(key=priority_key)
        contact.extend(eligible[:CONTACT_PER_TIER])
    save_csv('contact_sheet_index.csv',contact,list(scored[0]) if scored else ['pair_id'])
    for start in range(0,len(contact),6):
        part=contact[start:start+6];sheet=Image.new('RGB',(1000,165*len(part)),(255,255,255));dr=ImageDraw.Draw(sheet)
        for j,r in enumerate(part):
            y=j*165
            for x,key in [(5,'a_index'),(170,'b_index')]:
                im=Image.fromarray(np.asarray(cache[loc[r[key]]])).resize((150,150),Image.Resampling.LANCZOS)
                sheet.paste(im,(x,y+5))
            txt=(f'{r["pair_id"]} | {r["a_split"]} vs {r["b_split"]}\\n{r["a_label"]}\\n{r["b_label"]}\\n{r["similarity_tier"]}\\n'
                 f'SSIM={r["ssim_luma"]:.4f}  MAE={r["mae_rgb_01"]:.4f}  d/p={r["dhash_distance"]}/{r["phash_distance"]}\\n'
                 f'Retained cross-split={r["cross_retained_splits"]}; differing label={r["different_label"]}')
            dr.multiline_text((335,y+8),txt,fill='black',spacing=3)
        sheet.save(OUT/f'triage_contact_sheet_{start//6+1:02d}.jpg',quality=90)
    return len(contact)

TIER_ORDER={'EXACT_PIXEL_EQUAL':0,'VERY_HIGH_ALIGNED_CANDIDATE':1,'HIGH_ALIGNED_CANDIDATE':2,'OTHER_UNREVIEWED_CANDIDATE':3}
def priority_key(r):
    return (not r['cross_retained_splits'],not r['different_label'],TIER_ORDER[r['similarity_tier']],
            -r['ssim_luma'],r['mae_rgb_01'],r['a_index'],r['b_index'])

def verify_and_score():
    t0=time.monotonic();loc={i:j for j,i in enumerate(endpoints)}
    with tempfile.TemporaryDirectory(prefix='lpf_triage_') as tmp:
        cache=np.memmap(Path(tmp)/'candidate_rgb.uint8',mode='w+',dtype=np.uint8,shape=(len(endpoints),224,224,3))
        try:
            digest=hashlib.sha256();fingerprints={}
            for off in range(0,len(endpoints),1024):
                part=endpoints[off:off+1024]
                with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                    for i,(sha,pix,a) in zip(part,ex.map(read_endpoint,part)):
                        cache[loc[i]]=a;fingerprints[i]=(sha,pix);digest.update(proof_line(rows[i],sha,pix))
                print(f'Candidate images verified: {off+len(part):,}/{len(endpoints):,}; {(time.monotonic()-t0)/60:.1f} min',flush=True)
            cache.flush()
            actual=digest.hexdigest()
            if actual!=PROOF['expected_subset_digest']:raise ValueError('Candidate image byte/pixel aggregate differs from Phase4A')
            save_csv('verified_candidate_images.csv.gz',[{**rows[i],'sha256':fingerprints[i][0],'pixel_sha256':fingerprints[i][1]} for i in endpoints],
                     ['index','split','line','label','relative_image','phase3c_retained','sha256','pixel_sha256'])
            save_json('subset_verification.json',{'status':'PASS','verified_candidate_images':len(endpoints),'candidate_subset_sha256':actual,
                      'expected_subset_sha256':PROOF['expected_subset_digest'],'read_all_original_images':False,'elapsed_seconds':time.monotonic()-t0})
            scored=[];t1=time.monotonic()
            for num,(a,b,dd,pp) in enumerate(pairs,1):
                A,B=rows[a],rows[b];exact=fingerprints[a][1]==fingerprints[b][1]
                m=aligned_metrics(cache[loc[a]],cache[loc[b]],exact)
                cross=A['split']!=B['split'];retained=bool(A['phase3c_retained'] and B['phase3c_retained'])
                tier=similarity_tier(m,exact,dd,pp)
                scored.append({'pair_id':f'{a}:{b}','a_index':a,'b_index':b,'a_split':A['split'],'b_split':B['split'],
                     'a_label':A['label'],'b_label':B['label'],'a_relative_image':A['relative_image'],'b_relative_image':B['relative_image'],
                     'dhash_distance':dd,'phash_distance':pp,'exact_pixel':exact,'cross_original_split':cross,
                     'different_label':A['label']!=B['label'],'both_phase3c_retained':retained,'cross_retained_splits':bool(cross and retained),
                     **m,'similarity_tier':tier,'review_status':'EXACT_PIXEL_EQUAL' if exact else 'UNREVIEWED_CANDIDATE'})
                if num%2000==0 or num==len(pairs):
                    print(f'Pairs scored: {num:,}/{len(pairs):,}; {(time.monotonic()-t1)/60:.1f} min',flush=True)
            if sum(r['exact_pixel'] for r in scored)!=PROOF['expected_exact_pair_count']:raise ValueError('Exact pixel pair count differs from Phase4A')
            if sum(not r['exact_pixel'] and r['cross_retained_splits'] for r in scored)!=PROOF['expected_nonexact_cross_retained']:raise ValueError('Retained cross-split count differs')
            if sum(not r['exact_pixel'] and r['different_label'] for r in scored)!=PROOF['expected_nonexact_different_label']:raise ValueError('Differing label count differs')
            save_csv('pair_similarity_scores.csv.gz',scored,list(scored[0]))
            queue=sorted((r for r in scored if not r['exact_pixel']),key=priority_key)
            fields=list(scored[0])+['decision','reviewer','notes']
            save_csv('all_nonexact_review_candidates.csv.gz',[dict(r,decision='',reviewer='',notes='') for r in queue],fields)
            save_csv('manual_review_queue.csv',[dict(r,decision='',reviewer='',notes='') for r in queue[:REVIEW_QUEUE_SIZE]],fields)
            contact_n=0
            try:contact_n=write_contact_sheets(scored,cache,loc)
            except Exception as e:save_json('contact_sheet_warning.json',{'error':str(e),'note':'Pair score CSVs remain valid'})
            return scored,contact_n,time.monotonic()-t0
        finally:
            del cache
try:scored,contact_n,scoring_seconds=verify_and_score()
except Exception as e:blocked('candidate_verification_or_scoring',e)
""")
md("""
## 5. Draft group-control manifests

All candidate edges are used as a conservative *provisional* grouping, including low aligned-similarity candidates: low pixel agreement does not prove distinct source. The exact/very-high subgroup is a sensitivity diagnostic, not the confirmed duplicate graph. Training membership stays unchanged; the historical-draft proposal quarantines evaluation members of original cross-split or differing-label components. Same-label within-split candidate groups remain intact. A future independent partition requires source/adjudication review, group-aware splitting, raw data and external benchmark provenance.
""")
code("""
try:
    all_edges=[(r['a_index'],r['b_index']) for r in scored]
    strong_edges=[(r['a_index'],r['b_index']) for r in scored if r['similarity_tier'] in ('EXACT_PIXEL_EQUAL','VERY_HIGH_ALIGNED_CANDIDATE')]
    manifest,groups,strong=historical_proposal(rows,all_edges,strong_edges)
    if sum(len(g)>1 for g in groups.values())!=PROOF['expected_all_candidate_components'] or max(map(len,groups.values()))!=PROOF['expected_largest_component']:
        raise ValueError('Candidate components differ from Phase4A')
    out=pd.DataFrame(manifest)
    kept=out[out.historical_proposal_keep]
    counts={k:int(v) for k,v in kept.groupby('split').size().items()}
    if counts!=PROOF['expected_historical_draft_counts']:raise ValueError(f'Draft evaluation counts differ from graph proof: {counts}')
    if any(sorted(set(kept[kept.split==s].label))!=PROOF['classes'] for s in ('train','val','test')):raise ValueError('Draft lost taxon support')
    save_csv('draft_candidate_group_manifest.csv.gz',manifest,list(manifest[0]))
    class_rows=[]
    for (split,label),g in out.groupby(['split','label'],sort=True):
        class_rows.append({'split':split,'label':label,'original':len(g),'phase3c_retained':int(g.phase3c_retained.sum()),
                           'historical_draft_keep':int(g.historical_proposal_keep.sum()),'extra_quarantine_vs_phase3c':int((g.phase3c_retained & ~g.historical_proposal_keep).sum())})
    save_csv('draft_class_counts.csv',class_rows,list(class_rows[0]))
    tiers=[]
    for name in TIER_ORDER:
        pr=[r for r in scored if r['similarity_tier']==name]
        tiers.append({'tier':name,'pairs':len(pr),'cross_retained_splits':sum(r['cross_retained_splits'] for r in pr),
                      'different_labels':sum(r['different_label'] for r in pr),
                      'cross_retained_different_labels':sum(r['cross_retained_splits'] and r['different_label'] for r in pr),
                      'unique_candidate_images':len({i for r in pr for i in (r['a_index'],r['b_index'])})})
    save_csv('similarity_tier_counts.csv',tiers,list(tiers[0]))
    report={'status':'TRIAGE_COMPLETE_REVIEW_REQUIRED','all_original_rows':len(rows),'candidate_endpoint_images_verified':len(endpoints),
            'candidate_pairs_scored':len(scored),'tier_counts':tiers,'contact_sample_pairs':contact_n,
            'unreviewed_nonexact_pairs':sum(not r['exact_pixel'] for r in scored),'manual_review_queue_size':min(REVIEW_QUEUE_SIZE,sum(not r['exact_pixel'] for r in scored)),
            'all_candidate_linked_components':sum(len(g)>1 for g in groups.values()),'exact_or_very_high_linked_components':sum(len(g)>1 for g in strong.values()),
            'historical_draft_counts':counts,'historical_draft_min_class_support':{k:int(v) for k,v in kept.groupby(['split','label']).size().groupby('split').min().items()},
            'extra_quarantine_vs_phase3c':{k:int(v) for k,v in out[out.phase3c_retained & ~out.historical_proposal_keep].groupby('split').size().items()},
            'draft_retained_all_candidate_groups_cross_split':0,'draft_train_unchanged':True,'draft_approved':False,
            'source_phase4a_summary_sha256':PROOF['source_phase4a_summary_sha256'],'subset_sha256':PROOF['expected_subset_digest'],
            'similarity_thresholds':{'very_high':'both hash distances <=4, SSIM >=.98 and RGB MAE <=.02','high':'both hash distances <=4, SSIM >=.93 and RGB MAE <=.05'},
            'thresholds_validated':False,'training_performed':False,'test_classification_performed':False,'input_files_modified':False,'elapsed_read_and_score_seconds':scoring_seconds,
            'limitations':['Only candidate endpoint images reverified; same other input bytes assumed from Phase4A',
                           'Aligned scores are not robust to crop/translation/rotation; low scores do not disprove duplicates',
                           'Nonexact tiers are heuristic/unreviewed; connected components may over-group',
                           'Historical draft is conservative sensitivity analysis, not approved split or external independent benchmark',
                           'Train-only conflicts and raw/cross-dataset provenance unresolved']}
    save_json('triage_summary.json',report)
    print(json.dumps(report,indent=2));print(pd.DataFrame(tiers).to_string(index=False))
except Exception as e:blocked('historical_draft_grouping',e)
""")
md("""
## 6. Send the output ZIP

Required: triage_summary.json, subset_verification.json, preflight.json, similarity_tier_counts.csv, pair_similarity_scores.csv.gz, draft_candidate_group_manifest.csv.gz, draft_class_counts.csv, manual_review_queue.csv, all_nonexact_review_candidates.csv.gz, verified_candidate_images.csv.gz, and contact sheets/index if created. Review decision options: confirmed_same_source, distinct_image, uncertain; leave blank if not reviewed and document evidence/reviewer. Taxon label conflicts are separate from source similarity and require qualified adjudication. A high score is not permission to relabel or delete. Stop before training.
""")
for i,cell in enumerate(cells):
 if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell{i}','exec')
 cell['id']=f'phase4a2-{i:02d}'
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
out=root/'LightPestFormer_Phase4A2_Duplicate_Triage.ipynb'
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
assert out.stat().st_size<800000
print(out,out.stat().st_size,'bytes',len(cells),'cells; exact graph proof:',proof['expected_historical_draft_counts'])
