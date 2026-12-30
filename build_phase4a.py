from pathlib import Path
from textwrap import dedent
import json,io,zipfile,csv,hashlib
root=Path(__file__).parent
z=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer — Phase 3C Exact-duplicate-Results.zip')
corr=json.loads(z.read('phase3c/correction_summary.json'))
exc=list(csv.DictReader(io.StringIO(z.read('phase3c/evaluation_exclusions.csv').decode('utf8'))))
classes=json.loads(z.read('phase3c/classes_sorted.json'))
assert corr['status']=='PASS' and len(exc)==62
proof={'phase3c_summary_sha256':hashlib.sha256(z.read('phase3c/correction_summary.json')).hexdigest(),
       'original_manifest_sha256':corr['verified_original_manifest_sha256'],'ordered_image_byte_digest':corr['verified_ordered_image_byte_digest'],
       'original_counts':corr['original_counts'],'filtered_evaluation_counts':corr['filtered_evaluation_counts'],
       'classes':classes,'exclusions':[{'split':r['split'],'line':int(r['line']),'label':r['label'],'relative_image':r['relative_image'],'sha256':r['sha256'],'pixel_sha256':r['pixel_sha256']} for r in exc]}
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':dedent(s).strip().splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':dedent(s).strip().splitlines(True)})
md("""
# LightPestFormer — Phase 4A: Near-duplicate and provenance screening

**CPU only. No checkpoint loading, no training, no classification inference.** This notebook scans all 104,632 original INSECT204 prepared images and compares perceptual fingerprints across and within all original partitions. It is an integrity audit, not an evaluation. Old test images are read only to compute integrity fingerprints; no test classification or method selection. The old test is historical, not independent. Preserve all original files and splits.

### Kaggle steps
1. Create a new **private** notebook named `LightPestFormer_Phase4A_NearDuplicate_Audit`. Import this notebook.
2. Attach the exact same `insect204-preprocessed` dataset version as Phase 3C/3E. Other datasets/checkpoints are unnecessary; attach other resources only if already available and you want them listed in the inventory.
3. Accelerator **None (CPU)**, Internet **Off**. Leave the default code configuration unchanged. Save & Run All (Commit). Reading all image bytes will take time.
4. Download the output ZIP and share it, especially `near_duplicate_summary.json`, `candidate_pairs.csv.gz`, `candidate_components.csv.gz`, `manual_review_queue.csv` and `image_fingerprints.csv.gz`.

### Scope and interpretation
- Require the three original CSV SHA-256 hashes and all ordered split image byte digests to match Phase 3C. Known exact-duplicate exclusions (29 validation, 33 test) are annotations only; all original rows are screened to detect transitive overlap.
- Compute 64-bit horizontal difference hash (dHash) and DCT perceptual hash (pHash; 63 informative AC bits, DC bit fixed). Use an inclusive Hamming distance <= 4 on **either** hash. This radius is a conservative engineering choice for candidate generation, not a validated duplicate decision threshold.
- Enumerate all hash-neighbor pairs under that rule using five disjoint bit blocks. A distance of at most four guarantees at least one shared block. Compare within and across splits and classes. Budgets protect the session: if exceeded, report INCOMPLETE with explicit reason and partial candidates, not a clean result.
- Exact decoded RGB pixel-equal pairs are established exact duplicates; other pairs are **unreviewed near-duplicate candidates**, not automatically duplicates. Connected components are candidate-linked groups, not true specimen groups; chains can link distinct images. No automatic deleting, relabeling, split change or training.
- A narrow hash screen may miss rotations, crops, large background changes, source duplicates, and cross-dataset overlaps. The prepared 224x224 images cannot establish raw-image independence. A complete hash screen is only the first gate. Later work needs visual review, stronger embedding-based retrieval, raw source/provenance checks, and a new group-controlled evaluation design.
""")
code("""
from pathlib import Path
import os, sys, csv, json, gzip, ntpath, hashlib, collections, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import scipy

DATA_ROOT=Path('/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed')
CSV_ROOT=DATA_ROOT/'INSECT204'
IMAGE_TREE=CSV_ROOT/'INSECT204-A Novel Large-Scale Benchmark Dataset fo'/'INSECT204'
OUT=Path('/kaggle/working/phase4a')
WORKERS=4
MAX_MATRIX_CHECKS=250_000_000
MAX_CANDIDATE_PAIRS=250_000
REVIEW_QUEUE_COUNT=250
CONTACT_SHEET_COUNT=24
OUT.mkdir(parents=True,exist_ok=True)
if any(OUT.iterdir()):raise RuntimeError('Use a fresh commit/session; archive prior Phase 4A output separately.')
def save_json(name,obj):
    tmp=OUT/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf8');tmp.replace(OUT/name)
def save_csv(name,rows,fields):
    tmp=OUT/(name+'.tmp')
    opener=gzip.open if name.endswith('.gz') else open
    with opener(tmp,'wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)
def stopped(stage,e):
    save_json('near_duplicate_summary.json',{'status':'BLOCKED','stage':stage,'error_type':type(e).__name__,'error':str(e),'test_classification_performed':False,'training_performed':False})
    raise e
save_json('near_duplicate_summary.json',{'status':'STARTED','test_classification_performed':False,'training_performed':False})
""")
md("## 2. Verified Phase 3C provenance (do not edit)")
code('PROOF=json.loads('+repr(json.dumps(proof,ensure_ascii=False,separators=(',',':')))+')\nprint("Expected original data:",PROOF["original_counts"],"; exact exclusions:",len(PROOF["exclusions"]))')
code((root/'near_duplicate_helpers.py').read_text())
md("## 3. Verify original source rows, filenames, label mapping and inventory")
code("""
def load_all_rows():
    rows=[]; csv_hashes={}; seen_paths=set()
    drop={(r['split'],r['line']):r for r in PROOF['exclusions']}
    matched=set()
    for split,expected in PROOF['original_counts'].items():
        p=CSV_ROOT/f'insect204_{split}.csv';got=hashlib.sha256(p.read_bytes()).hexdigest();csv_hashes[split]=got
        if got!=PROOF['original_manifest_sha256'][split]:raise ValueError(f'{split} CSV fingerprint mismatch')
        start=len(rows)
        with p.open(encoding='utf-8-sig',newline='') as f:
            for line,r in enumerate(csv.DictReader(f),2):
                label=(r['label'] or '').strip();old=(r['filepath'] or '').strip()
                name=ntpath.basename(old)
                if not label or not name or ntpath.basename(ntpath.dirname(old))!=label or label in ('.','..') or name in ('.','..') or '/' in label or chr(92) in label:
                    raise ValueError(f'Invalid source row {split}:{line}')
                rel=label+'/'+name;fp=(IMAGE_TREE/rel).resolve()
                if not fp.is_relative_to(IMAGE_TREE.resolve()) or not fp.is_file() or fp in seen_paths:raise ValueError(f'Missing/duplicate/unsafe path: {rel}')
                seen_paths.add(fp);key=(split,line)
                if key in drop:
                    if drop[key]['label']!=label or drop[key]['relative_image']!=rel:raise ValueError('Phase3C exclusion row mismatch')
                    matched.add(key)
                rows.append({'index':len(rows),'split':split,'line':line,'label':label,'relative_image':rel,'filepath':str(fp),
                             'phase3c_retained':key not in drop})
        sub=rows[start:]
        if len(sub)!=expected or sorted(set(r['label'] for r in sub))!=PROOF['classes']:raise ValueError(f'Unexpected count or classes in {split}')
    if matched!=set(drop):raise ValueError('Not all known exclusions matched')
    return rows,csv_hashes
try:
    rows,csv_hashes=load_all_rows()
    mounts=[]
    base=Path('/kaggle/input')
    # List only shallow directories; no assumption that name equals content.
    for p in sorted(base.glob('*')) if base.is_dir() else []:
        mounts.append(str(p))
        if p.name in ('datasets','notebooks','models'):
            mounts.extend(str(x) for x in sorted(p.glob('*/*')) if x.is_dir())
    save_json('preflight.json',{'status':'PASS','phase3c_summary_sha256':PROOF['phase3c_summary_sha256'],'source_csv_hashes':csv_hashes,
              'rows':len(rows),'classes':len(PROOF['classes']),'mount_inventory_unverified':mounts,
              'runtime':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'Pillow':Image.__version__}})
    print('All original source rows:',len(rows))
except Exception as e:stopped('preflight',e)
""")
md("## 4. Read each image once and verify the same bytes as Phase 3C")
code("""
try:
    start=time.monotonic();digest={s:hashlib.sha256() for s in PROOF['original_counts']}
    drop={(r['split'],r['line']):r for r in PROOF['exclusions']}
    def compute(r):
        try:return image_fingerprints(Path(r['filepath']).read_bytes())
        except Exception as e:raise RuntimeError(f'{r["split"]}:{r["line"]} {r["relative_image"]}: {e}') from e
    # Chunk the executor map so queued work cannot consume excessive memory.
    for off in range(0,len(rows),2048):
        batch=rows[off:off+2048]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for r,(sha,pix,dh,ph) in zip(batch,ex.map(compute,batch)):
                r.update(sha256=sha,pixel_sha256=pix,dhash=f'{dh:016x}',phash=f'{ph:016x}')
                digest[r['split']].update((json.dumps([int(r['line']),r['label'],r['relative_image'],sha],ensure_ascii=False,separators=(',',':'))+chr(10)).encode())
                key=(r['split'],r['line'])
                if key in drop and (drop[key]['sha256']!=sha or drop[key]['pixel_sha256']!=pix):
                    raise ValueError('Known exact exclusion bytes/pixels changed')
        print(f'Fingerprinted {min(off+len(batch),len(rows)):,}/{len(rows):,}; elapsed {(time.monotonic()-start)/60:.1f} min',flush=True)
    actual={s:h.hexdigest() for s,h in digest.items()}
    if actual!=PROOF['ordered_image_byte_digest']:raise ValueError('Ordered image byte digests do not match prior audit; stop')
    fields=['index','split','line','label','relative_image','phase3c_retained','sha256','pixel_sha256','dhash','phash']
    save_csv('image_fingerprints.csv.gz',rows,fields)
    save_json('fingerprint_verification.json',{'status':'PASS','verified_images':len(rows),'ordered_image_byte_digest':actual,'elapsed_seconds':time.monotonic()-start,
              'historical_exact_exclusions':len(drop),'dhash':'LANCZOS grayscale 9x8, horizontal differences',
              'phash':'LANCZOS grayscale 32x32, orthonormal DCT-II top 8x8, median AC, DC bit zero'})
    print('All audited image byte digests matched.')
except Exception as e:stopped('fingerprinting',e)
""")
md("""
## 5. Enumerate candidate pairs and connected components

The Hamming search covers all hash close pairs if it finishes. It does not prove all actual near-duplicates are found. If the budgets are reached, the saved edges and candidate groups are partial; no automatic filtering is allowed.
""")
code("""
try:
    t0=time.monotonic()
    dh=np.array([int(r['dhash'],16) for r in rows],dtype=np.uint64)
    ph=np.array([int(r['phash'],16) for r in rows],dtype=np.uint64)
    edges=set();stats={'matrix_checks':0,'largest_bucket':0,'completed_bands':[]}
    complete,reason=screen_radius4(dh,edges,MAX_MATRIX_CHECKS,MAX_CANDIDATE_PAIRS,stats,'dhash')
    if complete:complete,reason=screen_radius4(ph,edges,MAX_MATRIX_CHECKS,MAX_CANDIDATE_PAIRS,stats,'phash')
    # Also verify the exact pixel groups are all represented in a complete hash screen.
    pix=collections.defaultdict(list)
    for i,r in enumerate(rows):pix[r['pixel_sha256']].append(i)
    exact_groups=[x for x in pix.values() if len(x)>1]
    exact_pair_count=sum(len(g)*(len(g)-1)//2 for g in exact_groups)
    if complete and any((a,b) not in edges for g in exact_groups for ix,a in enumerate(g) for b in g[ix+1:]):
        raise ValueError('Complete hash screen omitted a pixel-identical pair')
    pair_rows=[]
    for a,b in sorted(edges):
        A,B=rows[a],rows[b]
        dd=(int(dh[a])^int(dh[b])).bit_count();pp=(int(ph[a])^int(ph[b])).bit_count()
        if min(dd,pp)>4:raise ValueError('Pair outside declared radius')
        exact=A['pixel_sha256']==B['pixel_sha256']
        cross=A['split']!=B['split'];conflict=A['label']!=B['label']
        retained=bool(A['phase3c_retained'] and B['phase3c_retained'])
        pair_rows.append({'pair_id':f'{a}:{b}','a_index':a,'b_index':b,'a_split':A['split'],'b_split':B['split'],
            'a_label':A['label'],'b_label':B['label'],'a_relative_image':A['relative_image'],'b_relative_image':B['relative_image'],
            'dhash_distance':dd,'phash_distance':pp,'exact_pixel':exact,'cross_original_split':cross,'different_label':conflict,
            'both_phase3c_retained':retained,'cross_retained_splits':bool(cross and retained),
            'review_status':'EXACT_PIXEL_EQUAL' if exact else 'UNREVIEWED_CANDIDATE'})
    pair_fields=['pair_id','a_index','b_index','a_split','b_split','a_label','b_label','a_relative_image','b_relative_image','dhash_distance','phash_distance','exact_pixel','cross_original_split','different_label','both_phase3c_retained','cross_retained_splits','review_status']
    save_csv('candidate_pairs.csv.gz',pair_rows,pair_fields)
    groups=group_components(len(rows),edges)
    group_rows=[];cross_group_count=0;retained_cross_group_count=0;conflict_group_count=0
    for j,g in enumerate(groups,1):
        split_set=sorted(set(rows[i]['split'] for i in g));retained_split_set=sorted(set(rows[i]['split'] for i in g if rows[i]['phase3c_retained']))
        labels=sorted(set(rows[i]['label'] for i in g))
        cross_group_count+=len(split_set)>1;retained_cross_group_count+=len(retained_split_set)>1;conflict_group_count+=len(labels)>1
        for i in g:
            r=rows[i]
            group_rows.append({'candidate_component':j,'component_size':len(g),'component_splits':';'.join(split_set),
                'retained_splits':';'.join(retained_split_set),'component_label_count':len(labels),'index':i,'split':r['split'],
                'line':r['line'],'label':r['label'],'relative_image':r['relative_image'],'phase3c_retained':r['phase3c_retained']})
    save_csv('candidate_components.csv.gz',group_rows,['candidate_component','component_size','component_splits','retained_splits','component_label_count','index','split','line','label','relative_image','phase3c_retained'])
    candidates=[r for r in pair_rows if not r['exact_pixel']]
    # Review priority: retained cross-split first, then conflicting labels, then other cross-split pairs.
    review=sorted(candidates,key=lambda r:(not r['cross_retained_splits'],not r['different_label'],not r['cross_original_split'],
                   min(r['dhash_distance'],r['phash_distance']),r['dhash_distance']+r['phash_distance'],r['a_index'],r['b_index']))[:REVIEW_QUEUE_COUNT]
    save_csv('manual_review_queue.csv',[dict(r,decision='',reviewer='',notes='') for r in review],pair_fields+['decision','reviewer','notes'])
    full_status='SCREEN_COMPLETE_REVIEW_REQUIRED' if candidates else 'SCREEN_COMPLETE_NO_NEAR_CANDIDATES_AT_THRESHOLDS'
    summary={'status':full_status if complete else 'INCOMPLETE_BUDGET','screen_complete':complete,'budget_reason':reason,
             'phase3c_summary_sha256':PROOF['phase3c_summary_sha256'],'verified_images':len(rows),'original_counts':PROOF['original_counts'],
             'hash_radius':4,'hash_rule':'dhash <=4 OR phash <=4','comparison_stats':stats,
             'candidate_pairs':len(pair_rows),'known_exact_pixel_pairs_all':exact_pair_count,'nonexact_candidate_pairs':len(candidates),
             'nonexact_cross_original_split_pairs':sum(r['cross_original_split'] for r in candidates),
             'nonexact_cross_retained_split_pairs':sum(r['cross_retained_splits'] for r in candidates),
             'nonexact_different_label_pairs':sum(r['different_label'] for r in candidates),
             'candidate_components':len(groups),'largest_candidate_component':max(map(len,groups),default=0),
             'cross_original_split_components':cross_group_count,'cross_retained_split_components':retained_cross_group_count,
             'different_label_components':conflict_group_count,'manual_review_queue_size':len(review),'review_completed':False,
             'screen_elapsed_seconds':time.monotonic()-t0,'test_classification_performed':False,'training_performed':False,
             'split_modified':False,'limitations':['Hash thresholds are candidate generation only; false positives and false negatives possible',
                       'Candidate components are provisional, not verified specimen groups','Prepared images only; original source provenance and cross-dataset overlap unresolved',
                       'Incomplete search counts are lower bounds','No independence claim from this screen']}
    save_json('near_duplicate_summary.json',summary)
    print(json.dumps(summary,indent=2,default=str))
except Exception as e:stopped('candidate_search',e)
""")
md("## 6. Optional contact sheets for the first review-priority candidates")
code("""
# Illustrative sample, not a substitute for full manual review.
try:
    samples=review[:CONTACT_SHEET_COUNT]
    for off in range(0,len(samples),8):
        pp=samples[off:off+8]
        sheet=Image.new('RGB',(760,160*len(pp)),(255,255,255));draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(pp):
            y=j*160
            for x,key in [(0,'a_index'),(150,'b_index')]:
                with Image.open(rows[r[key]]['filepath']) as im:
                    im=im.convert('RGB');im.thumbnail((140,140));sheet.paste(im,(x+5,y+5))
            text=f"{r['pair_id']} | {r['a_split']} vs {r['b_split']}\\n{r['a_label']}\\n{r['b_label']}\\ndHash={r['dhash_distance']} pHash={r['phash_distance']}\\nRetained cross-split: {r['cross_retained_splits']}"
            draw.multiline_text((300,y+10),text,fill='black',spacing=4)
        sheet.save(OUT/f'review_contact_sheet_{off//8+1}.jpg',quality=90)
    print('Contact-sheet samples:',len(samples))
except Exception as e:
    save_json('contact_sheet_warning.json',{'error':str(e),'note':'Primary audit results remain available; review manually by relative path.'})
""")
md("""
## 7. Stop and review before training

Upload the output ZIP. The candidate list is not a deletion list. We will prioritize retained cross-split and label-conflict pairs, validate candidate edges with visual/source review, and form confirmed duplicate groups. Only then design and lock non-overlapping group-controlled splits. No final test inference or new training until that design is approved. Exact/near-duplicate screening cannot make an already inspected historical test set independent.
""")
for i,c in enumerate(cells):
 if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
 c['id']=f'phase4a-{i:02d}'
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
out=root/'LightPestFormer_Phase4A_NearDuplicate_Audit.ipynb';out.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(out,out.stat().st_size,len(cells),'cells')
