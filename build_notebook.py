from pathlib import Path
import json,zipfile
p=Path(__file__).resolve().parent
meta=json.loads((p/'cache_proof.json').read_text())
z=zipfile.ZipFile(p.parent/'upload/LightPestFormer_Phase4B_GroupControlled_V2-Results.zip')
ip=json.loads(z.read('phase4b/independent_benchmark_readiness.json'))['ip102']
cells=[]
def cell(s,kind='code'):
 c={'cell_type':kind,'metadata':{},'source':s.strip().splitlines(keepends=True)}
 if kind=='code':c.update(execution_count=None,outputs=[])
 cells.append(c)
cell('''# LightPestFormer — Phase 4B.1: IP102 benchmark integrity and overlap screen

**Integrity only; no training, model inference, test predictions, or changes to source splits.** Phase 4B V2 verified all 94,381 active INSECT204 image bytes. This independent run reuses a pinned reference cache of all 104,632 prior INSECT204 fingerprints and group assignments, including quarantined rows. It does not reread INSECT204.

## Kaggle setup
1. Create a private Kaggle dataset named **lpf-phase4b1-cache**. Upload the provided **Phase4B1_INSECT204_Overlap_Reference.zip** (or extract and upload its CSV and JSON). Keep it private. The notebook verifies the reference CSV SHA-256. The archive contains fingerprints and manifest metadata only, not images or checkpoints.
2. Create a private notebook named **LightPestFormer_Phase4B1_IP102_Overlap_Audit** and import this notebook. Attach **IP102-Dataset** (the same Ratul Mahjabin copy used in Phase 4B V2) and **lpf-phase4b1-cache**. Also attach your existing **agropest12** dataset if available, to screen the candidate detector source. Do not substitute lpf-ablation-ckpts or lpf-e2e-files. The preprocessed INSECT204 images need not be attached.
3. Accelerator **None (CPU)**; Internet **Off**. Leave configuration defaults unless a mount name differs. Use Save & Run All (Commit). This hashes 75,222 IP102 images plus any attached AgroPest-12 images; runtime depends on storage and image sizes. Prints progress. No GPU or pretrained models needed.
4. Download the new output ZIP and return it for review. If the run reports BLOCKED or a partial screen, send the outputs, not a modified test split.

## Scope
- IP102 list byte hashes must match Phase 4B V2 and official-style counts/class ID coverage. Index images once, resolve exact paths or unique suffix/basename; missing and ambiguous paths are reported instead of guessed or replaced. Class-list semantics, exact release identity and usage permission require author review.
- Fingerprint encoded bytes, decoded RGB (dimension prefix), direct full-image dHash/pHash, and a deterministic center-square 224x224 LANCZOS view. Compare full/full and centered/centered, and both views against historical prepared INSECT204 hashes. This center view is an additional approximation, **not a claim to reproduce the original preprocessing**. Constant images are flagged.
- Screen Hamming radius 4 for each of four 64-bit hash comparisons if the predeclared budget permits; exact byte, native pixel, and center-view pixel equality are also checked. Cross-dataset and within-IP102/AgroPest comparisons; previously audited INSECT204-only comparisons are not repeated. Include previously known INSECT204 candidate groups in component flags. Partial scans are expressly not a clearance.
- Test image bytes are read solely for integrity and deduplication; no test class prediction or visual inspection. No automatic deletion, filtering, relabeling or test-set selection. Source duplicates may remain undetected (e.g., substantially different crops/rotations). Candidate chains can over-group; hash similarity alone does not establish same specimen.
- AgroPest-12 folder and label-path inventory do not verify actual detector training history or detection annotation correctness. Source version, usage terms, native-resolution INSECT204 availability, and detector training provenance remain separate gates. Independent evaluation and training remain unapproved.
''','markdown')
cell('''from pathlib import Path
import json, os, sys, time, collections, csv, gzip, io, hashlib
import numpy as np
import scipy
import PIL

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working/phase4b1')
IP102_ROOT = Path('/kaggle/input/datasets/rtlmhjbn/ip02-dataset')
IP102_SPLIT_DIR = '' # blank: use IP102_ROOT containing the previously verified split lists
CACHE_PATH = '' # blank: discover lpf-phase4b1-cache; accepts directory, reference ZIP or CSV
AGROPEST_ROOT = '' # blank: discover attached agropest12
WORKERS = 4
MAX_MATRIX_CHECKS = 750_000_000
MAX_CANDIDATE_PAIRS = 500_000
OUT.mkdir(parents=True, exist_ok=True)
if any(OUT.iterdir()): raise RuntimeError('Use a fresh Kaggle commit/session; output folder must be empty.')
def save_json(name, data):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(OUT/name)
def save_rows(name, rows, fields=None):
    if fields is None:
        fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=OUT/(name+'.tmp')
    opener=gzip.open if name.endswith('.gz') else open
    with opener(tmp,'wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)
save_json('phase4b1_summary.json',{'status':'STARTED','training_performed':False,'test_classification_performed':False})
''')
cell('REFERENCE_PROOF = '+repr(meta)+'\nIP102_LIST_HASHES = '+repr(ip['split_list_sha256'])+'\nIP102_COUNTS = '+repr(ip['split_counts']))
cell((p/'audit_helpers.py').read_text())
cell('''## Run the read-only audit
The path resolution and class-list report are saved before the longer hashing step. Missing/ambiguous paths, bad decode, changed reference evidence, or exhausted budgets are explicit blockers. A complete candidate screen still requires review.
''','markdown')
cell((p/'run_audit.py').read_text())
cell('''## Return results for review
Download the output ZIP. Include all files in the phase4b1 output directory. The key reports are phase4b1_summary.json, reference_verification.json, ip102_path_report.json, agropest_inventory.json, external_fingerprint_report.json, and overlap_screen_summary.json; also send the manifests, fingerprints, pairs and components if generated. A blocked or incomplete audit is still useful; do not treat it as benchmark approval. No experiments or source splits should be changed on the basis of this screen alone.
''','markdown')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':4}
out=p/'LightPestFormer_Phase4B1_IP102_Overlap_Audit.ipynb'
for i,c in enumerate(cells):
 if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(out,out.stat().st_size)
