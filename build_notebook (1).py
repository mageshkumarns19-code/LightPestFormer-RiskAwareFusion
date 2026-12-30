from pathlib import Path
import json
p=Path(__file__).resolve().parent
policy=json.loads((p/'phase4b2_policy_summary.json').read_text());sample=json.loads((p/'review_sample.json').read_text())
cells=[]
def cell(s,kind='code'):
 c={'cell_type':kind,'metadata':{},'source':s.strip().splitlines(keepends=True)}
 if kind=='code':c.update(execution_count=None,outputs=[])
 cells.append(c)
cell('''# LightPestFormer — Phase 4B.2: Cross-dataset duplicate triage and benchmark policy
**Development-only visual review; no training, test-image read, test inference, deletion or relabeling.** Phase 4B.1 completed 119,332 candidate pairs. We independently recomputed every saved pair's distances and equality flags and the external connected components offline. The embedded policy summary applies a conservative provisional joint grouping, with within-dataset taxonomy checks and separately trained classifiers. It does not claim source independence. The full proposal is separately preserved, not required for this run.

## Kaggle setup
1. Create private notebook **LightPestFormer_Phase4B2_Duplicate_Triage**; import this notebook.
2. Attach the same previously audited **insect204-preprocessed**, **IP102-Dataset** (Ratul Mahjabin), and **agropest12** versions. No checkpoint, previous result ZIP, or cache dataset needs attaching.
3. Accelerator **None (CPU)**; Internet **Off**; Save & Run All (Commit). Leave the first code cell unchanged. Only 130 sampled development pairs are loaded. Their original audited SHA-256 and decoded pixel hashes must match before making visual sheets; runtime depends on storage.
4. Download the output ZIP and send for review. The aligned SSIM/MAE values are supporting evidence; no threshold is treated as confirmed duplicates. Manual decisions must distinguish same photograph, transformed/cropped same photograph, different photograph, and uncertain. Since selection is stratified and excludes all components containing any source's original test, it is not an estimate for all candidate pairs or test images.

## Proposed evaluation policy (not approved)
Train new task-specific models separately on INSECT204 and IP102; never transfer an INSECT204 task-trained checkpoint into IP102 experiments. Both sets have extensive overlap and cannot establish independent external replication. All combined candidate groups are treated conservatively, only within-dataset labels compared, and all candidate detector-source-linked components excluded from active roles. Preserve original test membership and the prior INSECT204 quarantines. Original test-linked components must not enter development. The INSECT204 test remains historical; the IP102 candidate subset is not independent and not yet approved. Confirm actual detector training source, native data provenance, prior usage and licensing before model experiments. No final test is used during tuning.
''','markdown')
cell('''from pathlib import Path
OUT=Path('/kaggle/working/phase4b2')
ROOTS={
 'INSECT204':Path('/kaggle/input/datasets/mageshkumarnagappan/insect204-preprocessed/INSECT204/INSECT204-A Novel Large-Scale Benchmark Dataset fo/INSECT204'),
 'IP102':Path('/kaggle/input/datasets/rtlmhjbn/ip02-dataset'),
 'AgroPest12':Path('/kaggle/input/datasets/mageshkumarnagappan/agropest12/AgroPest-12')
}
OUT.mkdir(parents=True,exist_ok=True)
if any(OUT.iterdir()):raise RuntimeError('Use a fresh commit/session with an empty output directory')
''')
cell('import json\nPOLICY=json.loads('+repr(json.dumps(policy,ensure_ascii=False,separators=(',',':')))+')\nSAMPLES=json.loads('+repr(json.dumps(sample,ensure_ascii=False,separators=(',',':')))+')\nprint("Predeclared sample:",len(SAMPLES),"pairs")')
cell((p/'review_run.py').read_text())
cell('''## Return outputs
Send the entire output ZIP containing phase4b2_review_summary.json, phase4b2_policy_summary.json, sample_review_metrics_and_template.csv, and all review_contact_sheet files. No training or source split changes yet.''','markdown')
n={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':4}
out=p/'LightPestFormer_Phase4B2_Duplicate_Triage.ipynb'
for i,c in enumerate(cells):
 if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
out.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n');print(out,out.stat().st_size)
