# Reproduction workflow
## A. Immediately runnable: tables and figures
Use the commands in README. Raw reported tables are preserved separately from derived-rate tables. Rates are fractions unless headings explicitly say pp or pct; undefined blanks are not zero. Paired intervals are descriptive with shared group resampling and prior design exposure, not independent confirmatory inference. No training is performed by the scripts.

## B. Kaggle reruns: authorized data required
Use private notebooks. Read each notebook's introductory setup; preserve its exact data/version, hashes, group assignment and gate settings. Approval flags have been reset to False for safety; set them True only when you have permission and the actual prior approvals. Do not bypass failed integrity checks. Original datasets and checkpoint files are NOT bundled.
1. Phase 3 and 4A–4C: integrity, duplicate and overlap screens; use the successful prior output manifests. The 4C V3 manifests are reconstruction artifacts, not public datasets.
2. Phase 4D: training pilot. Phase 4E (EfficientNet-B2 seed 42), 4E1 (123, 2026) and 4F (ResNet-50 seeds 42, 123, 2026): fixed 30 epochs on same development allocation. Preserve each run's training/validation report and exact checkpoint. Start with GPU T4 x2 and pinned pretrained weights as notebook instructions specify. Use resume only with same run and matched hash.
3. Phase 4G: historical provenance audit; use reviewed source evidence, do not infer from failed audits. Phase 4G2 V2: conditional exploratory pilot on exact reviewed original detector and classifier. It is NOT authenticated historical provenance. Use original AgroPest12 V1, original notebookf7eed8f973 output, INSECT204, Phase 4C V3 and Phase 4E seed42 output.
4. Phase 4H1 (seed42), 4H2 (five additional runs): reuse exact geometry, each classifier's own checkpoint, Phase 4C V3 and successful Phase 4G2 V2. Keep independent output configurations and all outcomes. 
5. Phase 4H3: external-evidence edition. Obtain the five exact original phase4h2_*_reports.zip archives (one includes the seed42 reference) from authorized storage. Compute a gzip projection of router_tune rows in the original pinned INSECT204 manifest, in original order with columns row_id,combined_group_id,label; code below. Place those six files in PRIVATE_EVIDENCE_ROOT; the notebook verifies pins and does not permit missing or changed inputs. No published prediction caches.
6. Phase 4I: fixed refinement, CPU; use original successful Phase 4G2 V2 and all five Phase 4H2 full outputs including private probability/prediction caches. Do not set freeze approval. Results failed the predeclared practical screen.
7. Phase 5–6: one master notebook, first CPU audit, then six independent GPU jobs in configs/run_matrix.csv. IP102 original source + Phase 4C V3, first run effnetb2_seed42 uses verified original detector output and produces geometry; later five use its exact geometry cache (private dataset lpf-phase56-seed42-cache) with SHA-256 ff497e1add316a82500059072e161c84eff0ef643fa97365f9b16d29cb9fc762, not weights from other training runs. Use MODE='aggregate' only with six complete original reports. Do not access historical/provisional test images.
8. Phase 7–8 manuscript interpretation: results, limitations, figures and reproducibility record; no additional test training phase.

### Reconstruct H3 projection privately
From the authorized Phase 4C output, use the EXACT original manifest bytes and verify decoded CSV SHA-256 846454d437d505313c3c7b165b672aa375f5be61d40404b5decea04577fccb25:
```python
import gzip, csv, io, hashlib
from pathlib import Path
raw = gzip.decompress(Path("insect204_provisional_manifest.csv.gz").read_bytes())
assert hashlib.sha256(raw).hexdigest() == "846454d437d505313c3c7b165b672aa375f5be61d40404b5decea04577fccb25"
rows = [r for r in csv.DictReader(io.StringIO(raw.decode())) if r["proposed_role"]=="router_tune"]
assert len(rows)==7946
stream=io.StringIO(newline="")
w=csv.DictWriter(stream,fieldnames=["row_id","combined_group_id","label"],extrasaction="ignore",lineterminator="
")
w.writeheader(); w.writerows(rows)
Path("router_tune_projection.csv.gz").write_bytes(gzip.compress(stream.getvalue().encode(),mtime=0))
```
Use the original runtime if gzip bytes differ. Verify notebook hash; never change it to force a pass.

Historical builder modules in protocols/ refer to the original private workspace layout and archives. They are not standalone public build scripts; the already generated notebook files are the intended entry points. Some older audit drafts are superseded (not every private draft was recoverable). Training runtime and package requirements are recorded in notebook pins and source-reported runtime/recipe JSONs. CPU reporting requirements are separately pinned. Full rerun has not been executed as part of this packaging operation.
