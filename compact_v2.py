from pathlib import Path
import json,zipfile,io,csv,hashlib,base64,struct
from textwrap import dedent
root=Path(__file__).parent
orig=root/'LightPestFormer_Phase3E_Recognition_Gain_Pilot.ipynb'
nb=json.loads(orig.read_text())
source=lambda i:''.join(nb['cells'][i]['source'])
def put(i,s):nb['cells'][i]['source']=s.splitlines(True)
z=zipfile.ZipFile(root.parent/'upload'/'LightPestFormer — Phase 3C Exact-duplicate-Results.zip')
raw=z.read('phase3c/insect204_val_exact_filtered.csv')
rows=list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
assert len(rows)==15577
h=lambda b:hashlib.sha256(b).hexdigest()
# Extract evidence from the previously delivered notebook without executing any model code.
proof={'json':json};exec(source(3).split('MANIFEST_B64 = (')[0],proof);proof=proof['PROOF']
assert h(raw)==proof['filtered_val_manifest_sha256']
record=struct.Struct('<H32s')
pairs=b''.join(record.pack(int(r['line']),bytes.fromhex(r['sha256'])) for r in rows)
assert len(pairs)==len(rows)*record.size
prefix=rows[0]['filepath'][:-len(rows[0]['relative_image'])]
assert all(r['filepath']==prefix+r['relative_image'] for r in rows)
proof['packed_records_sha256']=h(pairs)
proof['historical_manifest_root']=prefix.rstrip('/')
proof['packed_records_format']='little-endian uint16 source line + 32 raw SHA256 bytes'
b64=base64.b64encode(pairs).decode()
put(3,'import base64, io, ntpath, struct\nPROOF=json.loads('+repr(json.dumps(proof,ensure_ascii=False,separators=(',',':')))+')\nMODEL_SOURCE_SHA256=PROOF["model_source_sha256"]\n# A compact 34-byte record per retained validation row. No omitted hashes.\nPACKED_B64 = (\n'+'\n'.join('    '+repr(b64[i:i+1024]) for i in range(0,len(b64),1024))+'\n)\nPACKED_ROWS=base64.b64decode(PACKED_B64,validate=True)\ndel PACKED_B64\nif hashlib.sha256(PACKED_ROWS).hexdigest()!=PROOF["packed_records_sha256"] or len(PACKED_ROWS)!=34*PROOF["validation_count"]:\n    raise ValueError("Compact manifest record integrity failure")\nprint("Embedded retained validation row hashes:",PROOF["validation_count"])')
reconstruct=dedent('''
def reconstruct_manifest(val_original):
    # Reconstruct the exact Phase 3C CSV bytes using the original CSV (already hash-verified)
    # and the compact retained-row line/hash records. No new split or inferred exclusions.
    fields=['filepath','label','split','line','relative_image','sha256','csv_path']
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=fields,lineterminator='\\r\\n')
    writer.writeheader()
    last=0
    for line,digest in struct.iter_unpack('<H32s',PACKED_ROWS):
        if line<=last:raise ValueError('Compact validation row order or uniqueness changed')
        last=line
        if line not in val_original:raise ValueError(f'Missing source row {line}')
        cv=val_original[line]
        label=(cv['label'] or '').strip()
        historical=(cv['filepath'] or '').strip()
        name=ntpath.basename(historical)
        if not label or not name or ntpath.basename(ntpath.dirname(historical))!=label:
            raise ValueError(f'Invalid audited source path: {line}')
        relative=label+'/'+name
        writer.writerow({'filepath':PROOF['historical_manifest_root']+'/'+relative,
                         'label':label,'split':'val','line':line,'relative_image':relative,
                         'sha256':digest.hex(),'csv_path':historical})
    rebuilt=out.getvalue().encode('utf-8')
    if hashlib.sha256(rebuilt).hexdigest()!=PROOF['filtered_val_manifest_sha256']:
        raise ValueError('Reconstructed validation manifest is not byte-identical to Phase 3C')
    return rebuilt
''').lstrip()
s=source(5)
assert 'MANIFEST_BYTES.decode' in s
s=reconstruct+'\n'+s.replace("filtered=list(csv.DictReader(io.StringIO(MANIFEST_BYTES.decode('utf-8-sig'))))","manifest_bytes=reconstruct_manifest(val_original)\n    filtered=list(csv.DictReader(io.StringIO(manifest_bytes.decode('utf-8-sig'))))").replace("'filtered_validation_sha256':PROOF['filtered_val_manifest_sha256'],'source_csv_hashes':original,","'filtered_validation_sha256':PROOF['filtered_val_manifest_sha256'],'reconstructed_manifest_byte_identical':True,'source_csv_hashes':original,")
put(5,s)
s=source(0).replace('LightPestFormer — Phase 3E: Recognition-gain pilot','LightPestFormer — Phase 3E: Recognition-gain pilot (V2 — compact source)').replace('LightPestFormer_Phase3E_Recognition_Gain_Pilot**','LightPestFormer_Phase3E_Recognition_Gain_Pilot_V2**').replace('The exact verified 15,577-row validation CSV is embedded.','The verified 15,577 retained source-row IDs and all image hashes are embedded compactly. The exact Phase 3C CSV is reconstructed from the verified original validation CSV and checked byte-for-byte by its SHA-256 before inference.').replace('### Kaggle instructions','### Kaggle instructions\nThis V2 resolves Kaggle’s reported 1 MB source limit. The analysis protocol and all checkpoint/image fingerprints remain unchanged.')
put(0,s)
put(2,dedent('''
## 2. Embedded compact verified evidence

The 15,577 original validation row numbers and all 15,577 full SHA-256 image hashes are encoded as compact binary records. The original source CSV fingerprint, exact Phase 3C filtered CSV fingerprint, class mapping, 32 prior smoke images and Phase 3D binary checkpoint fingerprints are preserved. The next cell reconstructs the original filtered CSV byte-for-byte from the audited original source CSV and checks its original SHA-256. No model or evaluation protocol has changed. No extra dataset attachment needed. Do not modify the evidence.
''').strip())
# Validate exact reconstruction against real Phase 3C historical rows.
ns={'json':json,'hashlib':hashlib,'csv':csv}
exec(source(3),ns)
exec(reconstruct,ns)
historical={int(r['line']):{'label':r['label'],'filepath':r['csv_path']} for r in rows}
assert ns['reconstruct_manifest'](historical)==raw
# Verify tampering is blocked.
changed={**historical}
line=int(rows[10]['line']);changed[line]={**changed[line],'filepath':changed[line]['filepath']+'x'}
try:ns['reconstruct_manifest'](changed)
except ValueError:pass
else:raise AssertionError('Tamper was not blocked')
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    c['id']=f'phase3e-v2-{i:02d}'
out=root/'LightPestFormer_Phase3E_Recognition_Gain_Pilot_V2.ipynb'
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
size=out.stat().st_size
source_size=sum(len(source(i).encode()) for i in range(len(nb['cells'])))
assert size<850000 and source_size<850000
print('PASS: exact Phase 3C manifest reconstructed and tampering blocked; original SHA-256',h(raw))
print('PASS: all code cells compile; notebook file:',size,'bytes; cell source:',source_size,'bytes')
