from pathlib import Path
import csv, io, gzip, zipfile, hashlib, json, collections
root=Path(__file__).resolve().parent.parent
a=zipfile.ZipFile(root/'upload/LightPestFormer_Phase4A_NearDuplicate_Audit-Results.zip')
b=zipfile.ZipFile(root/'upload/LightPestFormer_Phase4B_GroupControlled_V2-Results.zip')
proof=json.loads(b.read('phase4b/allocation_proof.json'))
integrity=json.loads(b.read('phase4b/image_integrity.json'))
fp_bytes=a.read('phase4a/image_fingerprints.csv.gz')
assert hashlib.sha256(fp_bytes).hexdigest()==proof['source_phase4a_fingerprints_gz_sha256']
assert integrity['status']=='PASS_FULL_ACTIVE_BYTES' and integrity['full_active_role_bytes_reverified']
assert integrity['actual_full_role_byte_digests']==proof['active_role_expected_byte_digests']
def readgz(data):return list(csv.DictReader(io.StringIO(gzip.decompress(data).decode())))
fp=readgz(fp_bytes); groups=readgz(b.read('phase4b/group_controlled_manifest.csv.gz'))
assert len(fp)==len(groups)==104632
fields=['index','split','line','label','relative_image','sha256','pixel_sha256','dhash','phash','candidate_group_id','new_role']
buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');w.writeheader()
dig={x:hashlib.sha256() for x in proof['active_role_expected_byte_digests']}
for i,(f,g) in enumerate(zip(fp,groups)):
 assert all(f[k]==g[k] for k in ['index','split','line','label','relative_image','phase3c_retained'])
 assert int(f['index'])==i
 r={k:(f[k] if k in f else g[k]) for k in fields};w.writerow(r)
 if r['new_role'] in dig:
  dig[r['new_role']].update((json.dumps([i,r['relative_image'],r['sha256']],ensure_ascii=False,separators=(',',':'))+'\n').encode())
assert {k:v.hexdigest() for k,v in dig.items()}==integrity['actual_full_role_byte_digests']
data=buf.getvalue().encode(); sha=hashlib.sha256(data).hexdigest()
p=root/'phase4b1/Phase4B1_INSECT204_Overlap_Reference.zip'
meta={'cache_csv_sha256':sha,'rows':len(fp),'source_fingerprint_gz_sha256':proof['source_phase4a_fingerprints_gz_sha256'],'allocation_sha256':proof['allocation_sha256'],'active_role_full_byte_digests':integrity['actual_full_role_byte_digests'],'role_counts':proof['validation']['counts'],'source_phase4b_v2_zip_sha256':hashlib.sha256((root/'upload/LightPestFormer_Phase4B_GroupControlled_V2-Results.zip').read_bytes()).hexdigest(),'limitations':'Fingerprints from prepared 224x224 images, including quarantined historical rows. No images or weights supplied. Does not establish native-source independence.'}
with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('insect204_overlap_reference.csv',data);z.writestr('reference_provenance.json',json.dumps(meta,indent=2))
 assert z.testzip() is None
(root/'phase4b1/cache_proof.json').write_text(json.dumps(meta,indent=2))
print(p,p.stat().st_size,sha)
