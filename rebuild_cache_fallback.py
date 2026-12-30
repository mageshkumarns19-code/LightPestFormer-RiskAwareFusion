# Rebuild the original reference from already downloaded earlier result archives.
# Exact canonical output SHA256 remains the same. No image re-hashing is needed.
_original_resolve_cache = resolve_cache
def _prior_payload(mounts,override,member):
    roots=[Path(override)] if override else [p for p in mounts if 'phase4b1' in p.name.lower() or 'phase4a' in p.name.lower() or 'phase4b' in p.name.lower()]
    target=PurePosixPath(member).name
    payloads=[]
    for root in roots:
        files=[root] if root.is_file() else [f for f in root.rglob('*') if f.is_file() and (f.name in {target,target.removesuffix('.gz')} or f.suffix.lower()=='.zip')]
        for f in files:
            if f.name in {target,target.removesuffix('.gz')}:
                data=f.read_bytes()
                if target.endswith('.gz') and f.name!=target:data=gzip.compress(data)
                payloads.append((str(f),data))
            elif f.suffix.lower()=='.zip':
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        if PurePosixPath(n).name==target:payloads.append((str(f)+'!'+n,z.read(n)))
    if not payloads:raise FileNotFoundError('Missing earlier audit artifact: '+member+'; attach both previous result ZIPs to lpf-phase4b1-cache.')
    def unpack(data):return gzip.decompress(data) if target.endswith('.gz') else data
    decoded={sha(unpack(data)):unpack(data) for _,data in payloads}
    if len(decoded)!=1:raise ValueError('Conflicting copies of '+member+'; use only the exact earlier audit outputs.')
    return payloads[0][0],next(iter(decoded.values()))

def resolve_cache(mounts,override,expected):
    try:return _original_resolve_cache(mounts,override,expected)
    except FileNotFoundError:pass
    fp_path,fp_bytes=_prior_payload(mounts,override,'phase4a/image_fingerprints.csv.gz')
    g_path,g_bytes=_prior_payload(mounts,override,'phase4b/group_controlled_manifest.csv.gz')
    i_path,i_bytes=_prior_payload(mounts,override,'phase4b/image_integrity.json')
    integrity=json.loads(i_bytes)
    if not integrity.get('full_active_role_bytes_reverified') or integrity.get('status')!='PASS_FULL_ACTIVE_BYTES' or integrity.get('actual_full_role_byte_digests')!=REFERENCE_PROOF['active_role_full_byte_digests']:
        raise ValueError('Use the full-verified Phase4B V2 results, not the original sampled run.')
    fp=csv.DictReader(io.StringIO(fp_bytes.decode('utf-8')))
    groups=csv.DictReader(io.StringIO(g_bytes.decode('utf-8')))
    fields=['index','split','line','label','relative_image','sha256','pixel_sha256','dhash','phash','candidate_group_id','new_role']
    buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');writer.writeheader()
    from itertools import zip_longest
    n=0
    for i,(f,g) in enumerate(zip_longest(fp,groups)):
        if f is None or g is None or int(f['index'])!=i or any(f[k]!=g[k] for k in ['index','split','line','label','relative_image','phase3c_retained']):
            raise ValueError('Earlier audits do not align row-for-row')
        writer.writerow({k:f[k] if k in f else g[k] for k in fields});n+=1
    data=buf.getvalue().encode('utf-8')
    if n!=REFERENCE_PROOF['rows'] or sha(data)!=expected:
        raise ValueError('Reconstructed reference differs from the exact original pinned cache. Stop.')
    print('Reconstructed identical verified INSECT204 cache from earlier audit outputs:',n,flush=True)
    return 'reconstructed: '+fp_path+' + '+g_path+' + '+i_path,list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
