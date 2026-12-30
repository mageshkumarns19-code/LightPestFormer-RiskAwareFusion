def _prior_payload(mounts,override,member):
    # Kaggle may recursively extract .csv.gz to a folder named *.csv, with
    # the actual decompressed data under a different filename. Match the
    # full path ancestry, inspect magic bytes, and require the pinned payload.
    roots=[Path(override)] if override else [p for p in mounts if 'phase4b1' in p.name.lower() or 'phase4a' in p.name.lower() or 'phase4b' in p.name.lower()]
    target=PurePosixPath(member).name
    base=target.removesuffix('.gz')
    aliases={target.casefold(),base.casefold(),base.removesuffix('.csv').casefold()}
    expected=PRIOR_PAYLOAD_SHA256[member]
    valid=[];seen=[];inventory=[]
    def matches(parts):
        return any(x.casefold() in aliases for x in parts)
    def consider(name,data):
        try:
            if data.startswith(b'\x1f\x8b'):data=gzip.decompress(data)
            digest=sha(data)
            seen.append((name,digest))
            if digest==expected:valid.append((name,data))
        except (OSError,EOFError) as e:seen.append((name,'INVALID_GZIP:'+str(e)))
    for root in roots:
        if root.is_file():files=[root]
        elif root.is_dir():files=sorted(f for f in root.rglob('*') if f.is_file())
        else:raise FileNotFoundError('Cache mount does not exist: '+str(root))
        for f in files:
            rel=f.relative_to(root).parts if root.is_dir() else (f.name,)
            if len(inventory)<80:inventory.append(str(f))
            if f.suffix.lower()=='.zip':
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        if not n.endswith('/') and matches(PurePosixPath(n).parts):
                            consider(str(f)+'!'+n,z.read(n))
            elif matches(rel):
                consider(str(f),f.read_bytes())
    if not valid:
        raise FileNotFoundError('No verified payload for '+member+'; roots='+str([str(p) for p in roots])+'; candidate files='+str(seen[:20])+'; mounted files sample='+str(inventory[:30]))
    print('Verified prior payload:',valid[0][0],flush=True)
    return valid[0]
