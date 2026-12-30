"""Read-only fingerprint audit, no model inference, no split changes."""
import csv, io, os, json, hashlib, collections, zipfile, gzip, time
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.fft import dctn

EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff','.gif','.jfif'}
ROLE_DEV={'backbone_train','checkpoint_val','router_fit','router_tune'}
def sha(data):return hashlib.sha256(data).hexdigest()
def safe_rel(s):
    s=s.replace('\\','/'); p=PurePosixPath(s)
    if p.is_absolute() or '..' in p.parts or ':' in s or not p.name:
        raise ValueError('Unsafe relative path '+s)
    return p.as_posix()
def mount_roots(base):
    out=[]
    for p in sorted(Path(base).iterdir()):
        if not p.is_dir():continue
        if p.name in {'datasets','notebooks','models'}:out.extend(x for x in sorted(p.glob('*/*')) if x.is_dir())
        else:out.append(p)
    return out
def resolve_cache(mounts,override,expected):
    name='insect204_overlap_reference.csv'; zipname='Phase4B1_INSECT204_Overlap_Reference.zip'
    roots=[Path(override)] if override else [p for p in mounts if 'phase4b1' in p.name.lower()]
    found=[]
    for p in roots:
        files=[p] if p.is_file() else sorted(x for x in p.rglob('*') if x.is_file() and (x.name==name or x.name.lower()==zipname.lower() or x.name==name+'.gz'))
        for f in files:
            if f.name.lower()==zipname.lower():
                with zipfile.ZipFile(f) as z:
                    names=[n for n in z.namelist() if PurePosixPath(n).name==name]
                    if len(names)!=1:raise ValueError('Cache ZIP missing unique CSV')
                    data=z.read(names[0])
            elif f.name==name+'.gz':data=gzip.decompress(f.read_bytes())
            elif f.name==name:data=f.read_bytes()
            else:continue
            if sha(data)!=expected:raise ValueError('Reference CSV SHA256 mismatch: '+str(f))
            found.append((str(f),data))
    if not found:raise FileNotFoundError('Attach private lpf-phase4b1-cache dataset or set CACHE_PATH to verified CSV or ZIP.')
    return found[0][0],list(csv.DictReader(io.StringIO(found[0][1].decode('utf-8'))))
def parse_lists(root,expected_hashes,counts):
    rows=[]; hashes={}; classes={}
    for split in ('train','val','test'):
        data=(root/(split+'.txt')).read_bytes();hashes[split]=sha(data)
        if hashes[split]!=expected_hashes[split]:raise ValueError('IP102 split list changed since Phase4B V2: '+split)
        rr=[]
        for ln,t in enumerate(data.decode('utf-8-sig').splitlines(),1):
            if not t.strip():continue
            rel,y=t.strip().rsplit(None,1);rel=safe_rel(rel);y=int(y)
            rr.append({'dataset':'IP102','split':split,'label':str(y),'listed_image':rel,'line':ln})
        if len(rr)!=counts[split]:raise ValueError('IP102 split count mismatch: '+split)
        classes[split]=sorted({int(r['label']) for r in rr})
        if classes[split]!=list(range(102)):raise ValueError('IP102 class ID coverage mismatch: '+split)
        rows.extend(rr)
    if len({r['listed_image'] for r in rows})!=len(rows):raise ValueError('Repeated official list paths')
    return rows,hashes
def scan_paths(root,rows):
    """Use the unique exact path/suffix first, then unique basename (including casefold fallback).
    Never choose among ambiguous paths or renumber filenames."""
    root=Path(root).resolve(); lookup=collections.defaultdict(list); n=0; annotations=[]; top=[]
    for d,dirs,files in os.walk(root,followlinks=False):
        p=Path(d)
        if p==root:top=sorted(dirs)+sorted(files)[:30]
        for f in files:
            q=p/f
            if q.suffix.lower() in EXT:
                n+=1;lookup[f.casefold()].append(q.relative_to(root).as_posix())
            elif q.suffix.lower() in {'.xml','.json','.yaml','.yml'} or ('labels' in q.parts and q.suffix=='.txt'):
                if len(annotations)<30:annotations.append(q.relative_to(root).as_posix())
    modes=collections.Counter();problems=[];resolved=[]
    for r in rows:
        rel=r['listed_image']; candidates=lookup.get(PurePosixPath(rel).name.casefold(),[])
        exact=[x for x in candidates if x==rel]
        suffix=[x for x in candidates if x.endswith('/'+rel)]
        case_exact=[x for x in candidates if x.casefold()==rel.casefold()]
        case_suffix=[x for x in candidates if x.casefold().endswith('/'+rel.casefold())]
        # Exact relative path wins; otherwise require a unique matching suffix or basename.
        choices=next((v for v in [exact,suffix,case_exact,case_suffix,candidates] if v),[])
        if len(choices)!=1:
            problems.append({**r,'problem':'MISSING' if not choices else 'AMBIGUOUS','candidate_count':len(choices),'candidates':' | '.join(choices[:10])});continue
        match=choices[0];p=(root/match).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            problems.append({**r,'problem':'UNSAFE_OR_MISSING','candidate_count':1,'candidates':match});continue
        mode='EXACT_PATH' if match==rel else 'SUFFIX' if match.endswith('/'+rel) else 'UNIQUE_BASENAME_OR_CASEFOLD'
        modes[mode]+=1; resolved.append({**r,'relative_image':match,'resolution_mode':mode,'_path':str(p)})
    same=collections.Counter(r['_path'] for r in resolved)
    aliases=sum(v-1 for v in same.values() if v>1)
    report={'listed_images':len(rows),'image_files_discovered':n,'resolved_rows':len(resolved),'resolution_modes':dict(modes),'unique_resolved_paths':len(same),'aliased_rows':aliases,'unresolved_rows':len(problems),'root_entries_sample':top,'annotation_files_sample_unverified':annotations}
    return resolved,problems,report
def inspect_agro(mounts,override):
    roots=[Path(override)] if override else [p for p in mounts if p.name.lower()=='agropest12']
    if not roots:return [],{'status':'NOT_ATTACHED','note':'Detector training-source overlap remains unchecked.'}
    candidates=[]
    for root in roots:
        for p in [root,root/'AgroPest-12',*root.glob('*/AgroPest-12')]:
            if (p/'train/images').is_dir() and any((p/s/'images').is_dir() for s in ['valid','val']) and (p/'test/images').is_dir():
                candidates.append(p.resolve())
    candidates=sorted(set(candidates))
    if len(candidates)!=1:return [],{'status':'LAYOUT_MISSING_OR_AMBIGUOUS','roots':[str(p) for p in roots],'candidates':[str(p) for p in candidates]}
    root=candidates[0];rows=[]; counts={};labels={};seen=set()
    val=[s for s in ['val','valid'] if (root/s/'images').is_dir()]
    if len(val)!=1:return [],{'status':'AMBIGUOUS_VALIDATION_DIRECTORY','root':str(root)}
    for split,d in [('train','train'),('val',val[0]),('test','test')]:
        files=sorted(p for p in (root/d/'images').rglob('*') if p.is_file() and p.suffix.lower() in EXT)
        if not files:return [],{'status':'EMPTY_SPLIT','split':split,'root':str(root)}
        counts[split]=len(files); missing=0; empty=0
        for p in files:
            resolved=p.resolve()
            if not resolved.is_relative_to(root) or resolved in seen:raise ValueError('Unsafe or repeated AgroPest path')
            seen.add(resolved)
            lab=root/d/'labels'/p.relative_to(root/d/'images').with_suffix('.txt')
            missing+=not lab.is_file()
            empty+=lab.is_file() and lab.stat().st_size==0
            rows.append({'dataset':'AgroPest12','split':split,'label':'','listed_image':p.relative_to(root).as_posix(),'relative_image':p.relative_to(root).as_posix(),'resolution_mode':'EXACT_PATH','line':'','_path':str(resolved)})
        labels[split]={'missing_label_files':missing,'zero_byte_label_files':empty}
    yaml={p.name:sha(p.read_bytes()) for p in root.glob('*.y*ml')}
    return rows,{'status':'CANDIDATE_SOURCE_INVENTORIED_NOT_AUTHENTICATED','root':str(root),'split_counts':counts,'label_path_counts':labels,'yaml_sha256':yaml,'note':'All three mounted splits screened, actual detector training history and annotation validity are not established.'}
def bits_to_integer(bits):return int.from_bytes(np.packbits(np.asarray(bits,dtype=np.uint8).reshape(-1),bitorder='big').tobytes(),'big')
def visual_hashes(rgb):
    gray=rgb.convert('L'); t=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    dh=bits_to_integer(t[:,1:]>t[:,:-1]);d=dctn(np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=np.float64),type=2,norm='ortho')[:8,:8].reshape(-1)
    b=d>np.median(d[1:]);b[0]=False
    return f'{dh:016x}',f'{bits_to_integer(b):016x}'
def fingerprint(r):
    result={k:v for k,v in r.items() if k!='_path'}
    try:
        data=Path(r['_path']).read_bytes();result['sha256']=sha(data)
        with Image.open(io.BytesIO(data)) as src:
            rgb=src.convert('RGB');rgb.load();w,h=rgb.size
            result['width']=w;result['height']=h
            result['pixel_sha256']=sha(f'{w}x{h}:RGB:'.encode()+rgb.tobytes())
            result['dhash'],result['phash']=visual_hashes(rgb)
            s=min(w,h);left=(w-s)//2;top=(h-s)//2
            crop=rgb.crop((left,top,left+s,top+s)).resize((224,224),Image.Resampling.LANCZOS)
            result['center_dhash'],result['center_phash']=visual_hashes(crop)
            result['center_pixel_sha256']=sha(b'224x224:RGB:'+crop.tobytes())
            extrema=rgb.getextrema();result['constant_image']=all(lo==hi for lo,hi in extrema)
            result['error']=''
    except Exception as e:
        result['error']=f'{type(e).__name__}: {e}'
    return result
def count_bits(a):
    a=np.asarray(a,dtype=np.uint64)
    if hasattr(np,'bitwise_count'):return np.bitwise_count(a)
    b=a-((a>>np.uint64(1))&np.uint64(0x5555555555555555))
    b=(b&np.uint64(0x3333333333333333))+((b>>np.uint64(2))&np.uint64(0x3333333333333333))
    b=(b+(b>>np.uint64(4)))&np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((b*np.uint64(0x0101010101010101))>>np.uint64(56)).astype(np.uint8)
def offer(edges,a,b,limit):
    a,b=sorted((int(a),int(b)))
    if a==b:return True
    if (a,b) in edges:return True
    if len(edges)>=limit:return False
    edges.add((a,b));return True
def exact_pairs(values,nref,edges,limit):
    bins=collections.defaultdict(list)
    for i,v in enumerate(values):bins[v].append(i)
    for ids in bins.values():
        for j,b in enumerate(ids):
            if b<nref:continue
            for a in ids[:j]:
                if not offer(edges,a,b,limit):return False
    return True
def radius4(h,nref,edges,stats,tag,budget,limit,block=256):
    """Five disjoint bit bands guarantee all <=4 Hamming pairs if completed.
    Skip reference-reference pairs (already audited). Budget is conservative."""
    h=np.asarray(h,dtype=np.uint64);off=0
    for band,w in enumerate([13,13,13,13,12]):
        k=((h>>np.uint64(off))&np.uint64((1<<w)-1)).astype(np.uint16)
        order=np.argsort(k,kind='stable');ks=k[order]
        bounds=np.r_[0,np.flatnonzero(ks[1:]!=ks[:-1])+1,len(order)]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            ids=order[lo:hi]
            if len(ids)<2 or np.all(ids<nref):continue
            stats['max_bucket']=max(stats['max_bucket'],int(len(ids)))
            for ai in range(0,len(ids),block):
                A=ids[ai:ai+block]
                for bi in range(ai,len(ids),block):
                    B=ids[bi:bi+block]
                    if np.all(A<nref) and np.all(B<nref):continue
                    checks=len(A)*len(B)
                    if stats['matrix_checks']+checks>budget:return False,tag+' comparison budget exhausted'
                    stats['matrix_checks']+=checks
                    close=count_bits(h[A,None]^h[B][None,:])<=4
                    close &= (A[:,None]>=nref)|(B[None,:]>=nref)
                    if ai==bi:close &= np.triu(np.ones(close.shape,dtype=bool),1)
                    ii,jj=np.nonzero(close)
                    for a,b in zip(A[ii],B[jj]):
                        if not offer(edges,a,b,limit):return False,tag+' pair budget exhausted'
        off+=w; stats['completed_bands'].append(f'{tag}:{band+1}')
        print(f'{tag} band {band+1}/5: {len(edges):,} candidates; {stats["matrix_checks"]:,} checks',flush=True)
    return True,None
def candidates(ref,new,budget,limit):
    rows=ref+new;nref=len(ref);edges=set();stats={'matrix_checks':0,'max_bucket':0,'completed_bands':[],'completed_exact_fields':[]}
    for field in ['sha256','pixel_sha256']:
        if not exact_pairs([r[field] for r in rows],nref,edges,limit):return edges,stats,False,field+' pair budget exhausted'
        stats['completed_exact_fields'].append(field)
    # Center-view pixel equality, including historical prepared 224x224.
    center=[r['pixel_sha256'] for r in ref]+[r['center_pixel_sha256'] for r in new]
    if not exact_pairs(center,nref,edges,limit):return edges,stats,False,'center pixel pair budget exhausted'
    stats['completed_exact_fields'].append('center_pixel_sha256')
    for field in ['dhash','phash','center_dhash','center_phash']:
        base=field.removeprefix('center_')
        h=[int(r[base],16) for r in ref]+[int(r[field],16) for r in new]
        complete,reason=radius4(h,nref,edges,stats,field,budget,limit)
        if not complete:return edges,stats,False,reason
    return edges,stats,True,None
def pair_record(a,b,allrows,nref):
    x,y=allrows[a],allrows[b]
    def center(r,ind,f):return r[f] if ind<nref else r['center_'+f]
    def dist(s,t):return (int(s,16)^int(t,16)).bit_count()
    out={'a':a,'b':b,'byte_equal':x['sha256']==y['sha256'],'native_pixel_equal':x['pixel_sha256']==y['pixel_sha256'],
         'center_pixel_equal':(x['pixel_sha256'] if a<nref else x['center_pixel_sha256'])==(y['pixel_sha256'] if b<nref else y['center_pixel_sha256']),
         'native_dhash_distance':dist(x['dhash'],y['dhash']),'native_phash_distance':dist(x['phash'],y['phash']),
         'center_dhash_distance':dist(center(x,a,'dhash'),center(y,b,'dhash')),'center_phash_distance':dist(center(x,a,'phash'),center(y,b,'phash'))}
    for k,r in [('a',x),('b',y)]:
        for f in ('dataset','split','label','relative_image','new_role'):
            out[k+'_'+f]=r.get(f,'')
    return out
def component_flags(ref,new,edges):
    rows=ref+new;nref=len(ref);parent=list(range(len(rows)));size=[1]*len(rows)
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a==b:return
        if size[a]<size[b]:a,b=b,a
        parent[b]=a;size[a]+=size[b]
    known={}
    for i,r in enumerate(ref):
        k=r['candidate_group_id']
        if k in known:union(i,known[k])
        else:known[k]=i
    for a,b in edges:union(a,b)
    flags=collections.defaultdict(set); counts=collections.Counter()
    for i,r in enumerate(rows):
        g=find(i);counts[g]+=1
        flags[g].add('INSECT204:'+r['new_role'] if i<nref else r['dataset']+':'+r['split'])
    minimum={}
    for i in range(len(rows)):
        g=find(i);minimum[g]=min(i,minimum.get(g,i))
    out=[]
    for i,r in enumerate(new,nref):
        g=find(i);f=flags[g]
        out.append({'row_id':i,'dataset':r['dataset'],'split':r['split'],'label':r['label'],'relative_image':r['relative_image'],'component_id':minimum[g],
                    'component_size':counts[g],'component_memberships':'|'.join(sorted(f)),
                    'linked_insect204_any':any(v.startswith('INSECT204:') for v in f),'linked_insect204_development':any('INSECT204:'+v in f for v in ROLE_DEV),
                    'linked_agropest_any':any(v.startswith('AgroPest12:') for v in f),'linked_agropest_train':'AgroPest12:train' in f,
                    'linked_ip102_train_or_val':bool(f & {'IP102:train','IP102:val'}),'linked_ip102_test':'IP102:test' in f})
    return out
