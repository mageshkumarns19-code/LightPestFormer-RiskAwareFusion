import numpy as np
from PIL import Image
from scipy.fft import dctn
import io, hashlib, collections, time

def bits_to_integer(bits):
    return int.from_bytes(np.packbits(np.asarray(bits,dtype=np.uint8).reshape(-1),bitorder='big').tobytes(),'big')

def image_fingerprints(data):
    sha=hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as src:
        rgb=src.convert('RGB');rgb.load()
        if rgb.size!=(224,224):raise ValueError(f'Unexpected prepared dimensions {rgb.size}')
        a=np.asarray(rgb)
        if np.all(a==a[0,0,:]):raise ValueError('Constant image')
        pix=hashlib.sha256(b'224x224:RGB:'+a.tobytes()).hexdigest()
        gray=rgb.convert('L')
        t=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
        dh=bits_to_integer(t[:,1:]>t[:,:-1])
        d=dctn(np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=np.float64),type=2,norm='ortho')[:8,:8].reshape(-1)
        bits=d>np.median(d[1:]);bits[0]=False
        ph=bits_to_integer(bits)
    return sha,pix,dh,ph

def count_bits(a):
    a=np.asarray(a,dtype=np.uint64)
    if hasattr(np,'bitwise_count'):return np.bitwise_count(a)
    # SWAR popcount fallback for NumPy versions without bitwise_count.
    b=a-((a>>np.uint64(1))&np.uint64(0x5555555555555555))
    b=(b&np.uint64(0x3333333333333333))+((b>>np.uint64(2))&np.uint64(0x3333333333333333))
    b=(b+(b>>np.uint64(4)))&np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((b*np.uint64(0x0101010101010101))>>np.uint64(56)).astype(np.uint8)

def screen_radius4(hashes,edges,budget,max_edges,stats,name,block=256):
    """All unordered pairs at Hamming <=4 are retrieved if completed.
    Five disjoint bit blocks guarantee an exact block match for any pair
    with at most four mismatching bits. No bucket or class is silently skipped.
    """
    h=np.asarray(hashes,dtype=np.uint64)
    offset=0
    for band,width in enumerate([13,13,13,13,12]):
        k=((h>>np.uint64(offset))&np.uint64((1<<width)-1)).astype(np.uint16)
        order=np.argsort(k,kind='stable');sorted_keys=k[order]
        bounds=np.r_[0,np.flatnonzero(sorted_keys[1:]!=sorted_keys[:-1])+1,len(order)]
        for start,end in zip(bounds[:-1],bounds[1:]):
            idx=order[start:end]
            if len(idx)<2:continue
            stats['largest_bucket']=max(stats['largest_bucket'],int(len(idx)))
            for aa in range(0,len(idx),block):
                A=idx[aa:aa+block]
                for bb in range(aa,len(idx),block):
                    B=idx[bb:bb+block]
                    # Conservative comparison budget includes repeated candidates across bands and hashes.
                    checks=len(A)*len(B)
                    if stats['matrix_checks']+checks>budget:
                        return False,f'{name} band {band}: matrix comparison budget exceeded'
                    stats['matrix_checks']+=checks
                    xor=h[A,None]^h[B][None,:]
                    close=count_bits(xor)<=4
                    if aa==bb:close &= np.triu(np.ones(close.shape,dtype=bool),1)
                    ia,ib=np.nonzero(close)
                    for x,y in zip(A[ia],B[ib]):
                        a,b=sorted((int(x),int(y)))
                        if (a,b) not in edges:
                            if len(edges)>=max_edges:
                                return False,f'{name} band {band}: candidate pair budget exceeded'
                            edges.add((a,b))
        print(f'{name} band {band+1}/5 complete: {len(edges):,} candidate pairs; {stats["matrix_checks"]:,} matrix comparisons',flush=True)
        stats['completed_bands'].append(name+':'+str(band+1))
        offset+=width
    return True,None

def group_components(n,edges):
    parent=np.arange(n,dtype=np.int64);size=np.ones(n,dtype=np.int64)
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=int(parent[x])
        return x
    for a,b in edges:
        a,b=find(a),find(b)
        if a!=b:
            if size[a]<size[b]:a,b=b,a
            parent[b]=a;size[a]+=size[b]
    groups=collections.defaultdict(list)
    for i in range(n):groups[find(i)].append(i)
    # Only connected components containing >=2 candidate-linked images.
    return sorted((x for x in groups.values() if len(x)>1),key=lambda x:x[0])
