import numpy as np
from scipy.ndimage import uniform_filter
import hashlib,json,collections,math

def pixel_fingerprint(rgb):
    return hashlib.sha256(b'224x224:RGB:'+np.ascontiguousarray(rgb).tobytes()).hexdigest()

def proof_line(r,sha,pixel):
    return (json.dumps([int(r['index']),r['split'],int(r['line']),r['label'],r['relative_image'],sha,pixel],
                       ensure_ascii=False,separators=(',',':'))+'\n').encode()

def aligned_luminance_ssim(a,b):
    # Explicit, reproducible SSIM: RGB->BT.601 luminance in [0,255],
    # 7x7 uniform local windows, sample covariance, valid interior, K1=.01 K2=.03.
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<7:
        raise ValueError('SSIM requires aligned equal-sized RGB images of at least 7x7')
    def lum(x):
        return x[:,:,0].astype(np.float64)*.299+x[:,:,1]*.587+x[:,:,2]*.114
    x,y=lum(a),lum(b)
    uf=lambda u:uniform_filter(u,size=7,mode='reflect')
    ux,uy=uf(x),uf(y)
    factor=49/48
    vx=np.maximum(0.,factor*(uf(x*x)-ux*ux))
    vy=np.maximum(0.,factor*(uf(y*y)-uy*uy))
    cov=factor*(uf(x*y)-ux*uy)
    C1=(.01*255)**2;C2=(.03*255)**2
    score=((2*ux*uy+C1)*(2*cov+C2))/((ux*ux+uy*uy+C1)*(vx+vy+C2))
    return float(np.clip(np.mean(score[3:-3,3:-3],dtype=np.float64),-1.,1.))

def aligned_metrics(a,b,exact_pixel):
    equal=np.array_equal(a,b)
    if equal!=bool(exact_pixel):raise ValueError('Exact pixel SHA flag disagrees with RGB arrays')
    if equal:return {'ssim_luma':1.,'mae_rgb_01':0.,'rmse_rgb_01':0.,'psnr_db':None,'exact_rgb_pixel_fraction':1.}
    delta=a.astype(np.float32)-b.astype(np.float32)
    mse=float(np.mean(delta*delta,dtype=np.float64))
    return {'ssim_luma':aligned_luminance_ssim(a,b),'mae_rgb_01':float(np.mean(np.abs(delta),dtype=np.float64)/255),
            'rmse_rgb_01':math.sqrt(mse)/255,'psnr_db':20*math.log10(255/math.sqrt(mse)),
            'exact_rgb_pixel_fraction':float(np.mean(np.all(a==b,axis=2)))}

def similarity_tier(metrics,exact,dd,pp):
    if exact:return 'EXACT_PIXEL_EQUAL'
    s,m=metrics['ssim_luma'],metrics['mae_rgb_01']
    both=dd<=4 and pp<=4
    if both and s>=.98 and m<=.02:return 'VERY_HIGH_ALIGNED_CANDIDATE'
    if both and s>=.93 and m<=.05:return 'HIGH_ALIGNED_CANDIDATE'
    # Not a negative duplicate determination; alignment, crop and lighting can reduce score.
    return 'OTHER_UNREVIEWED_CANDIDATE'

def component_assignment(n,edges):
    parent=np.arange(n,dtype=np.int64)
    size=np.ones(n,dtype=np.int64)
    def find(x):
        x=int(x)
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
    # Stable component ID = smallest original row index, including singletons.
    ids=np.empty(n,dtype=np.int64);members={}
    for g in groups.values():
        k=g[0];ids[g]=k;members[k]=g
    return ids,members

def historical_proposal(rows,edges,strong_edges):
    """Draft only. No deletion or new split. Preserve train; quarantine evaluation rows
    in original cross-split or inconsistent-label candidate components, plus Phase 3C exclusions.
    """
    all_ids,groups=component_assignment(len(rows),edges)
    strong_ids,strong_groups=component_assignment(len(rows),strong_edges)
    flags={}
    for k,g in groups.items():
        splits=sorted({rows[i]['split'] for i in g});labels={rows[i]['label'] for i in g}
        flags[k]=(len(g),splits,len(labels))
    table=[]
    for i,r in enumerate(rows):
        group=int(all_ids[i]);size,splits,nlabels=flags[group]
        is_cross=len(splits)>1;conflict=nlabels>1
        if r['split']=='train': keep=True;reason='TRAIN_UNCHANGED'
        elif not r['phase3c_retained']:keep=False;reason='PHASE3C_EXACT_EXCLUSION'
        elif is_cross or conflict:
            keep=False;reason='QUARANTINE_CROSS_SPLIT_AND_LABEL' if is_cross and conflict else 'QUARANTINE_CROSS_SPLIT' if is_cross else 'QUARANTINE_DIFFERENT_LABEL'
        else:keep=True;reason='KEEP_HISTORICAL_DRAFT'
        table.append({**{k:r[k] for k in ('index','split','line','label','relative_image','phase3c_retained')},
                      'all_candidate_group_id':group,'all_candidate_group_size':size,'all_candidate_group_splits':';'.join(splits),
                      'all_candidate_group_label_count':nlabels,'exact_or_very_high_group_id':int(strong_ids[i]),
                      'exact_or_very_high_group_size':len(strong_groups[int(strong_ids[i])]),
                      'candidate_linked':size>1,'historical_proposal_keep':keep,'historical_proposal_reason':reason})
    group_split=collections.defaultdict(set)
    for r in table:
        if r['historical_proposal_keep']:group_split[r['all_candidate_group_id']].add(r['split'])
    if any(len(s)>1 for s in group_split.values()):raise ValueError('Conservative draft retained a group spanning partitions')
    return table,groups,strong_groups
