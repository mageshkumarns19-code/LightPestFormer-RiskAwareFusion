"""Deterministic metadata-only grouping and allocation."""
import collections,hashlib,json,csv

ROLES=('backbone_train','checkpoint_val','router_fit','router_tune')
ROLE_FRACTIONS=(.70,.10,.10,.10)
ACTIVE_ROLES=ROLES+('historical_test',)
SEED=42

def components(n,edges):
    parent=list(range(n));size=[1]*n
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    for a,b in edges:
        a,b=find(int(a)),find(int(b))
        if a==b:continue
        if size[a]<size[b]:a,b=b,a
        parent[b]=a;size[a]+=size[b]
    groups=collections.defaultdict(list)
    for i in range(n):groups[find(i)].append(i)
    ids=[0]*n;members={}
    for g in groups.values():
        k=g[0];members[k]=g
        for i in g:ids[i]=k
    return ids,members

def group_facts(rows,members):
    return {k:(len(g),tuple(sorted({rows[i]['split'] for i in g})),len({rows[i]['label'] for i in g})) for k,g in members.items()}

def allocate_class(label,groups,seed=42):
    """Largest groups first; target 70/10/10/10 image counts, ensure every role has a group.
    Group sizes are post-quarantine and exact-representative counts. Stable hash for tied group sizes.
    """
    if len(groups)<len(ROLES):raise ValueError(f'{label}: fewer than four eligible groups')
    N=sum(groups.values());target=[max(1e-9,N*x) for x in ROLE_FRACTIONS]
    order=sorted(groups,key=lambda k:(-groups[k],hashlib.sha256(f'{seed}:{label}:{k}'.encode()).hexdigest(),k))
    count=[0]*4;assignment={}
    for pos,k in enumerate(order):
        empty=[j for j,x in enumerate(count) if x==0]
        pool=empty if len(order)-pos==len(empty) else range(4)
        w=groups[k]
        # Increment in weighted squared deviation, deterministic role-order tie break.
        j=min(pool,key=lambda j:(((count[j]+w-target[j])**2-(count[j]-target[j])**2)/target[j],j))
        count[j]+=w;assignment[k]=ROLES[j]
    if any(x==0 for x in count):raise ValueError('Missing class support after group allocation')
    return assignment

def make_manifest(rows,all_edges,exact_edges,seed=42):
    ids,members=components(len(rows),all_edges);exact_ids,exact_members=components(len(rows),exact_edges)
    facts=group_facts(rows,members)
    eligible=[];role={};why={}
    for i,r in enumerate(rows):
        _,splits,labels=facts[ids[i]]
        if not r['phase3c_retained']:
            role[i]='quarantined';why[i]='PHASE3C_EXACT_EXCLUSION'
        elif labels>1:
            role[i]='quarantined';why[i]='CANDIDATE_COMPONENT_DIFFERING_LABELS'
        elif r['split']=='test':
            # Preserve the conservative Phase4A2 historical-test evaluation subset only.
            role[i]='historical_test' if len(splits)==1 else 'quarantined'
            why[i]='HISTORICAL_TEST_ONLY' if len(splits)==1 else 'HISTORICAL_TEST_CROSS_ORIGINAL_SPLIT'
        elif 'test' in splits:
            role[i]='quarantined';why[i]='DEVELOPMENT_LINKED_TO_ORIGINAL_TEST'
        else:eligible.append(i)
    # Keep one deterministic representative of each decoded exact-pixel group in eligible development.
    exact_seen=set();selected=[]
    for i in eligible:
        if exact_ids[i] in exact_seen:
            role[i]='quarantined';why[i]='REDUNDANT_EXACT_PIXEL_DEVELOPMENT'
        else:
            exact_seen.add(exact_ids[i]);selected.append(i)
    byclass=collections.defaultdict(collections.Counter)
    for i in selected:byclass[rows[i]['label']][ids[i]]+=1
    for label,groups in sorted(byclass.items()):
        assigned=allocate_class(label,groups,seed)
        for g,split in assigned.items():
            for i in members[g]:
                if i in role:continue
                role[i]=split;why[i]='DEVELOPMENT_GROUP_ASSIGNED'
    if len(role)!=len(rows):raise ValueError('Unexpected unassigned rows')
    result=[]
    for i,r in enumerate(rows):
        g=ids[i];sz,splits,nlabels=facts[g]
        result.append({**{k:r[k] for k in ('index','split','line','label','relative_image','phase3c_retained')},
                       'candidate_group_id':g,'candidate_group_size':sz,'candidate_group_splits':';'.join(splits),
                       'candidate_group_label_count':nlabels,'exact_pixel_group_id':exact_ids[i],
                       'new_role':role[i],'assignment_reason':why[i]})
    return result,members

def validate_manifest(rows,assign,classes):
    if len(assign)!=len(rows):raise ValueError('Manifest omission')
    if len({r['relative_image'] for r in assign})!=len(rows):raise ValueError('Duplicate relative image path')
    assigned=collections.defaultdict(set);taxa=collections.defaultdict(set)
    counts=collections.Counter();per_class=collections.Counter();groups=collections.defaultdict(set)
    for r in assign:
        split=r['new_role'];counts[split]+=1
        if split in ACTIVE_ROLES:
            assigned[r['candidate_group_id']].add(split);taxa[split].add(r['label'])
            per_class[(split,r['label'])]+=1;groups[split].add(r['candidate_group_id'])
            if r['candidate_group_label_count']!=1:raise ValueError('Conflicting taxon component retained')
            if split in ROLES and ('test' in r['candidate_group_splits'].split(';') or r['split']=='test'):raise ValueError('Original test linked into development')
            if split=='historical_test' and r['split']!='test':raise ValueError('Historical test changed origin')
            if not r['phase3c_retained']:raise ValueError('Prior exact-excluded evaluation row retained')
    if any(len(s)>1 for s in assigned.values()):raise ValueError('Candidate group leaks across roles')
    if any(taxa[r]!=set(classes) for r in ACTIVE_ROLES):raise ValueError('At least one role lacks taxonomy coverage')
    dev=[r for r in assign if r['new_role'] in ROLES]
    if len({r['exact_pixel_group_id'] for r in dev})!=len(dev):raise ValueError('Exact pixel duplicates in new development')
    return {'counts':dict(counts),'class_coverage':{r:len(taxa[r]) for r in ACTIVE_ROLES},
            'min_class_support':{r:min(per_class[(r,c)] for c in classes) for r in ACTIVE_ROLES},
            'group_counts':{r:len(groups[r]) for r in ACTIVE_ROLES},'cross_role_candidate_groups':0,'original_test_linked_development_rows':0}

def allocation_digest(assign):
    h=hashlib.sha256()
    for r in assign:
        h.update((json.dumps([r['index'],r['split'],r['line'],r['label'],r['relative_image'],r['candidate_group_id'],r['exact_pixel_group_id'],r['new_role'],r['assignment_reason']],ensure_ascii=False,separators=(',',':'))+'\n').encode())
    return h.hexdigest()

def byte_row(r,sha):
    return (json.dumps([r['index'],r['relative_image'],sha],ensure_ascii=False,separators=(',',':'))+'\n').encode()

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
