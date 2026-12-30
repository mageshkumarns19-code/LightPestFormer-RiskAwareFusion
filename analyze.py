from pathlib import Path
import csv,io,json,gzip,zipfile,hashlib,collections,sys
p=Path(__file__).resolve().parent;root=p.parent
sys.path.insert(0,str(root/'phase4b'))
from group_manifest_helpers import allocate_class
def hashb(b):return hashlib.sha256(b).hexdigest()
def readcsv(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8'))))
def csvbytes(rows,fields=None):
 if fields is None:fields=list(rows[0])
 s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def must(cond,msg):
 if not cond:raise ValueError(msg)
zpath=root/'upload/LightPestFormer — Phase 4B.1 V2- IP102-Results(1).zip'
z=zipfile.ZipFile(zpath);get=lambda f:z.read('phase4b1/'+f)
summary=json.loads(get('phase4b1_summary.json'));screen=json.loads(get('overlap_screen_summary.json'));proof=json.loads(get('reference_verification.json'))
must(screen['complete'] and summary['status']=='SCREEN_COMPLETE_REVIEW_REQUIRED','incomplete')
must(hashb(get('external_fingerprints.csv.gz'))==summary['fingerprinting']['fingerprint_csv_gz_sha256'],'bad fingerprints')
with zipfile.ZipFile(root/'phase4b1/Phase4B1_INSECT204_Overlap_Reference.zip') as rz:
 b=rz.read('insect204_overlap_reference.csv')
must(hashb(b)==proof['cache_csv_sha256'],'reference digest mismatch')
ref=readcsv(b); ext=readcsv(gzip.decompress(get('external_fingerprints.csv.gz')))
pairs=readcsv(gzip.decompress(get('overlap_candidate_pairs.csv.gz')))
flags=readcsv(gzip.decompress(get('external_candidate_components.csv.gz')))
must(len(ref)==104632 and len(ext)==88359 and len(pairs)==119332 and len(flags)==len(ext),'wrong sizes')
for i,r in enumerate(ref):
 must(int(r['index'])==i,'bad reference index');r['dataset']='INSECT204';r['row_id']=str(i)
for i,r in enumerate(ext,len(ref)):must(int(r['row_id'])==i and not r['error'],'bad external index/error')
rows=ref+ext;n=len(rows);par=list(range(n));size=[1]*n
def find(i):
 while par[i]!=i:par[i]=par[par[i]];i=par[i]
 return i
def union(a,b):
 a,b=find(a),find(b)
 if a==b:return
 if size[a]<size[b]:a,b=b,a
 par[b]=a;size[a]+=size[b]
known={}
for i,r in enumerate(ref):
 k=r['candidate_group_id']
 if k in known:union(i,known[k])
 else:known[k]=i
edges=set();relcounts=collections.Counter();exact=collections.Counter()
def truth(x):return x=='True'
for e in pairs:
 a,b=int(e['a']),int(e['b']);must(0<=a<b<n and b>=len(ref) and (a,b) not in edges,'bad edge');edges.add((a,b));union(a,b)
 A,B=rows[a],rows[b]
 for k,r in [('a',A),('b',B)]:
  for field in ['dataset','split','label','relative_image']:
   must(e[k+'_'+field]==r[field],'edge metadata mismatch')
 # independent recompute all equality and distances, including center view.
 for f in ['dhash','phash']:
  d=(int(A[f],16)^int(B[f],16)).bit_count();must(d==int(e['native_'+f+'_distance']),'native distance mismatch')
  ca=A[f] if a<len(ref) else A['center_'+f];cb=B[f] if b<len(ref) else B['center_'+f]
  must((int(ca,16)^int(cb,16)).bit_count()==int(e['center_'+f+'_distance']),'center distance mismatch')
 for col,f in [('byte_equal','sha256'),('native_pixel_equal','pixel_sha256')]:
  must(truth(e[col])==(A[f]==B[f]),'exact flag mismatch')
 ca=A['pixel_sha256'] if a<len(ref) else A['center_pixel_sha256'];cb=B['center_pixel_sha256'] if b<len(ref) else B['center_pixel_sha256']
 must(truth(e['center_pixel_equal'])==(ca==cb),'center exact mismatch')
 must(any(truth(e[c]) for c in ['byte_equal','native_pixel_equal','center_pixel_equal']) or min(int(e[c]) for c in ['native_dhash_distance','native_phash_distance','center_dhash_distance','center_phash_distance'])<=4,'unqualified edge')
 k=' | '.join(sorted([A['dataset'],B['dataset']]));relcounts[k]+=1
 for f in ['byte_equal','native_pixel_equal','center_pixel_equal']:
  if truth(e[f]):exact[(k,f)]+=1
groups=collections.defaultdict(list)
for i in range(n):groups[find(i)].append(i)
members={v[0]:v for v in groups.values()};gid=[0]*n
for g,rr in members.items():
 for i in rr:gid[i]=g
for i,r in enumerate(flags,len(ref)):
 must(int(r['row_id'])==i and int(r['component_id'])==gid[i] and int(r['component_size'])==len(members[gid[i]]),'component mismatch')
print('Verified all 119332 edges, distances, native/center equality and 88359 external component IDs')
# Facts per full cross-source component. All labels compared ONLY within one dataset.
facts={}
for g,ids in members.items():
 src=collections.defaultdict(set);lab=collections.defaultdict(set)
 for i in ids:
  r=rows[i];src[r['dataset']].add(r['split']);lab[r['dataset']].add(r['label'])
 facts[g]=(src,lab)
# Preserve prior INSECT quarantines, keep no original-test-linked components in development.
# Detector-source screening conservatively treats ALL mounted AgroPest images as potential exposure.
# For each benchmark separately, quarantine test-crossing components and label conflicts.
# Native exact pixel representative per role (same label after conflict quarantine).
roles=('backbone_train','checkpoint_val','router_fit','router_tune')
def proposal(ds):
 ids=[i for i,r in enumerate(rows) if r['dataset']==ds];role={};reason={};pool=[]
 allclasses=sorted({rows[i]['label'] for i in ids})
 testrole='historical_test' if ds=='INSECT204' else 'benchmark_test_candidate'
 for i in ids:
  r=rows[i];src,lab=facts[gid[i]];s=src[ds];l=lab[ds]
  if ds=='INSECT204' and r['new_role']=='quarantined':why='PRESERVE_PHASE4B_QUARANTINE'
  elif len(l)>1:why='WITHIN_DATASET_LABEL_CONFLICT'
  elif 'AgroPest12' in src:why='LINKED_CANDIDATE_DETECTOR_SOURCE'
  elif 'test' in s and len(s)>1:why='ORIGINAL_TEST_LINKED_COMPONENT'
  elif r['split']=='test':
   role[i]=testrole;reason[i]='ORIGINAL_TEST_COMPONENT_ONLY';continue
  else:
   pool.append(i);continue
  role[i]='quarantined';reason[i]=why
 # Deduplicate pixel hashes within retained test and development. No original membership changes.
 for selected in [pool,[i for i in ids if role.get(i)==testrole]]:
  seen=set()
  for i in selected:
   key=rows[i]['pixel_sha256']
   if key in seen:role[i]='quarantined';reason[i]='REDUNDANT_NATIVE_EXACT_PIXEL'
   else:seen.add(key)
 byclass=collections.defaultdict(collections.Counter)
 for i in pool:
  if i not in role:byclass[rows[i]['label']][gid[i]]+=1
 insufficient=[]
 for label in allclasses:
  g=byclass[label]
  if len(g)<4:
   insufficient.append({'label':label,'eligible_groups':len(g),'eligible_images':sum(g.values())})
   for group in g:
    for i in members[group]:
     if i in pool and i not in role:role[i]='quarantined';reason[i]='INSUFFICIENT_CLASS_GROUP_SUPPORT'
   continue
  a=allocate_class(label,g,42)
  for group,k in a.items():
   for i in members[group]:
    if rows[i]['dataset']==ds and i not in role:role[i]=k;reason[i]='GROUP_ALLOCATED'
 must(len(role)==len(ids),'unassigned rows')
 out=[];rsets=collections.defaultdict(set);counts=collections.Counter();classsupport=collections.Counter()
 for i in ids:
  r=rows[i];g=gid[i];src,lab=facts[g];rr=role[i]
  counts[rr]+=1;classsupport[(rr,r['label'])]+=1
  if rr!='quarantined':
   rsets[g].add(rr);must(len(lab[ds])==1 and 'AgroPest12' not in src,'invalid active group')
   if rr in roles:must('test' not in src[ds],'original test linked into development')
   else:must(r['split']=='test' and src[ds]=={'test'},'test provenance violated')
  out.append({'row_id':i,'dataset':ds,'original_split':r['split'],'label':r['label'],'relative_image':r['relative_image'],'sha256':r['sha256'],'pixel_sha256':r['pixel_sha256'],'combined_group_id':g,'combined_group_size':len(members[g]),'proposed_role':rr,'reason':reason[i]})
 must(all(len(v)==1 for v in rsets.values()),'group crosses roles')
 support={k:{'class_coverage':sum(classsupport[(k,c)]>0 for c in allclasses),'min_class_support':min(classsupport[(k,c)] for c in allclasses),'missing_classes':[c for c in allclasses if classsupport[(k,c)]==0]} for k in roles+(testrole,)}
 return out,{'status':'PROVISIONAL_NOT_APPROVED','counts':dict(counts),'total_classes':len(allclasses),'class_support':support,'insufficient_development_groups':insufficient,'reason_counts':dict(collections.Counter(reason.values())),'cross_role_combined_groups':0,'test_linked_development_rows':0,'detector_source_linked_active_rows':0}
ir,ip=proposal('INSECT204');xr,xp=proposal('IP102')
print('INSECT204 proposal',json.dumps(ip,indent=2));print('IP102 proposal',json.dumps(xp,indent=2))
# Choose development-only visual sample. Exclude any component with original test in any dataset.
# Not representative of all candidates; deterministic stratum quotas.
strata=collections.defaultdict(list)
def tier(e):
 if truth(e['byte_equal']) or truth(e['native_pixel_equal']):return 'EXACT_NATIVE'
 if truth(e['center_pixel_equal']):return 'EXACT_CENTER'
 nd,npd,cd,cp=[int(e[c]) for c in ['native_dhash_distance','native_phash_distance','center_dhash_distance','center_phash_distance']]
 if cd<=4 and cp<=4:return 'BOTH_CENTER'
 if nd<=4 and npd<=4:return 'BOTH_NATIVE_ONLY'
 return 'SINGLE_HASH_ONLY'
for e in pairs:
 a,b=int(e['a']),int(e['b']);A,B=rows[a],rows[b]
 if A['split']=='test' or B['split']=='test':continue
 src,_=facts[gid[a]]
 if any('test' in s for s in src.values()):continue
 # Ignore AgroPest-only pairs: focus on cross-source and IP102 internal.
 rel=' | '.join(sorted([A['dataset'],B['dataset']]))
 if rel=='AgroPest12 | AgroPest12':continue
 strata[(rel,tier(e))].append(e)
selected=[]
for (rel,t),ls in sorted(strata.items()):
 cap=24 if rel=='INSECT204 | IP102' else 12 if rel=='IP102 | IP102' else 8
 if t.startswith('EXACT'):cap=12
 ranked=sorted(ls,key=lambda e:hashb(f'42:{e["a"]}:{e["b"]}'.encode()))[:cap]
 for e in ranked:
  a,b=int(e['a']),int(e['b'])
  row={'sample_id':len(selected)+1,'relation':rel,'tier':t,'stratum_population':len(ls),
       'a':{k:rows[a][k] for k in ['row_id','dataset','split','label','relative_image','sha256','pixel_sha256']},
       'b':{k:rows[b][k] for k in ['row_id','dataset','split','label','relative_image','sha256','pixel_sha256']}}
  row.update({k:e[k] for k in ['byte_equal','native_pixel_equal','center_pixel_equal','native_dhash_distance','native_phash_distance','center_dhash_distance','center_phash_distance']});selected.append(row)
print('Review sample',len(selected),'strata',[(a,b,len(v)) for (a,b),v in sorted(strata.items())])
# Verify shared-source experiment constraints and outline non-independent limitation.
phase4b2={'status':'PROVISIONAL_POLICY_REVIEW_REQUIRED','evidence_zip_sha256':hashb(zpath.read_bytes()),'reference_sha256':proof['cache_csv_sha256'],'external_fingerprints_sha256':summary['fingerprinting']['fingerprint_csv_gz_sha256'],
 'verified_pairs':len(pairs),'combined_group_count':len(members),'largest_combined_group':max(map(len,members.values())),
 'pair_counts':dict(relcounts),'exact_pair_counts_nonexclusive':{' | '.join(k):v for k,v in exact.items()},
 'policy':{'seed':42,'grouping':'All Phase4B1 candidate edges plus prior INSECT204 groups; candidate chains may overgroup. No cross-dataset taxon equality inferred.',
 'quotas':'70/10/10/10 within each dataset separately; protect original test components, preserve INSECT204 prior quarantine, quarantine within-dataset label conflicts and all candidate detector-source-linked components, deterministic native pixel dedup.',
 'independent_external_benchmark_approved':False,'approved_for_training':False,'transfer_task_trained_checkpoints_between_datasets':False,'test_inference_performed':False,
 'warning':'IP102 overlaps INSECT204; train new dataset-specific classifiers independently, no INSECT204 task checkpoint applied to IP102. No claim of external independence. Report INSECT204 as historical; IP102 test candidate is not approved until provenance and prior-use status confirmed. AgroPest source identity must be authenticated; native source and hidden duplicates may remain.'},
 'INSECT204':ip,'IP102':xp,'review_pairs':len(selected),'review_strata_population':{' | '.join(k):len(v) for k,v in strata.items()}}
(p/'phase4b2_policy_summary.json').write_text(json.dumps(phase4b2,indent=2))
(p/'review_sample.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
with zipfile.ZipFile(p/'Phase4B2_Provisional_Benchmark_Manifests.zip','w',compression=zipfile.ZIP_DEFLATED) as zz:
 for ds,r in [('insect204',ir),('ip102',xr)]:
  data=csvbytes(r);zz.writestr(ds+'_provisional_manifest.csv.gz',gzip.compress(data,mtime=0))
  phase4b2[ds+'_manifest_sha256']=hashb(data)
 zz.writestr('phase4b2_policy_summary.json',json.dumps(phase4b2,indent=2));zz.writestr('review_sample.json',json.dumps(selected,ensure_ascii=False,indent=2))
(p/'phase4b2_policy_summary.json').write_text(json.dumps(phase4b2,indent=2))
