def run():
    start=time.monotonic()
    report={'status':'STARTED','training_performed':False,'test_classification_performed':False,'input_files_modified':False,
            'independent_benchmark_approved':False,'approved_for_training':False,
            'limitations':['Hash candidates not confirmed duplicates; false negatives and positives remain.',
                'Cached INSECT204 fingerprints are from prepared 224x224 images, not native source images.',
                'Exact release/version/license and prior test use require confirmation.',
                'No annotation validity or actual detector training history verification.',
                'Center-square view is approximate; mixed native/center comparisons within external sources are not exhaustive.']}
    stage='reference_cache'
    try:
        mounts=mount_roots(INPUT)
        cache,ref=resolve_cache(mounts,CACHE_PATH,REFERENCE_PROOF['cache_csv_sha256'])
        if len(ref)!=REFERENCE_PROOF['rows'] or any(int(r['index'])!=i for i,r in enumerate(ref)):
            raise ValueError('Reference row coverage mismatch')
        if dict(collections.Counter(r['new_role'] for r in ref))!=REFERENCE_PROOF['role_counts']:
            raise ValueError('Reference role counts changed')
        for r in ref:r['dataset']='INSECT204'
        report.update(reference_cache=cache,reference_rows=len(ref),reference_csv_sha256=REFERENCE_PROOF['cache_csv_sha256'],allocation_sha256=REFERENCE_PROOF['allocation_sha256'])
        save_json('reference_verification.json',{'status':'PASS','cache_path':cache,**REFERENCE_PROOF})
        print('Pinned reference cache verified:',len(ref),'rows',flush=True)
        stage='ip102_path_resolution'
        root=IP102_ROOT.resolve();splitdir=Path(IP102_SPLIT_DIR).resolve() if IP102_SPLIT_DIR else root
        if not root.is_dir() or not splitdir.is_relative_to(root):raise ValueError('IP102 root/split directory missing or unsafe')
        rows,list_hashes=parse_lists(splitdir,IP102_LIST_HASHES,IP102_COUNTS)
        resolved,problems,paths=scan_paths(root,rows)
        cls=splitdir/'classes.txt';class_meta={'status':'MISSING'}
        if cls.is_file():
            raw=cls.read_bytes();lines=[x for x in raw.decode('utf-8-sig').splitlines() if x.strip()]
            class_meta={'status':'PRESENT_MAPPING_REVIEW_REQUIRED','sha256':sha(raw),'nonempty_lines':len(lines)}
            (OUT/'ip102_classes_source.txt').write_bytes(raw)
        paths.update(ip102_root=str(root),split_counts=IP102_COUNTS,split_list_sha256=list_hashes,class_file=class_meta,
                     status='PATHS_RESOLVED' if not problems and paths['aliased_rows']==0 else 'PATH_RESOLUTION_BLOCKED')
        save_json('ip102_path_report.json',paths)
        save_rows('ip102_path_problems.csv',problems,['dataset','split','label','listed_image','line','problem','candidate_count','candidates'])
        save_rows('ip102_resolved_manifest.csv.gz',[{k:v for k,v in r.items() if k!='_path'} for r in resolved])
        report['ip102_path_status']=paths['status'];report['ip102_resolved_rows']=len(resolved)
        print(json.dumps(paths,indent=2),flush=True)
        if paths['status']!='PATHS_RESOLVED':raise ValueError('IP102 image path mapping is incomplete or ambiguous')
        if class_meta.get('nonempty_lines')!=102:raise ValueError('IP102 class file missing or unexpected nonempty line count')
        stage='agropest_inventory'
        agro,agro_meta=inspect_agro(mounts,AGROPEST_ROOT)
        save_json('agropest_inventory.json',agro_meta);report['agropest_status']=agro_meta['status']
        newrows=resolved+agro
        print('Images to fingerprint:',len(newrows),'(IP102 + candidate AgroPest)',flush=True)
        stage='fingerprinting'
        new=[]
        for off in range(0,len(newrows),512):
            batch=newrows[off:off+512]
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                new.extend(pool.map(fingerprint,batch))
            if off%2048==0 or len(new)==len(newrows):
                print(f'Fingerprinted {len(new):,}/{len(newrows):,}; {(time.monotonic()-start)/60:.1f} min',flush=True)
        for i,r in enumerate(new,len(ref)):r['row_id']=i
        save_rows('external_fingerprints.csv.gz',new)
        errors=[r for r in new if r['error']];constant=[r for r in new if r.get('constant_image')]
        save_rows('fingerprint_errors.csv',errors,['row_id','dataset','split','relative_image','error'])
        save_rows('constant_images.csv',constant,['row_id','dataset','split','relative_image','width','height'])
        fp_summary={'rows':len(new),'by_dataset_and_split':dict(collections.Counter(r['dataset']+':'+r['split'] for r in new)),
                    'decode_errors':len(errors),'constant_images':len(constant),'status':'PASS' if not errors else 'DECODE_BLOCKED',
                    'fingerprint_csv_gz_sha256':sha((OUT/'external_fingerprints.csv.gz').read_bytes())}
        save_json('external_fingerprint_report.json',fp_summary);report['fingerprinting']=fp_summary
        if errors:raise ValueError('At least one external image could not be fingerprinted; review errors before screening.')
        stage='candidate_screen'
        edges,stats,complete,reason=candidates(ref,new,MAX_MATRIX_CHECKS,MAX_CANDIDATE_PAIRS)
        allrows=ref+new
        records=[pair_record(a,b,allrows,len(ref)) for a,b in sorted(edges)]
        pair_fields=['a','b','byte_equal','native_pixel_equal','center_pixel_equal','native_dhash_distance','native_phash_distance','center_dhash_distance','center_phash_distance']+[k+'_'+f for k in ['a','b'] for f in ['dataset','split','label','relative_image','new_role']]
        save_rows('overlap_candidate_pairs.csv.gz',records,pair_fields)
        components=component_flags(ref,new,edges)
        save_rows('external_candidate_components.csv.gz',components)
        kinds=collections.Counter(); exact=collections.Counter()
        for r in records:
            k=' | '.join(sorted([r['a_dataset']+':'+r['a_split'],r['b_dataset']+':'+r['b_split']]))
            kinds[k]+=1
            for f in ['byte_equal','native_pixel_equal','center_pixel_equal']:
                if r[f]:exact[f+' | '+k]+=1
        by_split={}
        for split in ['train','val','test']:
            rr=[r for r in components if r['dataset']=='IP102' and r['split']==split]
            by_split[split]={'images':len(rr),
                'candidate_component_size_gt_one':sum(r['component_size']>1 for r in rr),
                **{f:sum(r[f] for r in rr) for f in ['linked_insect204_any','linked_insect204_development','linked_agropest_any','linked_agropest_train','linked_ip102_train_or_val','linked_ip102_test']}}
        screen={'status':'SCREEN_COMPLETE_REVIEW_REQUIRED' if complete else 'PARTIAL_SCREEN_NOT_A_CLEARANCE',
                'complete':complete,'budget_reason':reason,'comparison_stats':stats,'candidate_pairs':len(edges),
                'candidate_pairs_by_dataset_split':dict(kinds),'exact_equality_pair_counts_nonexclusive':dict(exact),
                'ip102_component_flags_by_split':by_split,'agropest_screened':bool(agro),'reference_rows':len(ref),'external_rows':len(new)}
        save_json('overlap_screen_summary.json',screen)
        report.update(status='SCREEN_COMPLETE_REVIEW_REQUIRED' if complete else 'PARTIAL_SCREEN_NOT_A_CLEARANCE',screen=screen)
    except Exception as e:
        report.update(status='BLOCKED',blocked_stage=stage,error_type=type(e).__name__,error=str(e))
        print('AUDIT BLOCKED:',stage,type(e).__name__,str(e),flush=True)
    finally:
        report['elapsed_seconds']=time.monotonic()-start
        report['runtime']={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'pillow':PIL.__version__}
        save_json('phase4b1_summary.json',report)
        print(json.dumps(report,indent=2),flush=True)
    return report
report=run()
