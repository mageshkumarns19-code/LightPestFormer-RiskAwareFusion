"""Metadata-only independent benchmark readiness; no downloads or inference."""
from pathlib import Path, PurePosixPath
import os,collections,hashlib
from PIL import Image

IP102_PAPER_COUNTS={'train':45095,'val':7508,'test':22619}

def mount_roots(base):
    base=Path(base)
    if not base.is_dir():return []
    out=[]
    for p in sorted(base.iterdir()):
        if not p.is_dir():continue
        if p.name in ('datasets','notebooks','models'):
            out.extend(x for x in sorted(p.glob('*/*')) if x.is_dir())
        else:out.append(p)
    return out

def discover_metadata(root,max_dirs=2000):
    """Limit metadata traversal; do not enumerate the contents of known image directories."""
    split_dirs=[];class_files=[];annotation_dirs=[];image_dirs=[];seen=0;truncated=False
    for parent,dirs,files in os.walk(root):
        seen+=1
        if seen>max_dirs:truncated=True;break
        p=Path(parent);names={x.lower():x for x in files}
        if all(x in names for x in ('train.txt','val.txt','test.txt')):
            split_dirs.append(p)
        if 'classes.txt' in names:class_files.append(p/names['classes.txt'])
        for d in dirs:
            if d.lower() in ('images','image','jpegimages','classification_images'):
                image_dirs.append(p/d)
            if d.lower() in ('annotations','labels','bounding_boxes','xml','detection'):
                annotation_dirs.append(p/d)
        dirs[:]=[d for d in dirs if d.lower() not in ('images','image','jpegimages','classification_images','annotations','labels','bounding_boxes','xml') and not d.isdigit()]
    return {'split_dirs':split_dirs,'class_files':class_files,'annotation_dirs':annotation_dirs,'image_dirs':image_dirs,'scan_truncated':truncated}

def parse_split_list(path):
    records=[]
    with Path(path).open(encoding='utf-8-sig') as f:
        for line,text in enumerate(f,1):
            t=text.strip()
            if not t:continue
            fields=t.rsplit(None,1)
            if len(fields)!=2:raise ValueError(f'{path.name}:{line}: expected relative image path and integer label')
            rel=fields[0].replace(chr(92),'/')
            p=PurePosixPath(rel)
            if p.is_absolute() or '..' in p.parts or ':' in rel or not p.name:raise ValueError('Unsafe/non-relative path in split file')
            records.append((str(p),int(fields[1])))
    if not records:raise ValueError('Empty split list')
    return records

def ip102_inventory(mounts,root_override='',split_override='',image_override='',class_override=''):
    """Checks official-style metadata structure, not identity/provenance or independence."""
    if root_override:roots=[Path(root_override)]
    else:roots=[p for p in mounts if 'ip102' in p.name.lower().replace('-','').replace('_','')]
    if not roots:return {'status':'NOT_ATTACHED_OR_NOT_DISCOVERED','next_action':'Attach IP102 v1.1 from a documented source; set IP102_ROOT if mount name is different.'}
    if len(roots)!=1:return {'status':'AMBIGUOUS_INPUT','candidate_roots':[str(p) for p in roots],'next_action':'Set IP102_ROOT to one exact mounted copy.'}
    root=roots[0]
    if not root.is_dir():return {'status':'ROOT_NOT_FOUND','root':str(root)}
    meta=discover_metadata(root)
    out={'root':str(root),'metadata_scan_truncated':meta['scan_truncated'],'split_dir_candidates':[str(p) for p in meta['split_dirs']],
         'class_file_candidates':[str(p) for p in meta['class_files']],'annotation_dir_candidates_unverified':[str(p) for p in meta['annotation_dirs']],
         'reference_counts_CVPR2019':IP102_PAPER_COUNTS,'reference_source':'https://openaccess.thecvf.com/content_CVPR_2019/papers/Wu_IP102_A_Large-Scale_Benchmark_Dataset_for_Insect_Pest_Recognition_CVPR_2019_paper.pdf',
         'release_source':'https://github.com/xpwu95/IP102'}
    choices=[Path(split_override)] if split_override else meta['split_dirs']
    if len(choices)!=1:return {**out,'status':'OFFICIAL_STYLE_SPLIT_LISTS_MISSING_OR_AMBIGUOUS','next_action':'Supply exact IP102_SPLIT_DIR containing train.txt, val.txt, test.txt.'}
    splitdir=choices[0]
    try:
        files={s:splitdir/f'{s}.txt' for s in ('train','val','test')}
        listings={s:parse_split_list(f) for s,f in files.items()}
        counts={s:len(v) for s,v in listings.items()}
        labels={s:sorted({y for _,y in v}) for s,v in listings.items()}
        unique_labels=sorted(set(x for ls in labels.values() for x in ls))
        index_base=0 if unique_labels==list(range(102)) else 1 if unique_labels==list(range(1,103)) else None
        rels=[r for v in listings.values() for r,_ in v]
        path_duplicates=len(rels)-len(set(rels))
        out.update(split_dir=str(splitdir),split_counts=counts,observed_class_counts={s:len(v) for s,v in labels.items()},
                   observed_class_id_base=index_base,declared_relative_path_repetitions=path_duplicates,
                   split_list_sha256={s:hashlib.sha256(f.read_bytes()).hexdigest() for s,f in files.items()})
        sample=[r for v in listings.values() for r,_ in v[:8]]
        candidates=[Path(image_override)] if image_override else [splitdir/'images',splitdir,root/'images',root,*meta['image_dirs']]
        found=[];seen=set()
        for p in candidates:
            if not p.is_dir():continue
            p=p.resolve()
            if p in seen:continue
            seen.add(p)
            if all((p/r).is_file() for r in sample):found.append(p)
        if len(found)!=1:return {**out,'status':'IMAGE_ROOT_MISSING_OR_AMBIGUOUS','image_root_candidates':[str(p) for p in found],'next_action':'Set IP102_IMAGE_DIR to the exact root relative to official list path entries.'}
        image_root=found[0];missing=0;bad=0;resolved=set();examples=[]
        for rel in rels:
            p=(image_root/rel).resolve()
            if not p.is_relative_to(image_root):bad+=1;continue
            if not p.is_file():
                missing+=1
                if len(examples)<10:examples.append(rel)
            else:resolved.add(str(p))
        out.update(image_root=str(image_root),missing_files=missing,unsafe_paths=bad,unique_resolved_paths=len(resolved),missing_examples=examples)
        class_candidates=[Path(class_override)] if class_override else meta['class_files']
        class_meta={'status':'MISSING_OR_AMBIGUOUS','candidates':[str(p) for p in class_candidates]}
        if len(class_candidates)==1 and class_candidates[0].is_file():
            p=class_candidates[0];lines=[l for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
            class_meta={'status':'PRESENT_UNVERIFIED_MAPPING','path':str(p),'nonempty_lines':len(lines),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        out['class_file']=class_meta
        # Only inspect training dimensions; do not decode test images or infer them.
        train=listings['train'];idx=sorted({(i*len(train))//24 for i in range(24)})
        dimensions=[];decode_errors=0
        for i in idx:
            try:
                with Image.open(image_root/train[i][0]) as im:dimensions.append(list(im.size))
            except Exception:decode_errors+=1
        out.update(train_dimension_sample=dimensions,train_header_sample_errors=decode_errors)
        ok=(counts==IP102_PAPER_COUNTS and index_base is not None and all(len(v)==102 for v in labels.values()) and path_duplicates==0 and missing==0 and bad==0 and len(resolved)==len(rels) and decode_errors==0 and class_meta.get('nonempty_lines')==102)
        out['status']='REFERENCE_STRUCTURE_MATCH_REVIEW_REQUIRED' if ok else 'STRUCTURE_MISMATCH_OR_VERSION_UNVERIFIED'
    except Exception as e:out.update(status='METADATA_CHECK_BLOCKED',error_type=type(e).__name__,error=str(e))
    out['independent_test_approved']=False
    out['remaining_gates']=['Verify actual source release and academic usage terms; document prior inspection status',
      'Verify class-file semantic index mapping (do not infer from count/base alone)',
      'Full byte/pixel/near duplicate and source-group audit within IP102 and against INSECT204 and detector training sources',
      'Verify detection annotation schema and membership independently; folder presence is not a box audit',
      'Preserve untouched official test; no classifier training/tuning/inference on it during development']
    return out

def optional_resource_inventory(mounts,override,hints):
    candidates=[Path(override)] if override else [p for p in mounts if any(h in p.name.lower().replace('_','').replace('-','') for h in hints)]
    return {'status':'CANDIDATE_MOUNTS_ONLY_UNVERIFIED' if candidates else 'NOT_CONFIRMED','candidates':[{'path':str(p),'is_directory':p.is_dir()} for p in candidates],
            'note':'Name or existence does not verify original raw provenance, source IDs, labels or detector training overlap.'}
