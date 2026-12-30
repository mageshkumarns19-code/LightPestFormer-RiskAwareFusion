"""Development-only ablations from the verified Phase 3E output ZIP.
Usage: python Phase4A_Cached_Ablation.py "Phase3E-Results.zip" --out ablation_results
No test images or Phase 3E internal holdout predictions/labels are used for analysis.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning
import warnings

FEATURES=['detector_confidence','crop_area_fraction','crop_width_fraction','crop_height_fraction',
          'global_max','crop_max','fusion_max','global_entropy','crop_entropy','fusion_entropy',
          'global_margin','crop_margin','fusion_margin','same_top1','js_divergence','crop_minus_global_max']
def features(G,L,boxes,conf):
    F=(G+L)/2
    ent=lambda p:-(p*np.log(np.clip(p,1e-12,1))).sum(1)/np.log(p.shape[1])
    def mar(p):
        t=np.partition(p,-2,axis=1)[:,-2:];return t[:,1]-t[:,0]
    def kl(a,b):return (a*(np.log(np.clip(a,1e-12,1))-np.log(np.clip(b,1e-12,1)))).sum(1)
    w=np.maximum(0,boxes[:,2]-boxes[:,0])/224;h=np.maximum(0,boxes[:,3]-boxes[:,1])/224
    return np.column_stack([conf,w*h,w,h,G.max(1),L.max(1),F.max(1),ent(G),ent(L),ent(F),
                            mar(G),mar(L),mar(F),(G.argmax(1)==L.argmax(1)).astype(float),
                            (kl(G,F)+kl(L,F))/2,L.max(1)-G.max(1)])
def fit_predict(kind,X,correct,active,fit,apply):
    fit=fit[active[fit]]
    out=[]
    if kind=='direct':
        q=[]
        for j in range(3):
            est=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=2000,random_state=42))
            est.fit(X[fit],correct[fit,j]);q.append(est.predict_proba(X[apply])[:,list(est[-1].classes_).index(1)])
        return np.column_stack([q[1]-q[0],q[2]-q[0]])
    for j in (1,2):
        t=correct[fit,j]-correct[fit,0]
        if kind=='ridge':
            est=make_pipeline(StandardScaler(),Ridge(alpha=1.))
            est.fit(X[fit],t);out.append(np.clip(est.predict(X[apply]),-1,1))
        else:
            if min(np.sum(t==k) for k in (-1,0,1))<10:raise ValueError('Insufficient outcomes in fitting fold')
            est=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=2000,random_state=42))
            est.fit(X[fit],t)
            q=est.predict_proba(X[apply]);cls=list(est[-1].classes_);out.append(q[:,cls.index(1)]-q[:,cls.index(-1)])
    return np.column_stack(out)
def route(scores,active,p,margin):
    j=scores.argmax(1);use=active&(scores.max(1)>margin)
    chosen=np.where(use,j+1,0)
    return p[np.arange(len(p)),chosen],chosen
def main(path,out):
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failure')
        summary=json.loads(z.read('phase3e/pilot_summary.json'))
        pr=z.read('phase3e/pilot_partitions.csv')
        assert summary['status']=='PASS' and hashlib.sha256(pr).hexdigest()==summary['partition_sha256']
        assert summary['partition_sha256']=='ab82bc4d5ec0319576792ab9e861e5f60f6342c1f34a478856770b982d6c09cb'
        # Confirm membership then immediately subset to development rows only; analysis never uses holdout rows.
        with np.load(io.BytesIO(z.read('phase3e/frozen_validation_probabilities.npz')),allow_pickle=False) as a:
            part=a['partition'];mask=np.isin(part,['fit','tune'])
            assert (part=='fit').sum()==9268 and (part=='tune').sum()==3033 and (part=='internal_holdout').sum()==3276
            G,L,Y,boxes,conf,active=[a[k][mask] for k in ('global_prob','local_or_fallback_prob','y','boxes','detector_confidence','reduced_crop')]
            names=a['classes'];part=part[mask]
    assert len(Y)==12301 and len(names)==204 and np.array_equal(G[~active],L[~active])
    assert all(p.shape==(len(Y),204) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5) for p in (G,L))
    X=features(G,L,boxes,conf);P=np.column_stack([G.argmax(1),L.argmax(1),((G+L)/2).argmax(1)])
    C=(P==Y[:,None]).astype(int);fit=np.flatnonzero(part=='fit');tune=np.flatnonzero(part=='tune')
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(X[fit],Y[fit]))
    # These ablations are explicitly exploratory and were specified before running this script.
    specs=[('three_outcome_all','gain',list(range(16))),
           ('without_detector_geometry','gain',list(range(4,16))),
           ('without_uncertainty','gain',list(range(4))+list(range(13,16))),
           ('without_disagreement','gain',list(range(13))),
           ('detector_geometry_only','gain',list(range(4))),
           ('uncertainty_only','gain',list(range(4,13))),
           ('signed_ridge_all','ridge',list(range(16))),
           ('direct_correctness_all','direct',list(range(16)))]
    grid=[0,.01,.025,.05,.1,.2,.5,1.]
    rows=[]
    def row(name,pred,action,margin,oof,columns,kind):
        a=pred==Y[tune];g=P[tune,0]==Y[tune]
        rows.append(dict(method=name,kind=kind,feature_count=len(columns),feature_names=';'.join(FEATURES[i] for i in columns),
             margin=margin,fit_oof_top1_pct=oof,reused_tune_top1_pct=100*a.mean(),
             reused_tune_macro_f1_pct=100*f1_score(Y[tune],pred,labels=np.arange(204),average='macro',zero_division=0),
             corrected=int((a&~g).sum()),corrupted=int((~a&g).sum()),gain_pp=100*(a.astype(int)-g.astype(int)).mean(),
             routed=int((action>0).sum())))
    for name,kind,cols in specs:
        f=X[:,cols];S=np.empty((len(fit),2))
        for tr,va in folds:
            with warnings.catch_warnings():
                warnings.filterwarnings('error',category=ConvergenceWarning)
                S[va]=fit_predict(kind,f,C,active,fit[tr],fit[va])
        margin=max(grid,key=lambda th:(np.mean(route(S,active[fit],P[fit],th)[0]==Y[fit]),th))
        oof=100*np.mean(route(S,active[fit],P[fit],margin)[0]==Y[fit])
        scores=fit_predict(kind,f,C,active,fit,tune)
        pred,action=route(scores,active[tune],P[tune],margin)
        row(name,pred,action,margin,oof,cols,kind)
        print(name,'OOF-selected margin',margin,'reused tune acc',round(rows[-1]['reused_tune_top1_pct'],4),flush=True)
    for name,j in [('global_only',0),('crop_fallback',1),('equal_fusion',2)]:
        row(name,P[tune,j],np.where(active[tune],j,0),None,None,[],'fixed')
    cf=np.where(active[tune]&(L[tune].max(1)>G[tune].max(1)),1,0)
    row('max_classifier_confidence',P[tune,cf],cf,None,None,[],'fixed')
    result=pd.DataFrame(rows)
    result.to_csv(out/'cached_ablation_results.csv',index=False)
    (out/'cached_ablation_summary.json').write_text(json.dumps({'status':'COMPLETE_EXPLORATORY','source_zip_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'phase3e_partition_sha256':summary['partition_sha256'],'fit_rows':len(fit),'reused_tuning_rows':len(tune),'holdout_rows_used':0,'test_rows_used':0,
        'folds':3,'seed':42,'margin_grid':grid,'model_regularization':'logistic C=1; Ridge alpha=1','sklearn':sklearn.__version__,'numpy':np.__version__,
        'limitations':['Previously reused validation tuning data; exploratory diagnostic only','Near-duplicate grouping unresolved','One frozen backbone/detector; no training seed conclusions','OOF folds stratified by class, not duplicate groups','No post hoc holdout evaluation']},indent=2))
    print(result[['method','margin','reused_tune_top1_pct','gain_pp','corrected','corrupted','routed']].round(3).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('zip',type=Path);ap.add_argument('--out',type=Path,default=Path('ablation_results'));args=ap.parse_args();main(args.zip,args.out)
