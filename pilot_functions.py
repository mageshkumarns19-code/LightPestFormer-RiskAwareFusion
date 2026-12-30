# Pure CPU pilot routines (no network, no test data).
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, log_loss
import warnings
from sklearn.exceptions import ConvergenceWarning

def partition_validation(y, forced_fit, seed=42):
    rng=np.random.default_rng(seed)
    fit=[]; tune=[]; hold=[]
    forced_fit=set(map(int,forced_fit))
    if not forced_fit.issubset(set(range(len(y)))): raise ValueError('Invalid smoke sample indices')
    for c in np.unique(y):
        ids=np.flatnonzero(y==c)
        if len(ids)<5: raise ValueError(f'Too few validation rows for class {c}')
        mandatory=sorted(set(ids)&forced_fit)
        rest=rng.permutation([i for i in ids if i not in forced_fit])
        nf=max(len(mandatory),int(.6*len(ids))); nt=max(1,int(.2*len(ids)))
        if nf+nt>=len(ids): raise ValueError('Cannot allocate all forced fitting examples and retain tune/holdout')
        remaining=nf-len(mandatory)
        fit.extend(mandatory+rest[:remaining].tolist())
        tune.extend(rest[remaining:remaining+nt].tolist())
        hold.extend(rest[remaining+nt:].tolist())
    a,b,c=[np.array(sorted(x),dtype=int) for x in (fit,tune,hold)]
    if not np.array_equal(np.sort(np.concatenate([a,b,c])),np.arange(len(y))):raise ValueError('Partition overlap or omission')
    if not forced_fit.issubset(set(a)):raise ValueError('Smoke example outside fit')
    if any(set(y[idx])!=set(y) for idx in (a,b,c)):raise ValueError('Partition missing class')
    return a,b,c

FEATURE_NAMES=['detector_confidence','crop_area_fraction','crop_width_fraction','crop_height_fraction',
               'global_max','crop_max','fusion_max','global_entropy','crop_entropy','fusion_entropy',
               'global_margin','crop_margin','fusion_margin','same_top1','js_divergence','crop_minus_global_max']

def feature_matrix(G,L,boxes,conf,side=224):
    def entropy(p): return -(p*np.log(np.clip(p,1e-12,1))).sum(1)/np.log(p.shape[1])
    def margin(p):
        t=np.partition(p,-2,axis=1)[:,-2:]
        return t[:,1]-t[:,0]
    def kl(a,b): return (a*(np.log(np.clip(a,1e-12,1))-np.log(np.clip(b,1e-12,1)))).sum(1)
    F=(G+L)/2
    w=np.maximum(0,boxes[:,2]-boxes[:,0])/side
    h=np.maximum(0,boxes[:,3]-boxes[:,1])/side
    X=np.column_stack([conf,w*h,w,h,G.max(1),L.max(1),F.max(1),entropy(G),entropy(L),entropy(F),
                       margin(G),margin(L),margin(F),(G.argmax(1)==L.argmax(1)).astype(float),
                       (kl(G,F)+kl(L,F))/2,L.max(1)-G.max(1)])
    if X.shape!=(len(G),len(FEATURE_NAMES)) or not np.isfinite(X).all():raise ValueError('Invalid routing features')
    return X

def fit_logistic(X,y,seed):
    est=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver='lbfgs',max_iter=2000,random_state=seed))
    # Reject an unconverged estimator rather than silently producing questionable results.
    with warnings.catch_warnings():
        warnings.filterwarnings('error',category=ConvergenceWarning)
        est.fit(X,y)
    return est

def model_parameters(est):
    sc,lr=est.steps[0][1],est.steps[1][1]
    return {'standard_scaler_mean':sc.mean_.tolist(),'standard_scaler_scale':sc.scale_.tolist(),
            'classes':lr.classes_.tolist(),'coef':lr.coef_.tolist(),'intercept':lr.intercept_.tolist(),
            'n_iter':lr.n_iter_.tolist(),'C':1.0,'solver':'lbfgs'}

def selection_accuracy(pred,y,tune):
    return float(np.mean(pred[tune]==y[tune]))

def choose_parameter(grid,predict,y,tune,conservative):
    scores=[{'parameter':float(t),'tune_top1_pct':100*selection_accuracy(predict(t),y,tune)} for t in grid]
    chosen=max(grid,key=lambda t:(selection_accuracy(predict(t),y,tune),conservative(t)))
    return chosen,scores

def route_by_scores(S,eligible,global_pred,crop_pred,fusion_pred,threshold):
    j=S.argmax(1)
    alt=np.where(j==0,crop_pred,fusion_pred)
    chosen=eligible&(S.max(1)>threshold)
    return np.where(chosen,alt,global_pred), np.where(chosen,np.where(j==0,'crop','equal_fusion'),'global')

def paired_ci(delta,draws):
    # Same bootstrap resampling rows for every method comparison.
    boot=delta[draws].mean(axis=1)*100
    return [float(x) for x in np.quantile(boot,[.025,.975])]

def metric_row(name,pred,y,gp,cmp,draws,nclasses):
    a=(pred==y); b=(gp==y); c=(cmp==y)
    d=a.astype(np.int8)-b.astype(np.int8); dc=a.astype(np.int8)-c.astype(np.int8)
    ci=paired_ci(d,draws); cc=paired_ci(dc,draws)
    return {'method':name,'n':len(y),'top1_pct':100*float(a.mean()),
            'macro_f1_pct':100*float(f1_score(y,pred,labels=np.arange(nclasses),average='macro',zero_division=0)),
            'balanced_accuracy_pct':100*float(balanced_accuracy_score(y,pred)),
            'corrected_vs_global':int((a&~b).sum()),'corrupted_vs_global':int((~a&b).sum()),
            'gain_vs_global_pp':100*float(d.mean()),'gain_vs_global_ci95_low_pp':ci[0],'gain_vs_global_ci95_high_pp':ci[1],
            'gain_vs_tune_selected_reference_pp':100*float(dc.mean()),
            'gain_vs_reference_ci95_low_pp':cc[0],'gain_vs_reference_ci95_high_pp':cc[1]}

def run_pilot(G,L,boxes,conf,valid,eligible,Y,parts,seed=42,nboot=2000,min_events=10):
    fit,tune,hold=parts
    if not np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(Y))):raise ValueError('Invalid partition assignment')
    if not np.array_equal(G[~eligible],L[~eligible]):raise ValueError('Fallback must equal global')
    if np.any(eligible&~valid):raise ValueError('Reduced crop without valid detection')
    X=feature_matrix(G,L,boxes,conf)
    F=(G+L)/2
    gp,lp,fp=(x.argmax(1) for x in (G,L,F))
    baseline={'global_only':gp,'crop_with_fallback':lp,
              'max_classifier_confidence':np.where(eligible&(L.max(1)>G.max(1)),lp,gp),
              'equal_fusion':fp}
    grid_conf=[.25,.35,.5,.6,.7,.8,.9,1.01]
    cl=lambda t:np.where(eligible&(conf>=t),lp,gp)
    dt,dt_grid=choose_parameter(grid_conf,cl,Y,tune,lambda t:t)
    baseline['detector_confidence_routing']=cl(dt)
    fixed=lambda w:((1-w)*G+w*L).argmax(1)
    wt,wt_grid=choose_parameter([0.,.25,.5,.75,1.],fixed,Y,tune,lambda t:-t)
    baseline['tuned_fixed_fusion']=fixed(wt)
    pred=dict(baseline)
    route_choices={}
    models={}; q={}; states={}; event_fit={}; model_issues={}
    fit_active=fit[eligible[fit]]
    for name,p in [('crop',lp),('fusion',fp)]:
        t=(p==Y).astype(int)-(gp==Y).astype(int)
        states[name]=t
        event_fit[name]={str(k):int((t[fit_active]==k).sum()) for k in (-1,0,1)}
        if min(event_fit[name].values())<min_events:
            model_issues['recognition_gain']=f'Insufficient fit correction/neutral/corruption events: {event_fit}'
    margin_grid=[0.,.01,.025,.05,.1,.2,.5,1.]
    tune_grids={'detector_confidence':dt_grid,'fixed_fusion_weight':wt_grid}
    selected={'detector_threshold':float(dt),'fixed_fusion_weight':float(wt)}
    # Competitor: ordinary supervised prediction of correctness in each view using the same features,
    # data, regression family, regularisation and candidate actions.
    direct={}
    if len(fit_active)==0 or any(len(np.unique((p[fit_active]==Y[fit_active]).astype(int)))!=2 for p in (gp,lp,fp)):
        model_issues['direct_correctness_router']='Insufficient fit labels for binary logistic regression'
    else:
        try:
            for name,p in [('global',gp),('crop',lp),('fusion',fp)]:
                est=fit_logistic(X[fit_active],(p[fit_active]==Y[fit_active]).astype(int),seed)
                direct[name]=est.predict_proba(X)[:,list(est[-1].classes_).index(1)]
                models['direct_'+name]=model_parameters(est)
            S=np.column_stack([direct['crop']-direct['global'],direct['fusion']-direct['global']])
            droute=lambda t:route_by_scores(S,eligible,gp,lp,fp,t)[0]
            dm,dm_grid=choose_parameter(margin_grid,droute,Y,tune,lambda t:t)
            pred['direct_correctness_router'],route_choices['direct_correctness_router']=route_by_scores(S,eligible,gp,lp,fp,dm)
            selected['direct_correctness_margin']=float(dm);tune_grids['direct_correctness_margin']=dm_grid
        except ConvergenceWarning:
            model_issues['direct_correctness_router']='Fit did not converge'
    # Proposed pilot: two three-outcome models; expected signed accuracy gain.
    if 'recognition_gain' not in model_issues:
        try:
            for name in ('crop','fusion'):
                est=fit_logistic(X[fit_active],states[name][fit_active],seed)
                q[name]=est.predict_proba(X)[:,[list(est[-1].classes_).index(k) for k in (-1,0,1)]]
                models['gain_'+name]=model_parameters(est)
            S=np.column_stack([q[k][:,2]-q[k][:,0] for k in ('crop','fusion')])
            groute=lambda t:route_by_scores(S,eligible,gp,lp,fp,t)[0]
            gm,gm_grid=choose_parameter(margin_grid,groute,Y,tune,lambda t:t)
            pred['recognition_gain'],route_choices['recognition_gain']=route_by_scores(S,eligible,gp,lp,fp,gm)
            selected['recognition_gain_margin']=float(gm);tune_grids['recognition_gain_margin']=gm_grid
        except ConvergenceWarning:
            model_issues['recognition_gain']='Fit did not converge'
    # Preselect comparator on tune only; tie breaks in favour of earlier/simpler methods.
    baseline_names=[k for k in pred if k!='recognition_gain']
    reference=max(baseline_names,key=lambda k:selection_accuracy(pred[k],Y,tune))
    tune_scores={k:100*selection_accuracy(v,Y,tune) for k,v in pred.items()}
    # Freeze selection before evaluating internal holdout.
    rng=np.random.default_rng(seed+1000)
    draws=rng.integers(0,len(hold),size=(nboot,len(hold)),dtype=np.int32)
    metrics=pd.DataFrame([metric_row(k,p[hold],Y[hold],gp[hold],pred[reference][hold],draws,G.shape[1]) for k,p in pred.items()])
    h_active=hold[eligible[hold]]
    diagnostics={}
    if len(h_active):
        for name in ('crop','fusion'):
            if name in q:
                label=(states[name][h_active]+1).astype(int)
                prob=q[name][h_active]
                diagnostics[name]={'n':len(h_active),'multiclass_brier':float(np.mean(np.sum((prob-np.eye(3)[label])**2,1))),
                                   'multiclass_nll':float(log_loss(label,prob,labels=[0,1,2])),
                                   'observed_outcome_counts':{str(k):int((states[name][h_active]==k).sum()) for k in (-1,0,1)},
                                   'mean_predicted_gain':float(np.mean(prob[:,2]-prob[:,0])),
                                   'mean_observed_gain':float(np.mean(states[name][h_active]))}
    categories=np.where(eligible,'reduced_crop',np.where(valid,'full_frame','no_valid_crop'))
    subset=[]
    for cat in ('reduced_crop','full_frame','no_valid_crop'):
        ii=hold[categories[hold]==cat]
        if len(ii):
            for k,p in pred.items():
                a=p[ii]==Y[ii];g=gp[ii]==Y[ii]
                subset.append({'category':cat,'method':k,'n':len(ii),'top1_pct':100*float(a.mean()),
                               'corrected':int((a&~g).sum()),'corrupted':int((~a&g).sum()),'gain_pp':100*float((a.astype(int)-g.astype(int)).mean())})
    oracle_correct=np.logical_or.reduce([gp[hold]==Y[hold],lp[hold]==Y[hold],fp[hold]==Y[hold]])
    info={'status':'PASS' if 'recognition_gain' in pred and 'direct_correctness_router' in pred else 'INCONCLUSIVE',
          'partition_sizes':dict(zip(['fit','tune','internal_holdout'],map(len,parts))),
          'eligible_fit':len(fit_active),'eligible_internal_holdout':len(h_active),'gain_fit_event_counts':event_fit,
          'model_issues':model_issues,'selected_parameters':selected,'tune_grid_scores':tune_grids,
          'tune_method_top1_pct':tune_scores,'reference_selected_on_tune':reference,
          'gain_probability_diagnostics_internal_holdout':diagnostics,
          'oracle_top1_pct_diagnostic_only':100*float(oracle_correct.mean()),'feature_names':FEATURE_NAMES,
          'bootstrap_replicates':nboot,'bootstrap_type':'paired IID image resampling; not model-seed uncertainty',
          'holdout_route_counts':{k:{j:int(np.sum(v[hold]==j)) for j in ('global','crop','equal_fusion')} for k,v in route_choices.items()},
          'exploratory_only':True}
    return metrics,pd.DataFrame(subset),info,pred,q,route_choices,models,direct
