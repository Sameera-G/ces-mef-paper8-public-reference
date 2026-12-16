"""Selective classification metrics: shared predictions, independent labels."""
from __future__ import annotations
import math
import hashlib
import numpy as np
import pandas as pd
from paper8_study.soft_ml import StandardizedLogistic

POLICIES = ('confidence', 'uncertainty', 'availability', 'reliability', 'ec', 'conflict', 'ses', 'fitted_ec_k_u')
TARGETS = (0.50, 0.70, 0.90)


def rank_indices(score, unique):
    """Deterministic descending score; outcome-independent SHA-256 tie break."""
    score = np.asarray(score, dtype=float)
    unique = np.asarray(unique, dtype=str)
    if score.shape[0] != unique.shape[0]:
        raise ValueError('score/id length mismatch')
    if not np.all(np.isfinite(score)):
        raise ValueError('nonfinite ranking scores')
    digest = np.array([int.from_bytes(hashlib.sha256(s.encode('utf8')).digest()[:8], 'big') for s in unique], dtype=np.uint64)
    return np.lexsort((digest, -score))


def aucg(err, score, unique):
    """Discrete AUGRC: trapezoidal area of generalized risk on [0,1].

    At k accepted, generalized risk = accepted errors / full N.
    Start at (0,0), interpolate successive accepted fractions; the
    all-failures maximum is exactly 0.5 under this finite-sample scheme.
    """
    order = rank_indices(score, unique)
    e = np.asarray(err, dtype=float)[order]
    n = len(e)
    if n == 0:
        raise ValueError('empty evaluation set')
    generalized_risk = np.cumsum(e) / n
    selective_risk = np.cumsum(e) / np.arange(1, n + 1)
    augrc=float((np.sum(generalized_risk)-0.5*generalized_risk[-1])/n)
    return {'augrc': augrc,
            'aurc': float(np.mean(selective_risk)),
            'error_auc': float(np.mean(e)),
            'rank_indices': order,
            'coverage': np.arange(1,n+1,dtype=float)/n,
            'selective_risk_curve': selective_risk,
            'generalized_risk_curve': generalized_risk}


def classify_errors(frame):
    y = frame['y'].astype(int).to_numpy()
    p = frame['pred_prob'].astype(float).to_numpy()
    if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError('pred_prob outside [0,1]')
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError('y must be binary independent labels')
    return (p>=.5).astype(int) != y


def fit_policy(val):
    """Fit only on independent validation labels, not on test labels."""
    feats = ['ec','conflict','predictive_entropy','availability','reliability']
    v = val.dropna(subset=feats+['pred_prob','y'])
    if len(v)<30 or len(np.unique((v['pred_prob']>=.5).astype(int).to_numpy() == v['y'].astype(int).to_numpy())) < 2:
        return None
    X = v[feats].to_numpy(dtype=float)
    correct = ((v['pred_prob'].to_numpy()>=.5).astype(int) == v['y'].to_numpy(dtype=int)).astype(int)
    model = StandardizedLogistic(C=0.1,max_iter=150)
    model.fit(X,correct)
    return model


def policy_scores(frame, trained=None):
    p = np.clip(frame['pred_prob'].to_numpy(dtype=float),0,1)
    ec = frame['ec'].to_numpy(dtype=float)
    k = frame['conflict'].to_numpy(dtype=float)
    r = frame['reliability'].to_numpy(dtype=float)
    n = frame['availability'].to_numpy(dtype=float)
    u = frame['predictive_entropy'].to_numpy(dtype=float)
    ses = frame['ses'].to_numpy(dtype=float)
    scores = {'confidence':np.maximum(p,1-p), 'uncertainty':1-u,
              'availability':n, 'reliability':r,'ec':ec,
              'conflict':1-k, 'ses':ses}
    for key in ('ablate_no_quality','ablate_no_reliability','ablate_no_ood'):
        if key in frame.columns:
            scores[key]=frame[key].to_numpy(dtype=float)
    if trained is not None:
        X=frame[['ec','conflict','predictive_entropy','availability','reliability']].to_numpy(dtype=float)
        scores['fitted_ec_k_u']=trained.predict_proba(X)[:,1]
    return scores


def compute_policy_comparisons(val, test, n_boot=250, seed=431):
    if len(val)==0 or len(test)==0:
        raise ValueError('validation and test must be nonempty')
    if set(val['subject_id']) & set(test['subject_id']):
        raise ValueError('LEAKAGE: subject appears in validation and test')
    val=val.copy().reset_index(drop=True)
    test=test.copy().reset_index(drop=True)
    if (val['sample_id'].duplicated().any() or test['sample_id'].duplicated().any()):
        raise ValueError('duplicate sample IDs')
    fitted=fit_policy(val)
    val_scores=policy_scores(val,fitted)
    test_scores=policy_scores(test,fitted)
    e_test=classify_errors(test).astype(float)
    e_val=classify_errors(val).astype(float)
    test_ids=test['sample_id'].astype(str).to_numpy()
    val_ids=val['sample_id'].astype(str).to_numpy()
    rows=[]; curve=[]; operating=[]
    for name in test_scores:
        r=aucg(e_test,test_scores[name],test_ids)
        rows.append({'policy':name,'augrc':r['augrc'],'aurc':r['aurc'],'test_error':r['error_auc'],
                     'test_n':len(test),'test_subjects':test['subject_id'].nunique()})
        for c,sel,gen in zip(r['coverage'],r['selective_risk_curve'],r['generalized_risk_curve']):
            curve.append({'policy':name,'coverage':float(c),'selective_risk':float(sel),'generalized_risk':float(gen)})
        # For an actual reporting operating point the threshold/rank score is
        # selected on validation WITHOUT TEST LABELS, and applied on locked test.
        for c in TARGETS:
            order_v=rank_indices(val_scores[name],val_ids)
            n_keep_v=max(1,int(math.ceil(c*len(val))))
            threshold=float(val_scores[name][order_v[n_keep_v-1]])
            # Include ties by deterministic fractional rank on test. Operating
            # target uses threshold, avoids test quantile choice.
            keep=np.asarray(test_scores[name])>=threshold
            actual=float(np.mean(keep))
            operating.append({'policy':name,'target_val_coverage':c,'val_threshold':threshold,
                              'test_coverage':actual, 'test_retained_n':int(sum(keep)),
                              'test_selective_error':float(np.mean(e_test[keep])) if np.any(keep) else float('nan'),
                              'test_accepted_error_count':int(sum(e_test[keep])) if np.any(keep) else 0,
                              'test_rejected_error_count':int(sum(e_test[~keep]))})
    # Cluster bootstrap for paired policy differences; resample WHOLE subjects.
    rng=np.random.default_rng(seed)
    subjects=test['subject_id'].unique().astype(str)
    idx_by={s:np.flatnonzero(test['subject_id'].astype(str).to_numpy()==s) for s in subjects}
    boots=[]
    n_boot=int(n_boot)
    if len(subjects)>=4 and n_boot>0:
        for b in range(n_boot):
            draws=rng.choice(subjects,size=len(subjects),replace=True)
            idx=np.concatenate([idx_by[str(s)] for s in draws])
            ids=np.array([f'{test_ids[j]}:draw{ii:05d}' for ii,j in enumerate(idx)])
            err=e_test[idx]
            for name in test_scores:
                boots.append({'bootstrap':b,'policy':name,'augrc':aucg(err,test_scores[name][idx],ids)['augrc']})
    out=pd.DataFrame(rows)
    if boots:
        B=pd.DataFrame(boots).pivot(index='bootstrap',columns='policy',values='augrc')
        for i,row in out.iterrows():
            vals=B[row['policy']].to_numpy()
            out.loc[i,'augrc_ci_low']=np.quantile(vals,.025)
            out.loc[i,'augrc_ci_high']=np.quantile(vals,.975)
        comparisons=[]
        for name in B:
            if name=='ses':continue
            v=(B['ses']-B[name]).to_numpy()
            comparisons.append({'comparison':f'ses_minus_{name}','mean_diff':float(np.mean(v)),
                                'ci_low':float(np.quantile(v,.025)), 'ci_high':float(np.quantile(v,.975)),
                                'negative_means_ses_better':True})
    else:
        comparisons=[]
    return out.sort_values('augrc').reset_index(drop=True),pd.DataFrame(curve),pd.DataFrame(operating),pd.DataFrame(comparisons)
