"""Licensed AMIGOS EEG/ECG/GSR research evaluation (participant-level splits).

Official dataset requires an approved institutional EULA. The package NEVER
bypasses access, downloads private resources, or redistributes raw observations.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from paper8_study.soft_ml import StandardizedLogistic
from scipy.io import loadmat
from scipy.signal import welch
from paper8_study.data import split_subjects,entropy

EXCLUDED={9,12,21,22,23,24,33}

def _get_1d_label(obj):
    arr=np.asarray(obj,dtype=float).reshape(-1)
    if len(arr)<2:return None
    # AMIGOS labels_selfassessment standard order:
    # [arousal, valence, dominance, liking, familiarity, ...]
    arousal=float(arr[0]);valence=float(arr[1])
    if not(np.isfinite(arousal) and np.isfinite(valence)):return None
    if not(1<=arousal<=9 and 1<=valence<=9):return None
    return arousal,valence

def _summarize_matrix(x, prefix, sf=128):
    x=np.asarray(x,dtype=float)
    x=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
    # Reshape to samples x channels with locked layout.
    if x.ndim!=2:raise ValueError('not 2-D')
    f,p=welch(x,fs=sf,nperseg=min(512,len(x)),axis=0)
    out={}
    for name,lo,hi in [('slow',.5,4),('theta',4,8),('alpha',8,12),('beta',13,30)]:
        mask=(f>=lo)&(f<hi)
        out[f'{prefix}_{name}']=float(np.log(np.mean(p[mask,:])+1e-12)) if np.any(mask) else -20.
    out[f'{prefix}_std']=float(np.log(np.mean(np.std(x,axis=0))+1e-12))
    out[f'{prefix}_range']=float(np.log(np.mean(np.percentile(x,90,axis=0)-np.percentile(x,10,axis=0))+1e-12))
    return out

def extract_amigos(root,trial_count=16):
    root=Path(root)
    files=sorted(root.glob('Data_Preprocessed_P*.mat'))
    if len(files)<12:raise FileNotFoundError('AMIGOS .mat files not found or too few subjects. Obtain approved EULA access then place data_preprocessed files under --amigos-dir.')
    rows=[];subjects=[];invalid={}
    for file in files:
        name=file.stem
        try:pid=int(name.rsplit('P',1)[1])
        except (ValueError,IndexError):continue
        if pid in EXCLUDED:continue
        d=loadmat(file,verify_compressed_data_integrity=True)
        if 'joined_data' not in d or 'labels_selfassessment' not in d:
            invalid[name]='expected joined_data/labels_selfassessment';continue
        trials=d['joined_data'].reshape(-1)
        labels=d['labels_selfassessment'].reshape(-1)
        for j in range(min(trial_count,len(trials),len(labels))):
            v=_get_1d_label(labels[j])
            if v is None:continue
            raw=np.asarray(trials[j],dtype=float)
            if raw.ndim!=2:continue
            if raw.shape[0] in (16,17) and raw.shape[1]>raw.shape[0]:raw=raw.T
            if raw.shape[1]<17 or raw.shape[0]<850:continue
            # Protocol: remove first 640 baseline samples, then use stimulus.
            samples=raw[640:,:17]
            if not np.all(np.isfinite(samples)):
                continue
            eeg=samples[:,:14];ecg=samples[:,14:16];gsr=samples[:,16:17]
            feats={**_summarize_matrix(eeg,'eeg'),
                   **_summarize_matrix(ecg,'ecg'),
                   **_summarize_matrix(gsr,'gsr')}
            rows.append({'subject_id':f'AMIGOS-P{pid:02d}',
                         'sample_id':f'AMIGOS-P{pid:02d}-trial{j+1:02d}',
                         'trial':j+1,'y':int(v[1]>=5),
                         'valence_score_self_report':float(v[1]),
                         'arousal_score_self_report':float(v[0]),
                         'scenario':'real_amigos_valence','evidence_type':'REAL_AMIGOS_EEG_ECG_GSR',**feats})
        subjects.append(pid)
    frame=pd.DataFrame(rows)
    if len(frame)<100 or frame.subject_id.nunique()<12:
        raise ValueError(f'Too few valid AMIGOS trials/subjects: {len(frame)} / {frame.subject_id.nunique() if len(frame) else 0}')
    frame=split_subjects(frame,seed=2206)
    info={'dataset':'AMIGOS approved institutional EULA; no automated download',
          'research_task':'self-reported trial valence >=5 (binary), not disease',
          'n_trials':len(frame),'n_subjects':int(frame.subject_id.nunique()),
          'train_subjects':int(frame[frame.split=='train'].subject_id.nunique()),
          'validation_subjects':int(frame[frame.split=='validation'].subject_id.nunique()),
          'test_subjects':int(frame[frame.split=='test'].subject_id.nunique()),
          'modalities':['EEG 14 channels','ECG 2 channels','GSR 1 channel'],
          'source_scope':'preprocessed joined_data. First 640 samples treated as baseline and excluded.',
          'missing_or_bad_files':invalid,
          'scientific_warning':'Frozen experiment fixture slots EEG, RET, MRI represent EEG, ECG, GSR mathematically. They do not assign retinal or anatomical MRI meaning to these sensors.'}
    return frame,info


def prepare_amigos_predictions(data):
    d=data.copy()
    tr=d['split']=='train';val=d['split']=='validation'
    details={}
    for name in ('eeg','ecg','gsr'):
        cols=[f'{name}_{x}' for x in ('slow','theta','alpha','beta','std','range')]
        X=d[cols].to_numpy(dtype=float)
        model=StandardizedLogistic(max_iter=150,class_weight='balanced',C=1.0)
        model.fit(X[tr],d.loc[tr,'y'].astype(int).to_numpy())
        probs=np.clip(model.predict_proba(X)[:,1],.0001,.9999)
        d[f'p_{name}']=probs
        av=X[tr].mean(axis=0);sd=X[tr].std(axis=0)+1e-5
        dist=np.mean(((X-av)/sd)**2,axis=1)
        ref=np.mean(((X[tr]-av)/sd)**2,axis=1)
        q90,q99=np.quantile(ref,[.90,.99])
        ood=np.clip((dist-q90)/(q99-q90+1e-10),0,1)
        d[f'ood_{name}']=ood
        d[f'q_{name}']=np.clip(1-.5*ood,.35,.99)
        yval=d.loc[val,'y'].astype(int).to_numpy();pv=probs[val]
        reliability=float(np.mean((pv>=.5).astype(int)==yval))
        d[f'r_{name}']=np.clip(reliability,.2,.99)
        details[name]={'train_n':int(tr.sum()),'validation_n':int(val.sum()),
                       'validation_accuracy_reliability_proxy':float(reliability),
                       'ood_train_quantiles':[float(q90),float(q99)]}
    d['pred_prob']=np.mean(d[['p_eeg','p_ecg','p_gsr']].to_numpy(dtype=float),axis=1)
    # ONLY generic native core input slots. Do not interpret 'RET' as retinal
    # physiology nor 'MRI' as imaging. See evidence scope in exported metadata.
    slots={'EEG':'eeg','RET':'ecg','MRI':'gsr'}
    def sources(row):
        return {slot:dict(probability=float(row[f'p_{view}']),quality=float(row[f'q_{view}']),
            reliability=float(row[f'r_{view}']),uncertainty=float(entropy(row[f'p_{view}'])),
            ood_score=float(row[f'ood_{view}']),availability=1) for slot,view in slots.items()}
    d['sources']=d.apply(sources,axis=1)
    details['modality_slot_map']=slots
    details['verification_warning']='Experimental generic 3-input fusion slots; clinically admissible mappings for EEG/ECG/GSR are NOT defined or validated.'
    return d,details
