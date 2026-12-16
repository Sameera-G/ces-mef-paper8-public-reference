"""Independent-outcome controlled scenarios and public PhysioNet EEG features.

No patient labels or missingness metadata are inferred from SES.  For PhysioNet,
left/right electrode regions are TWO VIEWS OF ONE EEG, NOT TWO MODALITIES.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, os, re, time, urllib.error, urllib.request
import numpy as np
import pandas as pd
from paper8_study.soft_ml import StandardizedLogistic

PHYSIONET_URL='https://physionet.org/files/eegmmidb/1.0.0'

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def entropy(prob):
    p=np.clip(np.asarray(prob,dtype=float),1e-10,1-1e-10)
    return -(p*np.log(p)+(1-p)*np.log(1-p))/np.log(2)

def split_subjects(df,seed=1337):
    """Deterministic subject-level 60/20/20 split using NumPy only.

    Does not rely on scikit-learn DLLs. Fractions count unique subjects,
    never records; samples from a person cannot cross partitions.
    """
    df=df.copy().reset_index(drop=True)
    groups=df['subject_id'].astype(str).to_numpy()
    unique=np.unique(groups)
    if len(unique)<5:
        raise ValueError('At least five unique subjects needed for 3 splits')
    shuffled=np.random.default_rng(seed).permutation(unique)
    ntest=max(1,int(np.ceil(.20*len(unique))))
    test=set(shuffled[:ntest].tolist())
    development=shuffled[ntest:]
    local=np.random.default_rng(seed+1).permutation(development)
    nval=max(1,int(np.ceil(.25*len(local))))
    validation=set(local[:nval].tolist())
    train=set(local[nval:].tolist())
    if not train or not validation or not test:
        raise ValueError('Splitting created an empty partition')
    assert train.isdisjoint(validation) and test.isdisjoint(validation) and train.isdisjoint(test)
    df['split']=['test' if s in test else 'validation' if s in validation else 'train' for s in groups]
    return df


def synthetic(n=2400,seed=20261214):
    rng=np.random.default_rng(seed)
    result=[]
    modalities=('EEG','RET','MRI')
    for i in range(n):
        scenario=['nominal','random_missing','low_quality','high_conflict','redundant','ood','all_missing'][i%7]
        # Independent outcome generator; no SES or other policy score involved.
        z=rng.normal(0,1.3)
        y=int(rng.random()<sigmoid(z))
        sources={}; observations=[]
        common_noise=rng.normal(0,.35)
        for j,m in enumerate(modalities):
            available=int(rng.random()>.06)
            if scenario=='random_missing':available=int(rng.random()>.58)
            if scenario=='all_missing':available=0
            noise_scale={'nominal':.5,'random_missing':.5,'low_quality':1.9,'high_conflict':.65,
                         'redundant':.6,'ood':1.4,'all_missing':1.1}[scenario]
            local_z=z + rng.normal(0,noise_scale)+(common_noise if scenario=='redundant' else 0)
            if scenario=='high_conflict' and j==2:local_z=-z+rng.normal(0,.2)
            if scenario=='ood' and j==1:local_z+=rng.choice([-1,1])*2.4
            p=float(sigmoid(local_z))
            q=float(np.clip(1/(1+noise_scale*.45)+rng.normal(0,.04),.12,.99))
            if scenario=='low_quality':q*=.55
            r=float(np.clip(1/(1+noise_scale*.40)+rng.normal(0,.04),.15,.98))
            o=float(np.clip(.07+rng.normal(0,.03) + (.65 if scenario=='ood' and j==1 else 0),0,1))
            sources[m]={'probability':p,'quality':q,'reliability':r,'uncertainty':float(entropy(p)),
                        'ood_score':o,'availability':available}
            if available:observations.append(p)
        pred=float(np.mean(observations)) if observations else .5
        result.append({'sample_id':f'synthetic-{i:06d}','subject_id':f'syn-subject-{i:06d}',
                       'scenario':scenario,'y':y,'pred_prob':pred,'sources':sources,
                       'evidence_type':'SYNTHETIC_KNOWN_OUTCOME'})
    df=pd.DataFrame(result)
    return split_subjects(df,seed+7)


def http_download(url,path,retries=3):
    """Only public, official, allowlisted HTTPS host. Resume when possible."""
    from urllib.parse import urlparse
    if urlparse(url).scheme!='https' or urlparse(url).hostname not in {'physionet.org','www.physionet.org'}:
        raise ValueError('Refusing unapproved download host; only official PhysioNet HTTPS allowed here')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size>100_000:return path
    temp=path.with_suffix(path.suffix+'.part')
    last_exc=None
    for attempt in range(retries):
        try:
            existing=temp.stat().st_size if temp.exists() else 0
            req=urllib.request.Request(url,headers={'User-Agent':'CES-MEF-Paper8-Research/1.0',**({'Range':f'bytes={existing}-'} if existing else {})})
            with urllib.request.urlopen(req,timeout=120) as resp:
                code=resp.getcode()
                if existing and code!=206:
                    temp.unlink(missing_ok=True);existing=0
                with temp.open('ab' if existing and code==206 else 'wb') as f:
                    while True:
                        buf=resp.read(1024*1024)
                        if not buf:break
                        f.write(buf)
            if temp.stat().st_size<100_000:raise IOError('Downloaded file implausibly small')
            temp.replace(path)
            return path
        except (OSError,urllib.error.URLError,TimeoutError) as exc:
            last_exc=exc
            if attempt<retries-1:time.sleep(min(2**attempt,6))
    raise RuntimeError(f'Could not download {url}; retry later: {last_exc}')


def download_eeg(root,subject_ids,runs=(3,7,11)):
    paths=[]
    for s in subject_ids:
        for run in runs:
            fname=f'S{s:03d}R{run:02d}.edf'
            url=f'{PHYSIONET_URL}/S{s:03d}/{fname}'
            local=Path(root)/f'S{s:03d}'/fname
            paths.append(http_download(url,local))
    return paths


def extract_physionet_eeg(root,subjects,run_ids=(3,7,11),download=False):
    """Actual left/right fist execution labels from runs 3/7/11.

    'EEG-left-region' and 'EEG-right-region' are NOT independent instruments.
    Raw data remain on disk; only predeclared band-power features are used.
    """
    import mne
    root=Path(root)
    if download:download_eeg(root,subjects,run_ids)
    rows=[]; filenames=[]
    for s in subjects:
        for rid in run_ids:
            file=root/f'S{s:03d}'/f'S{s:03d}R{rid:02d}.edf'
            if not file.exists():raise FileNotFoundError(f'Missing {file}. Re-run with --download-eeg to acquire from PhysioNet.')
            filenames.append(file)
            raw=mne.io.read_raw_edf(str(file),preload=True,verbose=False)
            raw.pick(picks="eeg")
            raw.filter(8,30,verbose=False)
            events,event_id=mne.events_from_annotations(raw,verbose=False)
            if 'T1' not in event_id or 'T2' not in event_id:
                raise RuntimeError(f'Missing real movement labels T1/T2 in {file}; present={event_id}')
            epochs=mne.Epochs(raw,events,event_id={'T1':event_id['T1'],'T2':event_id['T2']},
                              tmin=.1,tmax=2.0,baseline=None,preload=True,verbose=False,reject_by_annotation=True)
            X=epochs.get_data()
            ys=(epochs.events[:,2]==event_id['T2']).astype(int)
            names=[ch.upper().replace('.','') for ch in epochs.ch_names]
            left=[ix for ix,ch in enumerate(names) if ch.startswith(('C3','FC3','CP3','C5','C1','FC1','CP1'))]
            right=[ix for ix,ch in enumerate(names) if ch.startswith(('C4','FC4','CP4','C6','C2','FC2','CP2'))]
            if len(left)<2 or len(right)<2:
                raise RuntimeError(f'Cannot locate distinct left/right sensor regions in {file}. Channels: {names}')
            from scipy.signal import welch
            sfreq=float(epochs.info['sfreq'])
            for k,(trial,label) in enumerate(zip(X,ys)):
                feats={}
                for name,ids in [('left',left),('right',right)]:
                    f,pxx=welch(trial[ids],fs=sfreq,nperseg=min(trial.shape[-1],256),axis=-1)
                    for band,lo,hi in [('alpha',8,12),('lowbeta',13,20),('highbeta',20,30)]:
                        mask=(f>=lo)&(f<hi)
                        feats[f'{name}_{band}']=float(np.log(np.mean(pxx[:,mask])+1e-12))
                    feats[f'{name}_variance']=float(np.log(np.mean(np.var(trial[ids],axis=-1))+1e-12))
                rows.append({'subject_id':f'S{s:03d}','sample_id':f'S{s:03d}-R{rid:02d}-trial{k:03d}',
                             'run':rid,'y':int(label),'scenario':'real_task','evidence_type':'REAL_EEG_TWO_SENSOR_VIEWS',**feats})
            del raw,epochs,X
    df=pd.DataFrame(rows)
    if df.empty:raise RuntimeError('No valid event epochs')
    df=split_subjects(df,seed=612)
    meta={'dataset':'PhysioNet EEG Motor Movement/Imagery v1.0.0', 'doi':'10.13026/C28G6P',
          'license':'ODC-By 1.0','runs':list(run_ids),'subject_count':len(set(subjects)),
          'source_files':len(filenames),'trial_count':len(df),'target':'T1 vs T2 actual movement',
          'modalities':'One EEG recording split into two sensor-region views; NOT multimodal clinical data.'}
    return df,meta


def prepare_eeg_predictions(df):
    """Fit heads only on training subjects, quality scaling on train, and
    one reliability estimate per view from validation subjects.
    """
    out=df.copy()
    train=out['split']=='train'; val=out['split']=='validation'
    if not train.any() or not val.any():raise RuntimeError('Cannot create EEG predictions without train/validation subject groups')
    metadata={'views':{}}
    for region in ('left','right'):
        cols=[f'{region}_{s}' for s in ('alpha','lowbeta','highbeta','variance')]
        model=StandardizedLogistic(max_iter=150,class_weight='balanced',C=1.0)
        model.fit(out.loc[train,cols].to_numpy(dtype=float),out.loc[train,'y'].astype(int).to_numpy())
        prob=model.predict_proba(out[cols].to_numpy(dtype=float))[:,1]
        out[f'p_{region}']=np.clip(prob,.0001,.9999)
        # Out-of-distribution distance fit on TRAINING ONLY (diagonal robust proxy).
        Xtrain=out.loc[train,cols].to_numpy(dtype=float)
        avg=Xtrain.mean(0);sd=Xtrain.std(0)+1e-6
        d=np.mean(((out[cols].to_numpy(dtype=float)-avg)/sd)**2,axis=1)
        dtrain=np.mean(((Xtrain-avg)/sd)**2,axis=1)
        q90=np.quantile(dtrain,.90);q99=np.quantile(dtrain,.99)
        ood=np.clip((d-q90)/(q99-q90+1e-8),0,1)
        out[f'ood_{region}']=ood
        out[f'q_{region}']=np.clip(1-.50*ood,.4,1)
        # Frozen reliability proxy is validation accuracy, not patient-calibrated r.
        yy=out.loc[val,'y'].astype(int).to_numpy();pv=out.loc[val,f'p_{region}'].to_numpy()
        rv=float(np.mean((pv>=.5).astype(int)==yy))
        out[f'r_{region}']=float(np.clip(rv,.2,.99))
        metadata['views'][region]={'train_n':int(train.sum()),'validation_n':int(val.sum()),
                                    'frozen_validation_accuracy_proxy':rv,'features':cols,
                                    'ood_train_quantiles':[float(q90),float(q99)]}
    out['pred_prob']=.5*(out['p_left']+out['p_right'])
    out['sources']=out.apply(lambda x:{
       'EEG':{'probability':float(x['p_left']),'quality':float(x['q_left']),
              'reliability':float(x['r_left']),'uncertainty':float(entropy(x['p_left'])),
              'ood_score':float(x['ood_left']),'availability':1},
       'RET':{'probability':float(x['p_right']),'quality':float(x['q_right']),
              'reliability':float(x['r_right']),'uncertainty':float(entropy(x['p_right'])),
              'ood_score':float(x['ood_right']),'availability':1}},axis=1)
    # Native original fixture uses EEG/RET placeholder names for its fixed test
    # admissibility matrix; they are SENSOR-REGION VIEWS in this benchmark.
    metadata['important_caveat']='Right-region EEG data are mapped to RET fixture slot for a two-view methodological test. This is NOT a retinal observation. No clinical admissibility is inferred.'
    return out,metadata
