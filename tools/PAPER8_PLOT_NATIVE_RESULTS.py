#!/usr/bin/env python3
"""Regenerate a measured native-core risk-coverage figure and EEG subject audit.

Uses exported *fixed held-out* predictions; never trains or downloads a model.

Example:
 python PAPER8_PLOT_NATIVE_RESULTS.py --synthetic-risk synthetic/risk_coverage_points.csv \
   --eeg-risk eeg/risk_coverage_points.csv --eeg-rows eeg/evaluation_rows.csv --output-dir plots
"""
from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path


def augrc(errors, scores, ids):
    # Match the saved native benchmark: descending score and SHA256 tie break.
    import numpy as np
    score=np.asarray(scores,dtype=float)
    errors=np.asarray(errors,dtype=float)
    hashed=np.array([int.from_bytes(hashlib.sha256(str(s).encode('utf-8')).digest()[:8],'big')
                     for s in ids],dtype=np.uint64)
    order=np.lexsort((hashed,-score))
    arr=errors[order]
    n=len(arr)
    generalized=np.cumsum(arr)/n
    return float((generalized.sum()-.5*generalized[-1])/n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--synthetic-risk',required=True)
    p.add_argument('--eeg-risk',required=True)
    p.add_argument('--eeg-rows',required=True)
    p.add_argument('--output-dir',default='plots')
    a=p.parse_args()
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.eeg_rows);d=d[d.split=='test'].copy()
    if len(d)==0:raise ValueError('No held-out test rows in EEG CSV')
    rows=[]
    for sub,g in d.groupby('subject_id',sort=True):
        y=g.y.astype(int).to_numpy(); pr=g.pred_prob.to_numpy(dtype=float)
        errors=((pr>=.5).astype(int)!=y).astype(float)
        ids=g.sample_id.astype(str).to_numpy()
        conf=augrc(errors,np.maximum(pr,1-pr),ids)
        ses=augrc(errors,g.ses.to_numpy(dtype=float),ids)
        rows.append((sub,len(g),int(len(g)-errors.sum()),float(1-errors.mean()),conf,ses,ses-conf))
    with (out/'EEG_PER_SUBJECT_HOLDOUT_DIAGNOSTICS.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(('subject_id','n_trials','n_correct','accuracy','confidence_augrc','ses_augrc','ses_minus_confidence'))
        for row in rows:w.writerow([row[0],row[1],row[2]]+[f'{float(v):.10f}' for v in row[3:]])
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),sharex=True)
    labels={'confidence':'Predictive confidence','ses':'SES','fitted_ec_k_u':'Fitted metadata','availability':'Availability'}
    styles={'confidence':('-',2.0),'ses':('-',2.0),'fitted_ec_k_u':('--',1.3),'availability':(':',1.3)}
    for axis,filename,title in zip(axes,(a.synthetic_risk,a.eeg_risk),
                                   ('(a) Synthetic held-out cases','(b) Real EEG held-out trials')):
        data=pd.read_csv(filename)
        for key in ('confidence','ses','fitted_ec_k_u','availability'):
            vals=data.loc[data.policy==key].sort_values('coverage')
            if vals.empty:raise ValueError('Missing policy: '+key+' in '+filename)
            line,width=styles[key]
            axis.plot(np.r_[0.,vals.coverage.to_numpy()],np.r_[0.,vals.generalized_risk.to_numpy()],
                      line,lw=width,label=labels[key])
        axis.set(xlabel='Retained prediction coverage',ylabel='Generalized risk (accepted errors / N)',
                 title=title,xlim=(0,1.02),ylim=(0,0.54))
        axis.grid(alpha=.22);axis.tick_params(labelsize=8);axis.title.set_fontsize(9)
        axis.xaxis.label.set_size(8);axis.yaxis.label.set_size(8)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.03),
               ncol=4,frameon=False,fontsize=8)
    fig.subplots_adjust(bottom=.27,wspace=.31,top=.89)
    fig.savefig(out/'FIG_native_core_measured_risk_coverage.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(out/'FIG_native_core_measured_risk_coverage.png',dpi=220,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
    print('Saved measured figure and per-subject CSV to',out)
    print('EEG participants:',len(rows),'test trials:',len(d))

if __name__=='__main__':main()
