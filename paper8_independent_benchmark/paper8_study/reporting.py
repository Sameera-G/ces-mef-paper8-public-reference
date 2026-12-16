"""Print-quality vector plots and explicit evidence-labelled manuscript material."""
from __future__ import annotations
import json, textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS={'confidence':'Max probability','uncertainty':'Predictive entropy','availability':'Eligible-source fraction',
        'reliability':'Mean reliability','ec':'EC only','conflict':'Conflict only',
        'ses':'CES-MEF SES','fitted_ec_k_u':'Fitted combination',
        'ablate_no_quality':'Ablation: no quality',
        'ablate_no_reliability':'Ablation: no reliability',
        'ablate_no_ood':'Ablation: no OOD'}

def make_figures(overview,curves,op,folder,metadata):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600})
    fig,ax=plt.subplots(figsize=(7.1,4.2))
    for name in ['confidence','uncertainty','availability','reliability','ec','conflict','ses','fitted_ec_k_u']:
        d=curves[curves.policy==name]
        if d.empty:continue
        # All policies share the same frozen labels and predictions.
        ax.plot(d.coverage,d.selective_risk,label=LABELS.get(name,name),
                linewidth=2.2 if name=='ses' else 1.0,
                alpha=1 if name=='ses' else .8)
    ax.set(xlabel='Prediction coverage (accepted fraction)',ylabel='Selective error rate',
           title='Selective risk vs prediction coverage')
    ax.set_xlim(0,1.005);ax.grid(alpha=.22);ax.legend(fontsize=8,frameon=False,ncol=2)
    fig.tight_layout()
    fig.savefig(folder/'risk_coverage.png')
    fig.savefig(folder/'risk_coverage_600dpi.png',dpi=600)
    plt.close(fig)

    if any(x in set(curves.policy) for x in ('ablate_no_quality','ablate_no_reliability','ablate_no_ood')):
        fig,ax=plt.subplots(figsize=(7.0,3.9))
        for name in ('ses','ablate_no_quality','ablate_no_reliability','ablate_no_ood'):
            d=curves[curves.policy==name]
            if not d.empty:
                ax.plot(d.coverage,d.selective_risk,label=LABELS.get(name,name),
                        linewidth=2.2 if name=='ses' else 1.1)
        ax.set(xlabel='Prediction coverage (accepted fraction)',
               ylabel='Selective error rate',title='Controlled metadata ablations (same predictions)')
        ax.set_xlim(0,1.005);ax.grid(alpha=.22);ax.legend(frameon=False,fontsize=9)
        fig.tight_layout()
        fig.savefig(folder/'ablation_risk_coverage.png')
        fig.savefig(folder/'ablation_risk_coverage_600dpi.png',dpi=600)
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.0,3.8))
    bar=overview.sort_values('augrc',ascending=True)
    ax.barh([LABELS.get(x,x) for x in bar.policy],bar.augrc)
    if 'augrc_ci_low' in bar and bar.augrc_ci_low.notna().any():
        left=np.maximum(0,(bar.augrc-bar.augrc_ci_low).to_numpy())
        right=np.maximum(0,(bar.augrc_ci_high-bar.augrc).to_numpy())
        ax.errorbar(bar.augrc,[LABELS.get(x,x) for x in bar.policy],xerr=[left,right],fmt='none',ecolor='black',capsize=3)
    ax.set_xlabel('AUGRC (lower is better)')
    ax.set_title('Matched-prediction selective-reporting comparison')
    fig.tight_layout()
    fig.savefig(folder/'augrc_baselines.png')
    fig.savefig(folder/'augrc_baselines_600dpi.png',dpi=600)
    plt.close(fig)
    (folder/'PLOT_SCOPE.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')


def make_mri_plot(mri,folder):
    if mri.get('status')!='DEVELOPMENT_ONLY_DIAGNOSTIC':return
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.0,3.5))
    for key,label in [('EEG_development','EEG 64-D'),('MRI_development','MRI 25-D')]:
        v=np.asarray(mri[key]['singular_values'],dtype=float)
        ax.semilogy(np.arange(1,len(v)+1),np.maximum(v,1e-14),marker='.',label=label)
    ax.set(xlabel='Singular-value index',ylabel='Singular value (log scale)',
           title='HBN paired development representations — geometry only')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(folder/'hbn_latent_geometry_development_only.png');plt.close(fig)


def manuscript_tables(overview,operating,comparisons,folder,meta):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    lines=['% PAPER8 NEW EXPERIMENT: NOT PART OF THE PREVIOUS FROZEN RESULTS',
           '% DO NOT INCLUDE THIS TABLE UNTIL ORIGINAL CORE HASH, DATA LICENSE,',
           '% PARTICIPANT SPLITS, METRICS AND EXPERIMENT STATUS ARE VERIFIED.',
           '\\begin{table*}[t]',
           '\\centering',
           '\\caption{Independent-outcome selective-reporting comparison with one fixed prediction per case. Lower AUGRC indicates fewer undetected errors on average. This table must be interpreted within the stated dataset and model scope.}',
           '\\label{tab:paper8_new_benchmark}',
           '\\begin{tabular}{lrrrr}',
           '\\hline',
           'Reporting score & AUGRC & 95\\% CI low & 95\\% CI high & Test subjects \\\\',
           '\\hline']
    for r in overview.itertuples():
        label=LABELS.get(r.policy,r.policy).replace('_','\\_')
        lo=getattr(r,'augrc_ci_low',float('nan'));hi=getattr(r,'augrc_ci_high',float('nan'))
        fmt=lambda z:f'{z:.4f}' if np.isfinite(z) else '--'
        lines.append(f'{label} & {r.augrc:.4f} & {fmt(lo)} & {fmt(hi)} & {r.test_subjects} \\\\')
    lines+=['\\hline','\\end{tabular}','\\end{table*}']
    (folder/'NEW_COMPARISON_TABLE_DRAFT.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    pts=operating[operating.policy.isin(['ses','confidence','ec','fitted_ec_k_u'])]
    pts.to_csv(folder/'NEW_OPERATING_POINTS_DRAFT.csv',index=False)
    notes='''This is a NEW independent-outcome benchmark, not a replay of the original Paper 8 controlled tables.
The shared prediction is deliberately held fixed; only reporting scores differ.
No patient-level neurological diagnosis or full evidential-head superiority is tested.
All real-data comparisons use subject-wise splits; thresholds come from validation only.
Plot PDFs are vector diagrams; label and source provenance must accompany publication.
The parameterized native adapter must pass the known frozen three-source replay.
The code never uses an ECG/facial/EEG view as a clinically validated retinal/MRI source.
Check the accompanying status.json before using any value in a paper.
'''
    (folder/'MANUSCRIPT_INTERPRETATION_REQUIRED.txt').write_text(notes,encoding='utf8')


def dashboard_export(test,folder,status):
    """Only aggregate examples, not individual patient-level data or therapy rules."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if len(test)==0:return
    # Pick ONE mathematically consistent illustrative record; never mix medians
    # from different observations (that would break SES = EC (1-K)^delta).
    target=float(test['ses'].median())
    row=test.iloc[int(np.argmin(np.abs(test['ses'].to_numpy(dtype=float)-target)))]
    ec=float(row['ec']);ses=float(row['ses']);conflict=float(row['conflict'])
    if abs(ses-ec*(1-conflict))>2e-5:
        raise ValueError('Refusing inconsistent dashboard values')
    payload={'experiment_status':status,'source':'EXPERIMENT_AGGREGATE_NOT_PATIENT_DATA',
             'description':'One illustrative benchmark record selected by median SES; not a clinical dashboard case.',
             'ec':ec,'ses':ses,'conflict':conflict,'erp_percent':float(100*(1-ses)),
             'predictive_entropy':float(row['predictive_entropy']),
             'not_beta_uncertainty':True,
             'reporting_gate':'NOT_EVALUATED',
             'not_diagnostic':'ERP is a deterministic complement of SES, not risk, urgency or clinician responsibility.',
             'hrqol_status':'NOT_EVALUATED','clinical_actions_enabled':False}
    (folder/'dashboard_aggregate_demo.json').write_text(json.dumps(payload,indent=2),encoding='utf8')


def evidence_panel(scored,folder,scope):
    """Evidence-status visualizations; descriptions are nonclinical."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    t=scored[scored['split']=='test'].copy()
    if len(t)<3:return
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    if t['scenario'].nunique()>1:
        d=t.groupby('scenario')[['ec','ses','conflict','erp_percent']].mean()
        x=np.arange(len(d))
        fig,ax=plt.subplots(figsize=(7.1,3.8))
        ax.plot(x,d['ec'],marker='o',label='EC')
        ax.plot(x,d['ses'],marker='s',label='SES')
        ax.plot(x,d['conflict'],marker='^',label='Conflict K')
        ax.set_xticks(x,d.index,rotation=35,ha='right')
        ax.set(ylim=(0,1.05),ylabel='Mean evidence score',title=f'Evidence diagnostics across scenarios ({scope})')
        ax.grid(alpha=.22);ax.legend(frameon=False,ncol=3)
        fig.tight_layout();fig.savefig(folder/'evidence_status_by_scenario.png')
        fig.savefig(folder/'evidence_status_by_scenario_600dpi.png',dpi=600)
        plt.close(fig)
    # Exploratory association, NOT calibration or a validated risk score.
    err=(t['pred_prob'].to_numpy()>=.5).astype(int)!=t['y'].astype(int).to_numpy()
    t['error']=err.astype(int)
    t['erp_bin']=pd.cut(t['erp_percent'],bins=[-1e-6,20,40,60,80,100.0001],include_lowest=True)
    b=t.groupby('erp_bin',observed=False).agg(error_rate=('error','mean'),n=('error','size')).reset_index()
    b.to_csv(folder/'erp_bin_error_association_EXPLORATORY.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    ax.bar([str(x) for x in b.erp_bin],b.error_rate.fillna(0))
    ax.set(xlabel='ERP indicator bin (%)',ylabel='Observed error fraction (descriptive)',
           title='Exploratory error association — NOT clinically calibrated')
    ax.set_ylim(0,1);ax.tick_params(axis='x',rotation=18)
    for i,r in b.iterrows():ax.text(i,float(r.error_rate) if np.isfinite(r.error_rate) else 0,
            'n='+str(int(r.n)),ha='center',va='bottom',fontsize=8)
    fig.tight_layout();fig.savefig(folder/'erp_vs_error_exploratory.png')
    fig.savefig(folder/'erp_vs_error_exploratory_600dpi.png',dpi=600)
    plt.close(fig)
