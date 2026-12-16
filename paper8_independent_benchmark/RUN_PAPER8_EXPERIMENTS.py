#!/usr/bin/env python3
"""CES-MEF independent-outcome experiment runner (read-only original code).

COMMANDS:
 python RUN_PAPER8_EXPERIMENTS.py --mode preflight
 python RUN_PAPER8_EXPERIMENTS.py --mode synthetic --n-synthetic 2400
 python RUN_PAPER8_EXPERIMENTS.py --mode eeg --download-eeg --subjects 30
 python RUN_PAPER8_EXPERIMENTS.py --mode mri
 python RUN_PAPER8_EXPERIMENTS.py --mode all --download-eeg --subjects 30
 python RUN_PAPER8_EXPERIMENTS.py --mode demo --n-synthetic 500

No existing source, checkpoint or frozen output is modified. No patient diagnosis.
"""
from __future__ import annotations
import argparse, ast, copy, csv, hashlib, importlib, importlib.metadata, json, os, platform, sys, traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from paper8_study.native_bridge import NativeCESMEF,NativeInterfaceError,sha256
from paper8_study.data import synthetic,extract_physionet_eeg,prepare_eeg_predictions,entropy
from paper8_study.metrics import compute_policy_comparisons
from paper8_study.reporting import make_figures,make_mri_plot,manuscript_tables,dashboard_export,evidence_panel
from paper8_study.mri import assess_hbn,hbn_download_from_manifest

ROOT=Path.cwd()
KIT=Path(__file__).resolve().parent

def args_parser():
    p=argparse.ArgumentParser(description='CES-MEF independently scored comparison; never modifies frozen implementation.')
    p.add_argument('--mode',choices=['preflight','synthetic','eeg','mri','all','demo','eeg-data','amigos'],default='all')
    p.add_argument('--project-root',default='.',help='Windows CES-MEF root; where src/ces_mef exists')
    p.add_argument('--n-synthetic',type=int,default=2400)
    p.add_argument('--subjects',type=int,default=30,help='First N PhysioNet subjects (subset, 10..109); set higher for stronger results')
    p.add_argument('--amigos-dir',default='',help='Already licensed AMIGOS data_preprocessed folder')
    p.add_argument('--amigos-licensed',action='store_true',help='Confirm institutional EULA and participant access terms satisfied')
    p.add_argument('--download-eeg',action='store_true',help='Use public PhysioNet direct EDF file downloads; skip if already present')
    p.add_argument('--skip-eeg',action='store_true',help='With --mode all, skip optional EEG, MNE and SciPy until Windows dependency checks pass')
    p.add_argument('--download-hbn-manifest',default='',help='CSV with exact public URLs and paths, subject to license')
    p.add_argument('--allow-hbn-public-download',action='store_true')
    p.add_argument('--eeg-data-dir',default='',help='Optional downloaded EDF storage directory')
    p.add_argument('--hbn-latents',default='')
    p.add_argument('--hbn-metadata',default='')
    p.add_argument('--native-overrides',default=str(KIT/'native_adapter_overrides.json'))
    p.add_argument('--bootstrap',type=int,default=250)
    p.add_argument('--ablations',action='store_true')
    p.add_argument('--output-root',default='paper8_new_benchmark_outputs')
    return p.parse_args()


def evidence_status(path,status,notes,details=None):
    (path/'status.json').write_text(json.dumps({'status':status,'notes':notes,'details':details or {},
               'generated_at_utc':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf8')


def preflight(root,out,a):
    out.mkdir(parents=True,exist_ok=True)
    paths=[root/'src'/'ces_mef'/'fusion'/'core_v1.py',root/'src'/'ces_mef'/'fusion'/'contracts.py',
           root/'tests'/'test_fusion_core_v1.py']
    details={'project_root':str(root),'python':sys.version,'platform':platform.platform(),
             'native_files':{str(x.relative_to(root)):{'exists':x.exists(),
                          'sha256':sha256(x) if x.exists() else None} for x in paths},
             'override_path':str(a.native_overrides),'subjects_requested':a.subjects,
             'mri_existing':bool((root/'outputs'/'hbn_paired_latents_v1'/'hbn_paired_eeg_mri_latents_v1.npz').exists()),
             'package_versions':{}}
    for mod in ['numpy','pandas','scikit-learn','matplotlib','mne','scipy']:
        try:details['package_versions'][mod]=importlib.metadata.version(mod)
        except importlib.metadata.PackageNotFoundError:details['package_versions'][mod]='NOT_INSTALLED'
    structure={}
    for fname in paths:
        if not fname.is_file():continue
        try:
            tr=ast.parse(fname.read_text(encoding='utf-8-sig'))
            symbols=[]
            for node in tr.body:
                if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    detail={'name':node.name,'kind':type(node).__name__,'line':node.lineno}
                    if isinstance(node,ast.ClassDef):
                        detail['annotated_fields']=[x.target.id for x in node.body if isinstance(x,ast.AnnAssign) and isinstance(x.target,ast.Name)]
                    if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                        detail['arguments']=[x.arg for x in node.args.posonlyargs+node.args.args+node.args.kwonlyargs]
                    symbols.append(detail)
            structure[str(fname.relative_to(root))]=symbols[:50]
        except Exception as exc:structure[str(fname)]=str(exc)
    details['static_api_structure']=structure
    (out/'PROJECT_PREFLIGHT.json').write_text(json.dumps(details,indent=2),encoding='utf8')
    print('[PREFLIGHT]',json.dumps(details['native_files'],indent=2))
    return details


def demo_scores(sources):
    """Explicitly NOT the original core. For unit/figure smoke tests only."""
    vals=list(sources.values());N=len(vals)
    if N==0:return {'ec':0,'ses':0,'conflict':0}
    q=np.array([v['quality'] for v in vals]);r=np.array([v['reliability'] for v in vals])
    o=np.array([v['ood_score'] for v in vals]);a=np.array([v['availability'] for v in vals])
    g=a*q*r*np.exp(-o)
    ec=float(sum(g)/(N+1e-10))
    eligible=np.flatnonzero(g>0)
    if len(eligible)<2:K=0.
    else:
        p=np.array([v['probability'] for v in vals]);w=g/(sum(g)+1e-10)
        num=den=0.
        for i in eligible:
            for j in eligible:
                if j<=i:continue
                P=np.clip(np.array([p[i],1-p[i]]),1e-10,1)
                Q=np.clip(np.array([p[j],1-p[j]]),1e-10,1)
                M=.5*(P+Q)
                chi=(.5*(sum(P*np.log(P/M))+sum(Q*np.log(Q/M)))/np.log(2))
                num+=w[i]*w[j]*chi;den+=w[i]*w[j]
        K=float(num/(den+1e-10))
    return {'ec':ec,'ses':ec*(1-K),'conflict':K}


def evaluate_frame(df,core,folder,n_boot,ablations=False,mode='native'):
    folder.mkdir(parents=True,exist_ok=True)
    scored=[]
    subset=df[df['split'].isin(['validation','test'])].copy()
    if len(subset)<30:raise ValueError('Not enough validation/test cases')
    for i,rec in enumerate(subset.itertuples(index=False)):
        src=rec.sources
        if mode=='demo':res=demo_scores(src)
        else:res=core.score_one(src)
        srcarr=list(src.values());nview=len(srcarr)
        eligible=[x for x in srcarr if x['availability']]
        a=(len(eligible)/max(1,nview))
        meanr=float(np.mean([x['reliability'] for x in eligible])) if eligible else 0.
        item={'subject_id':rec.subject_id,'sample_id':rec.sample_id,'split':rec.split,
              'scenario':rec.scenario,'evidence_type':rec.evidence_type,
              'y':int(rec.y),'pred_prob':float(rec.pred_prob),
              'ec':float(res['ec']),'ses':float(res['ses']),'conflict':float(res['conflict']),
              'availability':a,'reliability':meanr,
              'predictive_entropy':float(entropy(rec.pred_prob)),
              'erp_percent':float(100*(1-res['ses'])),
              'conflict_status':'ESTIMABLE' if len(eligible)>=2 else 'NOT_ESTIMABLE',
              'gate_status':'NOT_EVALUATED'}
        if ablations:
            # Re-execute the ORIGINAL core; predictions and labels are fixed.
            # The ablation only changes one metadata factor, not the classifier.
            for field,key,val in [('quality','ablate_no_quality',1.0),
                                  ('reliability','ablate_no_reliability',1.0),
                                  ('ood_score','ablate_no_ood',0.0)]:
                alt=copy.deepcopy(src)
                for one in alt.values():one[field]=val
                alt_res=demo_scores(alt) if mode=='demo' else core.score_one(alt)
                item[key]=float(alt_res['ses'])
        scored.append(item)
        if (i+1)%500==0:print(f'  Native records scored {i+1}/{len(subset)}')
    score=pd.DataFrame(scored)
    if mode=='native':
        # Never publish this calculation if native evidence score is not used.
        assert core is not None
    score.to_csv(folder/'evaluation_rows.csv',index=False)
    val=score[score['split']=='validation'];test=score[score['split']=='test']
    baseline,curve,operating,diff=compute_policy_comparisons(val,test,n_boot=n_boot)
    baseline.to_csv(folder/'baseline_comparison.csv',index=False)
    curve.to_csv(folder/'risk_coverage_points.csv',index=False)
    operating.to_csv(folder/'validation_threshold_test_operating_points.csv',index=False)
    diff.to_csv(folder/'paired_bootstrap_differences.csv',index=False)
    sample_n=int(test['subject_id'].nunique())
    metadata={'status':'NATIVE_CORE_INDEPENDENT_OUTCOME' if mode=='native' else 'DEMO_ILLUSTRATIVE_NOT_PAPER',
              'sample_count':len(score),'test_subjects':sample_n,
              'source':'native CES-MEF compute_state_fusion' if mode=='native' else 'ILLUSTRATIVE REIMPLEMENTATION',
              'prediction_source':'Single shared fixed predictor; NOT a clinical trained Beta head',
              'selective_confidence':'binary predictive entropy; NOT trained Beta U',
              'fitted_policy_solver':'NumPy-only standardized L2 logistic Newton optimizer; no scikit-learn dependency (Windows kit 1.1)',
              'metric':'AUGRC trapezoidal generalized risk: cumulative accepted errors / full N with origin (0,0)',
              'cohort_scope':str(score['evidence_type'].iloc[0]),
              'fixed_labels_independent_of_ses':True,
              'test_labels_used_for_thresholds':False}
    make_figures(baseline,curve,operating,folder/'figures',metadata)
    evidence_panel(score,folder/'figures',metadata['cohort_scope'])
    manuscript_tables(baseline,operating,diff,folder/'manuscript_drafts',metadata)
    dashboard_export(test,folder/'dashboard_demo',metadata['status'])
    (folder/'EXPERIMENT_METADATA.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    return {'status':metadata['status'],'table':baseline.to_dict('records'),'test_n':len(test),'output':str(folder)}


def main():
    a=args_parser()
    root=Path(a.project_root).resolve()
    if not root.is_dir():raise SystemExit('Missing CES-MEF project root')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest=Path(a.output_root)
    if not dest.is_absolute():dest=root/dest
    output=dest/('run_'+stamp)
    # Never overwrite previously frozen or new results.
    if output.exists():
        n=1
        while (dest/f'run_{stamp}_{n}').exists():n+=1
        output=dest/f'run_{stamp}_{n}'
    output.mkdir(parents=True,exist_ok=False)
    print(f'\nPAPER8 INDEPENDENT BENCHMARK -- output: {output}\n')
    audit=preflight(root,output,a)
    if a.mode=='preflight':
        evidence_status(output,'PREFLIGHT_ONLY','No experiments executed; no paper results produced.')
        return
    results={};failed={}
    override_path=Path(a.native_overrides)
    overrides=json.loads(override_path.read_text(encoding='utf8')) if override_path.exists() else {}
    core=None
    if a.mode not in ['demo','mri','eeg-data']:
        try:
            core=NativeCESMEF(root,overrides)
            (output/'NATIVE_CORE_VERIFIED.json').write_text(json.dumps(core.meta,indent=2),encoding='utf8')
            print('NATIVE CORE PASS: frozen 3-source probe replayed.')
        except Exception as exc:
            failed['native_core']=str(exc)
            (output/'NATIVE_ADAPTER_ACTION_REQUIRED.txt').write_text(str(exc)+'\n\n'+
                'This experiment did NOT substitute a simplified model. Inspect PROJECT_PREFLIGHT.json and native_adapter_overrides.json; share the original core constructor signatures and tests for an exact mapping.\n',encoding='utf8')
            print('NATIVE CORE UNAVAILABLE:',exc)
    if a.mode in ('mri','all'):
        try:
            if a.download_hbn_manifest:
                listing=hbn_download_from_manifest(a.download_hbn_manifest,root/'paper8_public_hbn_downloads',
                        approved=a.allow_hbn_public_download)
                (output/'HBN_DOWNLOADED_FILES.json').write_text(json.dumps(listing,indent=2),encoding='utf8')
            mri=assess_hbn(root,output/'mri_development',a.hbn_latents or None,a.hbn_metadata or None)
            results['mri']=mri['status']
            if mri['status']=='DEVELOPMENT_ONLY_DIAGNOSTIC':
                make_mri_plot(mri,output/'mri_development'/'figures')
            else:
                failed['mri']='No verified development-only HBN MRI analysis: '+str(mri.get('reason',mri['status']))
        except Exception as exc:
            failed['mri']=repr(exc)
            (output/'MRI_ERROR.txt').write_text(traceback.format_exc(),encoding='utf8')
    if a.mode in ('synthetic','all','demo'):
        try:
            df=synthetic(a.n_synthetic)
            if a.mode!='demo' and core is None:
                failed['synthetic']='Native core unavailable; synthetic independent-outcome comparison NOT RUN.'
            else:
                results['synthetic']=evaluate_frame(df,core,output/'synthetic',a.bootstrap,ablations=a.ablations,mode='demo' if a.mode=='demo' else 'native')
        except Exception as exc:
            failed['synthetic']=repr(exc)
            (output/'SYNTHETIC_ERROR.txt').write_text(traceback.format_exc(),encoding='utf8')
    if a.mode in ('amigos','all') and (a.mode=='amigos' or a.amigos_licensed):
        try:
            if not a.amigos_licensed:
                raise ValueError('AMIGOS dataset EULA must be approved and --amigos-licensed supplied. No automatic restricted download.')
            if not a.amigos_dir:
                raise ValueError('AMIGOS licensed folder not supplied (--amigos-dir PATH)')
            from paper8_study.amigos import extract_amigos,prepare_amigos_predictions
            df,meta=extract_amigos(a.amigos_dir)
            df,models=prepare_amigos_predictions(df)
            folder=output/'amigos_eeg_ecg_gsr';folder.mkdir(parents=True,exist_ok=True)
            (folder/'DATASET_AND_TRAINING_METADATA.json').write_text(json.dumps({'data':meta,'model':models},indent=2),encoding='utf8')
            if core is None:
                failed['amigos_native']='Licensed AMIGOS prepared but native core unavailable. No native results.'
                df.drop(columns=['sources'],errors='ignore').to_csv(folder/'AMIGOS_FEATURES_AND_SPLITS.csv',index=False)
            else:
                results['amigos']=evaluate_frame(df,core,folder/'comparison',a.bootstrap,ablations=a.ablations,mode='native')
        except Exception as exc:
            failed['amigos']=repr(exc)
            (output/'AMIGOS_ERROR.txt').write_text(traceback.format_exc(),encoding='utf8')
    if a.mode in ('eeg','all','eeg-data') and not (a.mode=='all' and a.skip_eeg):
        try:
            if not (10<=a.subjects<=109):raise ValueError('Subject count must be 10..109')
            subjects=list(range(1,a.subjects+1))
            eeg_path=Path(a.eeg_data_dir) if a.eeg_data_dir else root/'paper8_public_datasets'/'eegmmidb_v1'
            df,meta=extract_physionet_eeg(eeg_path,subjects,download=a.download_eeg)
            df,models=prepare_eeg_predictions(df)
            folder=output/'eeg_real_views'
            folder.mkdir(parents=True,exist_ok=True)
            (folder/'DATASET_AND_TRAINING_METADATA.json').write_text(json.dumps({'data':meta,'model':models},indent=2),encoding='utf8')
            if a.mode=='eeg-data' or core is None:
                # No test labels/predictions exported for a native evaluation without core.
                df.drop(columns=['sources'],errors='ignore').to_csv(folder/'EEG_FEATURES_AND_SPLITS.csv',index=False)
                failed['eeg_native']='EEG data prepared, but original CES-MEF native adapter is unavailable. No native scores produced.' if core is None else 'EEG data only mode.'
            else:
                results['eeg']=evaluate_frame(df,core,folder/'comparison',a.bootstrap,ablations=a.ablations,mode='native')
        except Exception as exc:
            failed['eeg']=repr(exc)
            (output/'EEG_ERROR.txt').write_text(traceback.format_exc(),encoding='utf8')
    if a.mode=='all' and a.skip_eeg:
        results['eeg']='SKIPPED_PENDING_OPTIONAL_DEPENDENCY_CHECK'
        (output/'EEG_SKIPPED.txt').write_text('EEG skipped intentionally; run RUN_OPTIONAL_PHYSIONET_EEG.bat after Windows dependency check.\n',encoding='utf8')
    clinical_caveat='No patient-level neurological diagnosis or full CES-MEF disease-gate validation is implied.'
    all_done=bool(results) and not any(k in failed for k in ('synthetic','native_core','eeg','mri'))
    if a.mode=='demo':state='ILLUSTRATIVE_DEMO_NOT_PAPER'
    elif all_done:state='NEW_EXPERIMENT_COMPLETED_AWAITING_SCIENTIFIC_REVIEW'
    else:state='PARTIAL_OR_NOT_RUN_REVIEW_ERRORS'
    evidence_status(output,state,clinical_caveat,{'results':results,'failures':failed})
    print('\nFINAL STATUS:',state)
    print('Output directory:',output)
    print('Failed/not-run tasks:',json.dumps(failed,indent=2))
    print('Use results in the paper only after checking original native-core proof, held-out labels, error logs and science scope.')
    if failed and a.mode not in ('demo','eeg-data'):return 2
    return 0

if __name__=='__main__':
    sys.exit(main() or 0)
