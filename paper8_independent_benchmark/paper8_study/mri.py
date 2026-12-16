"""Read-only HBN EEG-MRI development-feasibility diagnostics.

The 10 pre-reserved HBN validation subjects are NEVER accessed in numeric
operations. This track does NOT reopen the frozen failed common-space branch,
create a new clinical predictor, or claim MRI contributes ELEC probabilities.
"""
from __future__ import annotations
import hashlib, json, os, re, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

KNOWN_EEG_DIM=64
KNOWN_MRI_DIM=25

def _hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def find_hbn_files(root):
    root=Path(root)
    base=root/'outputs'/'hbn_paired_latents_v1'
    expected=base/'hbn_paired_eeg_mri_latents_v1.npz'
    metadata=base/'hbn_paired_eeg_mri_latents_v1_metadata.csv'
    if expected.exists() and metadata.exists():return expected,metadata
    return None,None

def assess_hbn(root,out_dir,npz_path=None,metadata_csv=None):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    path,meta=find_hbn_files(root)
    if npz_path:path=Path(npz_path)
    if metadata_csv:meta=Path(metadata_csv)
    if not path or not meta or not path.is_file() or not meta.is_file():
        reason=('Original HBN paired-latent NPZ and subject-metadata CSV are not present. '
                'No MRI data or results were invented. Provide --hbn-latents and --hbn-metadata.')
        (out_dir/'MRI_NOT_RUN.txt').write_text(reason+'\n',encoding='utf8')
        return {'status':'NOT_RUN','reason':reason}
    metadata=pd.read_csv(meta)
    keys=[x for x in metadata if any(p in x.lower() for p in ('split','partition','cohort_group','subset'))]
    partition=None
    for key in keys:
        vals=metadata[key].astype(str).str.strip().str.upper()
        if any('DEV' in x for x in vals) and any('VAL' in x for x in vals):partition=key;break
    if partition is None:
        reason='Cannot establish frozen DEVELOPMENT vs VALIDATION membership from metadata; refusing MRI latent analysis.'
        (out_dir/'MRI_NOT_RUN.txt').write_text(reason+'\n',encoding='utf8')
        return {'status':'NOT_RUN','reason':reason,'metadata_columns':metadata.columns.tolist()}
    # First identify row membership using metadata ONLY; only then access
    # development rows of the two arrays (never use validation in SVD).
    with np.load(path,allow_pickle=False,mmap_mode='r') as z:
        choices=[]
        for k in z.files:
            try:
                arr=z[k]
                if arr.ndim==2 and arr.shape[0]==len(metadata) and np.issubdtype(arr.dtype,np.number):
                    choices.append((k,arr.shape))
            except Exception:continue
        eeg=[k for k,shape in choices if 'eeg' in k.lower() and shape[1]==KNOWN_EEG_DIM]
        mri=[k for k,shape in choices if 'mri' in k.lower() and shape[1]==KNOWN_MRI_DIM]
        if not eeg:eeg=[k for k,shape in choices if shape[1]==KNOWN_EEG_DIM]
        if not mri:mri=[k for k,shape in choices if shape[1]==KNOWN_MRI_DIM]
        if len(eeg)!=1 or len(mri)!=1:
            reason=f'Cannot unambiguously locate 64-D EEG and 25-D MRI arrays. Choices: {choices}'
            (out_dir/'MRI_NOT_RUN.txt').write_text(reason+'\n',encoding='utf8')
            return {'status':'NOT_RUN','reason':reason}
        p=metadata[partition].astype(str).str.upper().str.strip()
        dev=np.flatnonzero(p.str.contains('DEV',regex=False).to_numpy())
        validation=np.flatnonzero(p.str.contains('VAL',regex=False).to_numpy())
        if len(dev)!=44 or len(validation)!=10:
            reason=f'Unexpected frozen split count DEV={len(dev)} VAL={len(validation)}, expected 44 and 10; refusing.'
            (out_dir/'MRI_NOT_RUN.txt').write_text(reason+'\n',encoding='utf8')
            return {'status':'NOT_RUN','reason':reason}
        X_eeg=np.asarray(z[eeg[0]][dev,:],dtype=float)
        X_mri=np.asarray(z[mri[0]][dev,:],dtype=float)
    if not np.all(np.isfinite(X_eeg)) or not np.all(np.isfinite(X_mri)):
        raise ValueError('Nonfinite development EEG/MRI latents')
    def svd_diag(X):
        X=X-X.mean(axis=0)
        s=np.linalg.svd(X,compute_uv=False)
        rank=int(np.linalg.matrix_rank(X))
        variance=s*s
        ratio=np.cumsum(variance)/max(1e-12,float(sum(variance)))
        nz=s[s>max(s[0],1)*1e-12]
        return {'n':len(X),'dim':X.shape[1],'centered_rank':rank,
                'variance_90pct_pcs':int(np.searchsorted(ratio,.90)+1),
                'variance_95pct_pcs':int(np.searchsorted(ratio,.95)+1),
                'nonzero_singular_condition':float(s[0]/nz[-1]) if len(nz) else None,
                'singular_values':s.tolist()}
    result={'status':'DEVELOPMENT_ONLY_DIAGNOSTIC',
            'warnings':['The previous common-space projector had DO_NOT_ADVANCE_TO_VALIDATION status.',
                        'No new clinical labels, diagnosis, cross-modal ELEC predictions, or prediction accuracy are available.',
                        'The ten reserved validation subjects were not read into any numeric analysis.'],
            'paired_n_metadata':len(metadata), 'development_n':len(dev),
            'reserved_validation_n_NOT_EVALUATED':len(validation),
            'partition_column':partition,'source_npz_sha256':_hash(path),
            'metadata_sha256':_hash(meta),
            'EEG_development':svd_diag(X_eeg),'MRI_development':svd_diag(X_mri)}
    (out_dir/'MRI_DEVELOPMENT_DIAGNOSTICS.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def hbn_download_from_manifest(manifest,output_dir,approved=False):
    """Fetch only explicit institution-authorized public HBN files.

    This is not a bulk scraper. Manifest must contain exact public keys/URLs,
    file sizes and (preferably) SHA256. No access tokens are stored here.
    """
    if not approved:raise ValueError('Requires --allow-hbn-public-download and a manually reviewed manifest')
    df=pd.read_csv(manifest)
    if not {'url','relative_path'}.issubset(set(df.columns)):
        raise ValueError('HBN manifest requires url,relative_path and optional sha256 fields')
    import urllib.parse
    dest=Path(output_dir);dest.mkdir(parents=True,exist_ok=True)
    result=[]
    for row in df.to_dict('records'):
        url=str(row['url']);rel=str(row['relative_path'])
        parsed=urllib.parse.urlparse(url)
        allowed={'fcon_1000.projects.nitrc.org','s3.amazonaws.com','fcp-indi.s3.amazonaws.com'}
        if parsed.scheme!='https' or parsed.hostname not in allowed:
            raise ValueError(f'Untrusted HBN URL host: {parsed.hostname}')
        path=(dest/rel).resolve()
        if not str(path).startswith(str(dest.resolve())+os.sep):
            raise ValueError('Unsafe relative_path traverses outside dataset directory')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            tmp=path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(url,timeout=120) as resp,tmp.open('wb') as out:
                while True:
                    b=resp.read(1024*1024)
                    if not b:break
                    out.write(b)
            tmp.replace(path)
        digest=_hash(path)
        known=row.get('sha256','')
        if isinstance(known,str) and len(known)==64 and known.lower()!=digest.lower():
            path.unlink(missing_ok=True)
            raise ValueError(f'HBN manifest checksum mismatch: {rel}')
        result.append({'relative_path':rel,'bytes':path.stat().st_size,'sha256':digest})
    return result
