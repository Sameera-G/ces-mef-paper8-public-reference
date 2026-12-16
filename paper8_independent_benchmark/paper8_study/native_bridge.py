"""Read-only connection to the ORIGINAL user-owned CES-MEF fusion core.

There is no silent mathematical fallback. Native mode fails closed when the
original Python implementation is absent, its contract is not understood, or
outputs cannot be verified against native invariants.
"""
from __future__ import annotations
import ast, dataclasses, hashlib, importlib, importlib.util, inspect, json, os, sys
from pathlib import Path
import numpy as np

class NativeInterfaceError(RuntimeError): pass

def sha256(path):
    p=Path(path)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def to_safe_json(obj):
    if dataclasses.is_dataclass(obj):return to_safe_json(dataclasses.asdict(obj))
    if isinstance(obj,dict):return {str(k):to_safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [to_safe_json(v) for v in obj]
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,(str,float,int,bool)) or obj is None:return obj
    return repr(obj)[:1000]

class NativeCESMEF:
    def __init__(self,project_root,overrides=None):
        root=Path(project_root).resolve()
        core_path=root/'src'/'ces_mef'/'fusion'/'core_v1.py'
        contracts_path=root/'src'/'ces_mef'/'fusion'/'contracts.py'
        if not core_path.is_file() or not contracts_path.is_file():
            raise NativeInterfaceError('Original CES-MEF source not found at src/ces_mef/fusion/{core_v1,contracts}.py; native benchmark cannot run.')
        for base in (str(root/'src'),str(root)):
            if base not in sys.path:sys.path.insert(0,base)
        mod=importlib.import_module('ces_mef.fusion.core_v1')
        con=importlib.import_module('ces_mef.fusion.contracts')
        self.FusionParameters=mod.FusionParameters
        self.FusionModalityContract=con.FusionModalityContract
        self.compute=mod.compute_state_fusion
        self.meta={'core_sha256':sha256(core_path),'contracts_sha256':sha256(contracts_path),
                   'compute_signature':str(inspect.signature(self.compute)),
                   'parameters_signature':str(inspect.signature(self.FusionParameters)),
                   'contract_signature':str(inspect.signature(self.FusionModalityContract)),
                   'core_path':str(core_path),'mode':'NATIVE_CORE_EXPERIMENT',
                   'mapping':'local test fixture synthetic_contract + frozen native compute_state_fusion'}
        self.overrides=overrides or {}
        self.factory=self._load_fixture(root)
        self.meta['controlled_matrix_state_columns']=6
        self.meta['controlled_admissibility_is_not_clinically_validated']=True
        self.fixture_path=root/'tests'/'test_fusion_core_v1.py'
        # Paper 8 controlled ELEC configuration is required for the frozen
        # reference probe. Parameter arrays must match the number of source
        # contracts passed to compute_state_fusion; cache them by source count.
        # Select only an array layout that passes the ORIGINAL frozen replay.
        # Never accept a shape based solely on a successful constructor.
        # Current frozen Neurofusion expects (M, 6), as established by its
        # native FusionParameters.validate. Every candidate must still match
        # the frozen three-source result before benchmark outputs are allowed.
        layouts=('explicit',) if self.overrides.get('fusion_parameters') else ('matrix6','vector','column','row')
        attempts=[]
        for layout in layouts:
            self._parameter_cache={}
            self._shape_mode=layout
            try:
                self.parameters=self._make_parameters(n_modalities=3)
                self._parameter_cache[3]=self.parameters
                self._native_replay_check()
                self.meta['parameter_array_layout']=layout
                self.meta['native_probe_verified']=True
                break
            except (NativeInterfaceError,TypeError,ValueError,IndexError) as exc:
                attempts.append({'layout':layout,'error':str(exc)[:1100]})
        else:
            raise NativeInterfaceError(
                'No original-core parameter-array layout passed the frozen '
                'three-source replay. Do not use any benchmark comparisons yet. '
                +json.dumps({'attempts':attempts,'original_constructor':
                             self.meta.get('parameters_signature'),
                             'fixture':self.meta.get('fixture_signature')}))

    def _load_fixture(self,root):
        path=root/'tests'/'test_fusion_core_v1.py'
        if not path.is_file():
            raise NativeInterfaceError(f'Missing original fixture {path}. Expected synthetic_contract from audited frozen tests.')
        spec=importlib.util.spec_from_file_location('paper8_original_test_fixture',str(path))
        module=importlib.util.module_from_spec(spec)
        try:spec.loader.exec_module(module)
        except Exception as exc:raise NativeInterfaceError(f'Cannot load original test fixture: {exc}') from exc
        if not callable(getattr(module,'synthetic_contract',None)):
            raise NativeInterfaceError('Original test fixture has no synthetic_contract(). Supply a reviewed adapter; do not use a substitute core.')
        self.meta['fixture_sha256']=sha256(path)
        self.meta['fixture_signature']=str(inspect.signature(module.synthetic_contract))
        return module.synthetic_contract

    def _literal_fixture_parameter_calls(self):
        """Recover keyword-only constructor examples from frozen original tests.

        Conservative evaluator: literals and known numeric/NumPy constructors
        only; will NOT execute arbitrary expressions from the source file.
        """
        source=self.fixture_path.read_text(encoding='utf-8-sig')
        tree=ast.parse(source)
        def lit(n):
            if isinstance(n,ast.Constant):return n.value
            if isinstance(n,ast.List):return [lit(x) for x in n.elts]
            if isinstance(n,ast.Tuple):return tuple(lit(x) for x in n.elts)
            if isinstance(n,ast.Dict):return {lit(k):lit(v) for k,v in zip(n.keys,n.values)}
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -lit(n.operand)
            if isinstance(n,ast.Call):
                f=ast.unparse(n.func)
                args=[lit(x) for x in n.args]
                opts={k.arg:lit(k.value) for k in n.keywords if k.arg}
                if f in ('np.array','numpy.array'):return np.asarray(*args,**opts)
                if f in ('np.ones','numpy.ones'):return np.ones(*args,**opts)
                if f in ('np.zeros','numpy.zeros'):return np.zeros(*args,**opts)
                if f in ('float','int','tuple','list','dict'):return {'float':float,'int':int,'tuple':tuple,'list':list,'dict':dict}[f](*args,**opts)
            raise ValueError(f'not a static literal: {ast.unparse(n)[:120]}')
        found=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and ast.unparse(node.func).split('.')[-1]=='FusionParameters':
                if any(k.arg is None for k in node.keywords):continue
                try:
                    kwargs={k.arg:lit(k.value) for k in node.keywords}
                    args=[lit(x) for x in node.args]
                    found.append((args,kwargs,getattr(node,'lineno',0)))
                except ValueError:continue
        return found

    def _make_parameters(self,n_modalities):
        """Instantiate native settings for a *controlled mathematical* test.

        Frozen controlled ELEC settings in Paper 8: eta=0, c=1, temporal
        lambda=0, alpha_q=alpha_r=alpha_o=delta=1. These are NOT clinical
        admissibility settings and cannot be carried into patient diagnosis.
        The original native implementation is the only one computing scores.
        """
        cls=self.FusionParameters
        signature=inspect.signature(cls)
        override=dict(self.overrides.get('fusion_parameters',{}))
        problems=[]
        attempts=[]
        if override:
            # Explicit, auditable override by the researcher. Lists are converted
            # to arrays for the three required native parameter fields only.
            values={k:(np.asarray(v,dtype=float) if k in
                    ('eta','clinical_admissibility','temporal_lambda') else v)
                    for k,v in override.items()}
            attempts.append(([],values,'explicit user override'))
        else:
            # The fixed mathematical configuration is verified against the
            # independently frozen three-source result immediately after init.
            layout=getattr(self,'_shape_mode','vector')
            arrshape={'matrix6':(n_modalities,6),
                      'vector':(n_modalities,),
                      'column':(n_modalities,1),
                      'row':(1,n_modalities)}[layout]
            base={'eta':np.zeros(arrshape,dtype=float),
                  'clinical_admissibility':np.ones(arrshape,dtype=float),
                  'temporal_lambda':np.zeros(arrshape,dtype=float),
                  'alpha_q':1.0,'alpha_r':1.0,'alpha_o':1.0,
                  'conflict_delta':1.0}
            attempts.append(([],base,'controlled ELEC default; frozen replay required'))
            # The source contains legacy test constructors whose arguments
            # may be assigned to local variables rather than literal calls.
            # We rely on exact frozen replay rather than executing test AST.
        for args,kwargs,origin in attempts:
            try:
                obj=cls(*args,**kwargs)
                verify=getattr(obj,'validate',None)
                if callable(verify):
                    # Production FusionParameters.validate expects modality count.
                    verify(n_modalities)
                if n_modalities==3:
                    self.meta['fusion_parameter_source']=origin
                    self.meta['fusion_parameter_values']={
                       k:to_safe_json(getattr(obj,k,None)) for k in
                       ('eta','clinical_admissibility','temporal_lambda',
                        'alpha_q','alpha_r','alpha_o','conflict_delta')}
                return obj
            except Exception as exc:
                problems.append((origin,f'{type(exc).__name__}: {exc}'[:600]))
        raise NativeInterfaceError('Original FusionParameters could not be '
            'constructed for the documented controlled settings. '
            'No substitute core was used. '+json.dumps({
                'n_modalities':n_modalities,
                'constructor_signature':str(signature),
                'attempts':problems,
                'parameters_assumed':'eta=zeros, c=ones, temporal_lambda=zeros, alpha=delta=1; current native shape M x 6',
                'required_parameters':[p.name for p in signature.parameters.values()
                     if p.default is inspect.Parameter.empty and p.name!='self'],
                'provided_overrides':list(override)}))

    def _params_for(self,n_modalities):
        if n_modalities not in self._parameter_cache:
            self._parameter_cache[n_modalities]=self._make_parameters(n_modalities)
        return self._parameter_cache[n_modalities]

    def _make_contract(self,m,source):
        vals=dict(modality=str(m),probability=float(source['probability']),
                  quality=float(source['quality']),reliability=float(source['reliability']),
                  uncertainty=float(source['uncertainty']),ood_score=float(source['ood_score']),
                  availability=int(source['availability']))
        sig=inspect.signature(self.factory)
        provided={k:v for k,v in vals.items() if k in sig.parameters}
        missing=[x.name for x in sig.parameters.values() if x.default is inspect.Parameter.empty and x.name not in provided]
        if missing:raise NativeInterfaceError('Original synthetic_contract helper has unrecognised required fields '+str(missing))
        obj=self.factory(**provided)
        if not isinstance(obj,self.FusionModalityContract):
            raise NativeInterfaceError('Original test fixture did not produce the native FusionModalityContract')
        return obj

    def score_one(self,sources,raw_evidence=None):
        # The frozen core processes one state across modality contracts.
        contracts=[self._make_contract(m,source) for m,source in sources.items()]
        kwargs={'contracts':contracts,'parameters':self._params_for(len(contracts)),'state_dimension':self.overrides.get('state_dimension','ELEC')}
        sig=inspect.signature(self.compute)
        kwargs={k:v for k,v in kwargs.items() if k in sig.parameters}
        try:result=self.compute(**kwargs)
        except Exception as exc:raise NativeInterfaceError(f'Native compute_state_fusion failed: {type(exc).__name__}: {exc}') from exc
        values=to_safe_json(result)
        flat=values if isinstance(values,dict) else vars(result)
        # Strict, auditable alias resolution. If the code renamed fields, demand an
        # explicit mapping rather than substituting a paper equation.
        outfields=self.overrides.get('output_fields',{})
        def pick(logical,candidates):
            chosen=outfields.get(logical)
            if chosen:
                if chosen not in flat:raise NativeInterfaceError(f'Native output missing configured field {chosen}')
                return flat[chosen]
            for k in candidates:
                if k in flat:return flat[k]
            raise NativeInterfaceError(f'Cannot identify native {logical}. Available result fields: {list(flat)}')
        ec=float(pick('ec',['evidence_coverage','coverage','ec','evidence_coverage_value']))
        ses=float(pick('ses',['state_evidence_sufficiency','evidence_sufficiency','ses','sufficiency']))
        conflict=float(pick('conflict',['conflict_value','conflict','cross_modal_conflict','k']))
        if not np.all(np.isfinite([ec,ses,conflict])):
            raise NativeInterfaceError('Nonfinite original CES-MEF results')
        if not (-1e-7<=ses<=ec+1e-6 and 0<=ec<=1+1e-6 and 0<=conflict<=1+1e-6):
            raise NativeInterfaceError(f'Original output violates expected CES-MEF bound: EC={ec}, SES={ses}, K={conflict}')
        if abs(ses-ec*(1-conflict)**float(self.overrides.get('delta',1.0)))>float(self.overrides.get('numerical_tolerance',2e-5)):
            raise NativeInterfaceError(f'Original SES does not match configured delta; check frozen parameters, not the equation: EC={ec}, K={conflict}, SES={ses}')
        return {'ec':ec,'ses':ses,'conflict':conflict,'native_raw_result':values}

    def _native_replay_check(self):
        sources={
            'EEG':dict(probability=.72,quality=.92,reliability=.86,uncertainty=.18,ood_score=.05,availability=1),
            'RET':dict(probability=.68,quality=.88,reliability=.80,uncertainty=.22,ood_score=.08,availability=1),
            'MRI':dict(probability=.75,quality=.95,reliability=.90,uncertainty=.15,ood_score=.03,availability=1),
        }
        r=self.score_one(sources)
        self.meta['frozen_probe_3source']={k:r[k] for k in ('ec','ses','conflict')}
        # Frozen v1 known test, not a requirement for alternate native configuration.
        expected={'ec':.7440725,'ses':.7424808,'conflict':.0021393}
        discrepancy={k:round(r[k]-v,7) for k,v in expected.items()}
        self.meta['frozen_probe_residual']=discrepancy
        tol=float(self.overrides.get('frozen_probe_tolerance',.0002))
        self.meta['native_probe_verified']=not any(abs(x)>tol for x in discrepancy.values())
        if not self.meta['native_probe_verified']:
            raise NativeInterfaceError('Original frozen three-source result did not replay within tolerance: '
                                       f'{discrepancy}. Do not publish new results until mapping, state and frozen parameters are resolved.')
