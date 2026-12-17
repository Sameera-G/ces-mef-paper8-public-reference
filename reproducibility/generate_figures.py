"""Run beside synthetic_benchmark.py. Outputs PDF, PNG and CSV files."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import synthetic_benchmark as b

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})

def save(fig, name):
    for ext in ('pdf','png'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=600, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)

def table(name, header, rows):
    with (RES / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

# 1. Factor-resolved evidence audit using the exact reproducible five-case CSV.
# This supersedes the earlier three-component chart, which grouped quality,
# reliability and shift together. The new chart follows the main-paper audit.
audit_file = RES / 'audit_certificate_cases.csv'
if not audit_file.exists():
    import evidence_audit_certificate
    evidence_audit_certificate.main()
with audit_file.open(newline='', encoding='utf-8') as f:
    audit_rows = list(csv.DictReader(f))
case_labels = ['Ordinary', 'MRI missing', 'Retina degraded',
               'Conflicting retina', 'Shared wrong']
fields = ['SES', 'missingness', 'quality', 'reliability',
          'distribution_shift', 'conflict_deficit']
parts = np.array([[float(r[k]) for k in fields] for r in audit_rows])
parts[:,4] += np.array([float(r['staleness']) for r in audit_rows])
resid = np.array([float(r['epsilon_deficit']) for r in audit_rows])
assert parts.shape == (5,6)
assert np.max(np.abs(parts.sum(axis=1)+resid-1)) < 1e-10
fig,ax=plt.subplots(figsize=(3.55,2.95))
fig.subplots_adjust(left=.34, right=.985, bottom=.31, top=.97)
colors = ['#356984','#EAB56B','#9ACCC6','#729CCB','#C19AB6','#D8785B']
hatches = ['', '///', '..', '\\', '++', 'xx']
legends = ['SES supported','Missing','Quality','Reliability',
           'Shift / age','Disagreement']
left = np.zeros(5)
for i in range(6):
    ax.barh(case_labels, parts[:,i], left=left, height=.65,
            edgecolor='#242424', linewidth=.35, color=colors[i],
            hatch=hatches[i], label=legends[i])
    left += parts[:,i]
ax.invert_yaxis()
ax.set_xlim(0,1.005)
ax.set_xticks([0,.25,.5,.75,1], ['0','.25','.50','.75','1.00'])
ax.tick_params(axis='x',labelsize=8)
ax.tick_params(axis='y', labelsize=7.6, length=0)
ax.set_xlabel('Fraction of fixed reference evidence budget', fontsize=8)
ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5,-.22),
          fontsize=6.7, frameon=False, handlelength=1.3,
          columnspacing=.65, labelspacing=.3, handletextpad=.3)
save(fig,'ces_evidence_deficit')
table('ces_evidence_deficit',
      ['condition','SES_supported','missingness','quality',
       'reliability','shift_and_age','disagreement','epsilon_correction'],
      [[case_labels[i], *parts[i], resid[i]] for i in range(5)])

# Labels and test data for the separate synthetic adequacy and Beta plots.
labels=['Ordinary','Missing','Degraded','Shared error']
y,g,av,p,ec,s=b.test

# 2. Detection of simulated acquisition limitations (not clinical error).
names=['Confidence','Availability','EC','SES']; inadequate=np.isin(g,[1,2]); scores=[roc_auc_score(inadequate,-v) for v in [np.abs(p-.5)*2,av,ec,s]]
fig,ax=plt.subplots(figsize=(3.5,2.55),layout='constrained')
bars=ax.bar(names,scores,edgecolor='black',linewidth=.5); ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=8); ax.axhline(.5,linestyle='--',linewidth=.8,label='Chance'); ax.set_ylim(0,1.12); ax.set_ylabel('AUROC'); ax.legend(frameon=False,loc='upper left',fontsize=8)
save(fig,'ces_adequacy_auc'); table('ces_adequacy_auc',['score','AUROC'],zip(names,scores))

# 3. Refit the two heads using the original benchmark and compute test means.
means=[]
for discount in [False,True]:
    a,beta=b.head(b.fit(discount),b.test,discount); u=2/(a+beta)
    means.append([u[g==i].mean() for i in range(4)])
fig,ax=plt.subplots(figsize=(3.5,2.65),layout='constrained'); x=np.arange(4); width=.36
for j,name in enumerate(['Unscaled','SES-scaled']):
    bars=ax.bar(x+(j-.5)*width,means[j],width,label=name,edgecolor='black',linewidth=.5,hatch='' if j==0 else '///'); ax.bar_label(bars,fmt='%.3f',fontsize=7,padding=2)
ax.set_xticks(x,['Ordinary','Missing','Degraded','Shared\nerror']); ax.set_ylabel('Mean evidential uncertainty'); ax.set_ylim(0,.55); ax.legend(frameon=False,fontsize=8,loc='upper left')
save(fig,'ces_evidential_uncertainty'); table('ces_evidential_uncertainty',['condition','unscaled','SES_scaled'],zip(labels,*means))
print(f'Figures: {FIG}\nCSV results: {RES}')
