from pathlib import Path
import sys
import pandas as pd

root = Path('results/processed')
primary = root / 'EXP-4/primary/20261215T150439276023Z'
ranking = root / 'EXP-4/disagreement/20261215T205651516660Z'
recovery = root / 'RECOVERY-SUMMARY/20261220T235939678855Z'
c = pd.read_csv(primary / 'cohort_summary.csv')
e = pd.read_csv(primary / 'ensemble_summary.csv')
a = pd.read_csv(primary / 'paired_contrasts.csv')
u = pd.read_csv(primary / 'primary_episodes.csv')
v = pd.read_csv(recovery / 'recovery_condition_summary.csv')
prediction = pd.read_csv(ranking / 'cohort_summary.csv')
co = ['adult','adolescent','child']

def check(condition, label):
    if not condition:
        raise ValueError(label)

check(len(u)==5720, 'Unexpected primary episode count')
gated = u[u.controller.isin(['C','F','G'])]
check((gated.action_changed_count == gated.deferral_count).all(), 'Deferrals differ from changes')
print('Effective deferrals:', int(gated.action_changed_count.sum()), file=sys.stderr)
patients = pd.read_csv(primary / 'patient_contrasts.csv')
differences = patients[patients.contrast=='C-F'].groupby(['cohort','patient_name']).tbr_70_pct_diff.mean()
print('Patients with lower TBR70 under C than F:', file=sys.stderr)
print((differences < 0).groupby(level=0).sum(), file=sys.stderr)
s = '@@arms@@\n\n@@paired@@\n\n@@ap@@\n\n@@recovery@@'
def tab(key,caption,cols,heads,t,div=0):
    global s
    lines=[]
    for i,row in enumerate(t):
        if i and div and i%div==0:lines.append(r'\midrule')
        lines.append(' & '.join(row)+r' \\')
    s=s.replace('@@'+key+'@@',r'''\begin{table*}[!tp]
\caption{'''+caption+r'''}\label{tab:'''+key+r'''}
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'''+cols+r'''@{}}
\toprule '''+heads+r'''\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular*}
\end{table*}''')
def f(x):return f'{x:.2f}'
def pm(x,y):return f(x) if pd.isna(y) else '$'+f(x)+r'\pm'+f(y)+'$'
def sign(x):return '$%+.2f$'%x
def rng(x,y):return f'$[{x:+.2f},{y:+.2f}]$'
t=[]
for h in co:
    for j in 'ABCFGD':
        l=c[(c.cohort==h)&(c.controller==j)].iloc[0]
        z=u[(u.cohort==h)&(u.controller==j)]
        sd=e[(e.cohort==h)&(e.controller==j)].tbr_70_pct.std()
        check(abs(l.tbr_70_pct-z.tbr_70_pct.mean())<1e-6, f'Unexpected cohort mean {h} {j}')
        t.append([h.capitalize() if j=='A' else '',j,pm(l.tbr_70_pct,sd)]+[f(l[x]) for x in ['tir_pct','tbr_54_pct','tar_180_pct','tar_250_pct']]+[f'{z.mean_insulin_rate.mean():.4f}',f(l.total_insulin_u),f(l.cv_bg_pct),f(l.completion_pct),f(l.termination_pct),f(l.deferral_rate_pct) if j in 'CFG' else '---'])
tab('arms','Held-out outcomes at the primary settings. TBR70 shows the mean and sample SD across five ensembles (A uses each first member). D ran once per patient--scenario pair. Other entries are means. Rate and dose are mean delivery (U/min) and total insulin per observed episode (U). Other outcomes are percentages. CV measures BG variability. Completion is the fraction of time observed. Failure is the fraction of episodes ending in physiological termination.','llrrrrrrrrrrr','Cohort & Arm & TBR70 & TIR & TBR54 & TAR180 & TAR250 & Rate & Dose & CV & Completion & Failure & Deferred',t,6)
t=[]
for h in co:
    for k in ['C-F','C-B','C-G','B-A']:
        b=a[(a.cohort==h)&(a.contrast==k)].iloc[0]
        y=e[e.cohort==h].pivot(index='ensemble_id',columns='controller',values='tbr_70_pct')
        d=y[k[0]]-y[k[2]]
        check(abs(d.mean()-b.tbr_70_pct_diff)<1e-6 and len(d.dropna())==5, f'Unexpected contrast {h} {k}')
        t.append([h.capitalize() if k=='C-F' else '','$'+k+'$',sign(d.mean()),f(d.std()),'---' if h=='adult' else rng(b.ci_lower,b.ci_upper),rng(b.tbr70_sensitivity_lower,b.tbr70_sensitivity_upper),sign(b.tir_pct_diff),sign(b.deferral_rate_pct_diff) if k!='B-A' else '---',str((d<0).sum())+'/5'])
tab('paired',r'Paired contrasts at frozen settings (pp). Negative TBR70 favours the first arm. SD is across five paired ensemble means. The 95\% interval resamples patients and ensembles. The full-day bounds apply extreme assumptions to missing time. The last column counts ensembles with lower observed TBR70 in the first arm.','llrrrrrrr',r'Cohort & Pair & $\Delta$TBR70 & SD & 95\% interval & Full-day bounds & $\Delta$TIR & $\Delta$deferral & Lower',t,4)
ap=prediction.query("analysis=='incident'").set_index('cohort')
t=[]
for h in co:
    b=ap.loc[h]
    t.append([h.capitalize(),f'{b.complete_windows:,}',f'{b.mean_event_prevalence:.3f}',f'{b.mean_ap_disagreement:.3f}',f'{b.mean_ap_observable_risk:.3f}','$%+.3f\\pm%.3f$'%(b.mean_ap_difference,b.sd_ap_difference),str(b.excluded_incomplete_windows)])
tab('ap','Incident low-glucose prediction. Prevalence and AP are ensemble means. The paired difference is disagreement minus negative CGM, reported as mean and sample SD. Counts sum windows across ensembles.','lrrrrrr',r'Cohort & Complete & Prevalence & Disagreement AP & CGM AP & $\Delta$AP & Incomplete',t)
t=[]
keys = [
    ('7B','R0'), ('7B','R1'), ('7D','MLP'), ('7D','LSTM'),
    ('7E','lambda_095'), ('7E','lambda_097'), ('7F','F1'), ('7F','F2'),
    ('7F','F3'), ('7G','absolute'), ('7G','relative'), ('7H','long')
]
for (study, condition),desc in zip(keys,['Single adult, MLP','Single adult, LSTM','Population MLP','Population LSTM',r'LSTM $\lambda=0.95$ (F0)',r'LSTM $\lambda=0.97$','F1 exponential, 0.1','F2 affine, 0.3','F3 exponential, 0.3','Absolute MLP','Relative basal MLP',r'F1, $8\times$ budget']):
    rows = v[(v.experiment=='EXP-'+study) & (v.condition==condition) & (v.scope=='validation')]
    check(len(rows)==1, f'Expected one recovery row for {study} {condition}')
    b = rows.iloc[0]
    t.append([study if condition!='lambda_095' else '7E/F',desc,str(b.training_replicates)]+[pm(b['mean_'+k+'_pct'],b['sd_'+k+'_pct']) for k in ['tir','tbr_70','tar_180']]+[f(b.mean_completion_pct),str(b.terminations)])
tab('recovery','Exploratory adult validation. Percentages are seed means with sample SD when $n>1$. The last column counts terminated episodes. F0 is the three-seed affine 0.1~U/min control. The 7H comparator is F1. Reused controls do not add independent runs.','llrrrrrr','EXP & Condition & $n$ & TIR & TBR70 & TAR180 & Completion & Terminations',t)
print(s)