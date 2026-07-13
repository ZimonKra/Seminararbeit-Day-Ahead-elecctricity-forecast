# -*- coding: utf-8 -*-
"""
Quantifizierte Zusatz-Befunde fuer die Seminararbeit (Reviewer-Wuensche):
  (a) Kalibrierungs-Verfall als Rate  (Coverage ~ Tage seit Kalibrierfenster)
  (b) Regime-getrennte Auswertung     (Normal / Negativpreis / Spitze)
  (c) Drift-Feature-Ablation           (v2 mit/ohne die 4 drift_*-Merkmale)
  (d) Signifikanz (Diebold-Mariano)    (v2 vs. Naive, +EMOS, +Rolling CQR)

Alles auf dem sauberen 90-Tage-Holdout, Logik wie src/nb12_clean_rerun.py.
Ausgabe: results/extra_findings.json + Konsole.
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist
from scipy.optimize import minimize_scalar
import lightgbm as lgb

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
Y_LO, Y_HI = -50.0, 300.0
np.random.seed(42)
VAL_START  = pd.Timestamp('2025-12-01', tz='Europe/Berlin')
TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')

df = pd.read_csv(DATA/'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA/'scalers'/'target_scaler.pkl','rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur   = lambda y: np.asarray(y,dtype=float)*SCALE+CENTER
to_scaled= lambda y: (np.asarray(y,dtype=float)-CENTER)/SCALE
feats2 = json.load(open(MODELS_V2/'feature_columns.json'))
cqr2   = {float(k):float(v) for k,v in json.load(open(MODELS_V2/'cqr_corrections.json')).items()}
m2 = {q: pickle.load(open(MODELS_V2/f'lgbm_quantile_q{int(q*1000):04d}.pkl','rb')) for q in QUANTILES}

mask_tr = df.index < VAL_START
mask_va = (df.index>=VAL_START)&(df.index<TEST_START)
mask_te = df.index >= TEST_START
X_tr, X_va, X_te = df[mask_tr], df[mask_va], df[mask_te]
y_tr_e = to_eur(X_tr['target_da_price'].values)
y_va_e = to_eur(X_va['target_da_price'].values)
y_te   = to_eur(X_te['target_da_price'].values)
ts_te  = X_te.index

def predict_std(X, feats, mdls, cqr):
    Qe = to_eur(np.column_stack([mdls[q].predict(X[feats]) for q in QUANTILES]))
    for i,q in enumerate(QUANTILES): Qe[:,i]+=cqr.get(q,0.0)
    return np.sort(Qe,axis=1)

def wis_arr(y,Q):
    Q=np.sort(Q,axis=1)
    IS95=(Q[:,4]-Q[:,0])+(2/0.05)*(np.maximum(Q[:,0]-y,0)+np.maximum(y-Q[:,4],0))
    IS50=(Q[:,3]-Q[:,1])+(2/0.50)*(np.maximum(Q[:,1]-y,0)+np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2])+0.025*IS95+0.25*IS50)

Q2 = predict_std(X_te, feats2, m2, cqr2)
w2 = wis_arr(y_te, Q2)
out = {}

# ---- (a) Kalibrierungs-Verfall als Rate ------------------------------------
inside = ((y_te>=Q2[:,0])&(y_te<=Q2[:,4])).astype(float)
days = (ts_te - TEST_START).total_seconds()/86400.0          # Tage seit Kalibrierende
wk = (days//7).astype(int)
cov_wk = pd.Series(inside, index=wk).groupby(level=0).mean()*100
cnt_wk = pd.Series(inside, index=wk).groupby(level=0).size()
cov_wk = cov_wk[cnt_wk>=72]                                   # nur Wochen mit >=3 Tagen
x = cov_wk.index.values*7 + 3.5                               # Wochenmitte in Tagen
slope, intercept = np.polyfit(x, cov_wk.values, 1)           # pp / Tag
out['coverage_decay'] = {
    'slope_pp_per_30d': round(float(slope*30),2),
    'start_cov_pct': round(float(intercept),1),
    'end_cov_pct': round(float(intercept+slope*days.max()),1),
    'horizon_days': int(days.max()),
}
print(f'(a) Coverage-Verfall: {slope*30:+.2f} pp / 30 Tage '
      f'(von ~{intercept:.1f}% auf ~{intercept+slope*days.max():.1f}% ueber {days.max():.0f} Tage)')

# ---- (b) Regime-getrennte Auswertung ---------------------------------------
spike_thr = float(np.quantile(y_tr_e, 0.95))                  # Spitze = >95%-Quantil Training
reg = np.where(y_te<0,'Negativpreis', np.where(y_te>spike_thr,'Spitze','Normal'))
rows={}
for r in ['Normal','Negativpreis','Spitze']:
    m = reg==r
    if m.sum()==0: continue
    rows[r]=dict(n=int(m.sum()),
                 anteil=round(float(m.mean()*100),1),
                 WIS=round(float(np.mean(w2[m])),2),
                 Cov95=round(float(np.mean((y_te[m]>=Q2[m,0])&(y_te[m]<=Q2[m,4]))*100),1))
out['regime_split']={'spike_threshold_eur':round(spike_thr,1),'regimes':rows}
print(f'(b) Regime-Split (Spitze > {spike_thr:.0f} EUR/MWh):')
for r,v in rows.items(): print(f'    {r:12s} n={v["n"]:4d} ({v["anteil"]:4.1f}%)  WIS={v["WIS"]:6.2f}  Cov95={v["Cov95"]:5.1f}%')

# ---- (c) Drift-Feature-Ablation --------------------------------------------
feats_nd = [f for f in feats2 if not f.startswith('drift_')]
age = np.asarray((X_tr.index[-1]-X_tr.index).total_seconds(), dtype=float)/86400.0
w_tr = np.power(0.5, age/365.0)
y_tr_s = to_scaled(np.clip(y_tr_e, Y_LO, Y_HI))
y_va_s = to_scaled(np.clip(y_va_e, Y_LO, Y_HI))
def train_q(Xtr,ytr_s,Xva,yva_s,feats,w):
    M={}
    for q in QUANTILES:
        m=lgb.LGBMRegressor(objective='quantile',alpha=q,n_estimators=1200,learning_rate=0.03,
            num_leaves=31,min_child_samples=30,reg_alpha=0.5,reg_lambda=2.0,subsample=0.8,
            subsample_freq=1,colsample_bytree=0.7,random_state=42,n_jobs=-1,verbose=-1,
            early_stopping_rounds=60)
        m.fit(Xtr[feats],ytr_s,sample_weight=w,eval_set=[(Xva[feats],yva_s)],
              callbacks=[lgb.log_evaluation(period=0)])
        M[q]=m
    return M
def fit_cqr_outer(yv,Qv):
    Qv=np.sort(Qv,axis=1)
    return {0.5:0.0,0.025:float(np.quantile(yv-Qv[:,0],0.025)),0.975:float(np.quantile(yv-Qv[:,4],0.975)),
            0.25:float(np.quantile(yv-Qv[:,1],0.24)),0.75:float(np.quantile(yv-Qv[:,3],0.76))}
mnd = train_q(X_tr,y_tr_s,X_va,y_va_s,feats_nd,w_tr)
Qv_nd = to_eur(np.column_stack([mnd[q].predict(X_va[feats_nd]) for q in QUANTILES]))
cqr_nd = fit_cqr_outer(y_va_e,Qv_nd)
Q_nd = predict_std(X_te,feats_nd,mnd,cqr_nd)
w_nd = wis_arr(y_te,Q_nd)
out['drift_ablation']={'wis_mit_drift':round(float(np.mean(w2)),2),
                       'wis_ohne_drift':round(float(np.mean(w_nd)),2),
                       'dWIS_pct':round(float((np.mean(w2)-np.mean(w_nd))/np.mean(w_nd)*100),2),
                       'n_features_ohne':len(feats_nd)}
print(f'(c) Drift-Ablation: mit Drift WIS={np.mean(w2):.2f}  ohne Drift WIS={np.mean(w_nd):.2f}  '
      f'-> Drift bringt {(np.mean(w_nd)-np.mean(w2))/np.mean(w_nd)*100:+.2f}%')

# ---- (d) Diebold-Mariano (HAC, HLN-korrigiert) -----------------------------
def dm(la, lb, h=24):
    d = la-lb; n=len(d); dbar=d.mean()
    g0=np.mean((d-dbar)**2)
    s=g0
    for k in range(1,h):
        gk=np.mean((d[k:]-dbar)*(d[:-k]-dbar)); s+=2*(1-k/h)*gk
    var=s/n
    if var<=0: return np.nan,np.nan
    dmstat=dbar/np.sqrt(var)
    corr=np.sqrt((n+1-2*h+h*(h-1)/n)/n)
    dmc=dmstat*corr
    p=2*t_dist.cdf(-abs(dmc),df=n-1)
    return float(dmc),float(p)
# Naive
p_full=pd.Series(to_eur(df['target_da_price'].values),index=df.index)
QN=np.repeat(p_full.shift(24).reindex(ts_te).values[:,None],5,axis=1); wN=wis_arr(y_te,QN)
# +EMOS
Qvb=predict_std(X_va,feats2,m2,cqr2); mu_v=Qvb[:,2]; sg_v=np.maximum((Qvb[:,4]-Qvb[:,0])/(2*1.96),1e-3)
a,b=np.linalg.lstsq(np.column_stack([np.ones(len(mu_v)),mu_v]),y_va_e,rcond=None)[0]
k=float(minimize_scalar(lambda k:abs(np.mean((y_va_e>=mu_v-1.96*k*sg_v)&(y_va_e<=mu_v+1.96*k*sg_v))-0.95),bounds=(0.5,3),method='bounded').x)
mu_t=a+b*Q2[:,2]; sg_t=k*np.maximum((Q2[:,4]-Q2[:,0])/(2*1.96),1e-3)
Q_E=np.sort(np.column_stack([norm.ppf(q,mu_t,sg_t) for q in QUANTILES]),axis=1); wE=wis_arr(y_te,Q_E)
# +Rolling CQR (60d)
dvt=df[mask_va|mask_te]; yvt=to_eur(dvt['target_da_price'].values)
Qrvt=to_eur(np.column_stack([m2[q].predict(dvt[feats2]) for q in QUANTILES]))
Qrte=to_eur(np.column_stack([m2[q].predict(X_te[feats2]) for q in QUANTILES]))
nvt=len(dvt); nt=len(X_te); st=nvt-nt; WH=60*24; Q_A=np.empty_like(Q2)
for j in range(nt):
    tt=st+j; lo=max(0,tt-WH)
    if tt-lo<24*14: Q_A[j]=Q2[j]; continue
    yc,Qc=yvt[lo:tt],Qrvt[lo:tt]; Qt=Qrte[j].copy()
    Qt[0]+=np.quantile(yc-Qc[:,0],0.025); Qt[1]+=np.quantile(yc-Qc[:,1],0.24)
    Qt[3]+=np.quantile(yc-Qc[:,3],0.76); Qt[4]+=np.quantile(yc-Qc[:,4],0.975)
    Q_A[j]=np.sort(Qt)
wA=wis_arr(y_te,Q_A)
dmres={}
for name,wx in [('Naive',wN),('+EMOS',wE),('+RollingCQR',wA)]:
    stat,p=dm(w2,wx)
    dmres[name]={'dm':round(stat,2),'p':round(p,4),'sig_5pct':bool(p<0.05)}
    print(f'(d) DM v2 vs {name:12s}: stat={stat:+.2f}  p={p:.4f}  {"signifikant" if p<0.05 else "n.s."}')
out['dm_test']=dmres

RESULTS.mkdir(exist_ok=True)
json.dump(out, open(RESULTS/'extra_findings.json','w'), indent=2, ensure_ascii=False)
print('\nGespeichert: results/extra_findings.json')
