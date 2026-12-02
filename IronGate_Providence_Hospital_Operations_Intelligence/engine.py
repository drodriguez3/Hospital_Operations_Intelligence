import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score, brier_score_loss
from sklearn.feature_extraction.text import TfidfVectorizer

DEPTS=['Medicine','Surgery','Cardiology','Neurology','Orthopedics','Oncology','Pulmonary','Renal','Obstetrics','Pediatrics']

def build():
    r=np.random.default_rng(42)
    dates=pd.date_range('2024-01-01','2025-12-31'); n=len(dates)*50
    d=pd.DataFrame({'date':np.tile(dates,50),'hospital':np.repeat([f'Hospital {i:02}' for i in range(1,51)],len(dates))})
    d['day']=d.date.dt.dayofweek; d['season']=np.sin(2*np.pi*d.date.dt.dayofyear/365.25); d['size']=np.repeat(r.uniform(3,11,50),len(dates)); d['beds']=np.round(d['size']*5).astype(int)
    weights=d['size']*(1+.22*d.season+.18*(d.day<5)); counts=r.multinomial(250000,weights/weights.sum()); d['admissions']=counts
    e=d.loc[d.index.repeat(counts),['date','hospital']].reset_index(drop=True); m=len(e)
    e['department']=r.choice(DEPTS,m); e['age']=r.integers(18,90,m); e['acuity']=r.integers(1,6,m); e['prior_visits']=r.poisson(1.5,m); e['emergency']=r.binomial(1,.6,m)
    e['los_days']=np.clip(np.ceil(r.gamma(2, .6,m)+.65*e.acuity+.035*(e.age-18)+.35*e.prior_visits+.7*e.emergency),1,25).astype(int)
    e['prolonged']=(e.los_days>=7).astype(int)
    # Midnight census: admission day included, discharge day excluded.
    delta=pd.concat([e[['hospital','date']].assign(delta=1),e[['hospital','date']].assign(date=e.date+pd.to_timedelta(e.los_days,unit='D'),delta=-1)]).groupby(['hospital','date']).delta.sum()
    d['occupied']=delta.reindex(pd.MultiIndex.from_frame(d[['hospital','date']]),fill_value=0).to_numpy(); d['occupied']=d.groupby('hospital').occupied.cumsum(); d['occupancy']=d.occupied/d.beds
    cut=pd.Timestamp('2025-07-01'); a=d.date<cut; b=e.date<cut
    f=['day','season','size']; reg=HistGradientBoostingRegressor(max_iter=80,random_state=42).fit(d.loc[a,f],d.loc[a,'admissions']); d['forecast']=np.maximum(0,reg.predict(d[f])); baseline=d.loc[a].groupby('hospital').admissions.mean(); d['baseline']=d.hospital.map(baseline)
    f2=['age','acuity','prior_visits','emergency']; clf=LogisticRegression(max_iter=300).fit(e.loc[b & (e.date+pd.to_timedelta(e.los_days,unit='D')<cut),f2],e.loc[b & (e.date+pd.to_timedelta(e.los_days,unit='D')<cut),'prolonged']); e['risk']=clf.predict_proba(e[f2])[:,1]
    metrics={'forecast_mae':mean_absolute_error(d.loc[~a,'admissions'],d.loc[~a,'forecast']),'baseline_mae':mean_absolute_error(d.loc[~a,'admissions'],d.loc[~a,'baseline']),'auc':roc_auc_score(e.loc[~b,'prolonged'],e.loc[~b,'risk']),'brier':brier_score_loss(e.loc[~b,'prolonged'],e.loc[~b,'risk']),'test_encounters':int((~b).sum()),'test_days':int((~a).sum())}
    return d,e,metrics,reg

DOCS=[('OPS-01','Capacity huddle','Review staffed beds, occupied beds, expected admissions and discharge barriers at daily huddles. Escalate sustained capacity pressure to operations leadership.'),('OPS-02','Discharge coordination','Review anticipated discharge dates and transport, pharmacy and follow-up barriers with the multidisciplinary team. Clinicians retain discharge authority.'),('OPS-03','Emergency flow','Review emergency arrival trends and boarding indicators with the flow coordinator. Escalate bottlenecks without changing clinical triage priorities.'),('OPS-04','Staffing review','Compare forecast demand with staffed capacity and approved staffing plans. Consult staffing leadership before changes.'),('OPS-05','Forecast monitoring','Compare admissions forecasts against actual counts weekly. Investigate drift and seasonal variation.'),('OPS-06','Length of stay review','Use prolonged stay risk only to prioritize operational review; validate barriers with care teams.'),('OPS-07','Data quality','Reconcile admission and discharge timestamps, staffed bed counts and duplicate encounter identifiers.'),('OPS-08','Governance','Apply role-based access, audit logs and minimum necessary access to operational data.'),('OPS-09','Surge planning','Review surge scenarios and approved contingency capacity with incident leadership.'),('OPS-10','Transfer coordination','Review transfer requests with bed management and clinical teams; verify receiving capacity.'),('OPS-11','Weekend planning','Review weekend service availability and discharge coordination before Friday huddles.'),('OPS-12','Human oversight','Forecasts support planning only and must not independently determine care or staffing decisions.'),('OPS-13','Equity monitoring','Assess model performance across relevant populations before operational deployment.'),('OPS-14','Financial scenarios','Validate avoided bed-day assumptions with finance; capacity released is not necessarily cash savings.'),('OPS-15','Model lifecycle','Document training cutoff, feature availability, evaluation and approval before production use.')]
def search(q):
    v=TfidfVectorizer(stop_words='english',ngram_range=(1,2)); x=v.fit_transform([t+' '+s for _,t,s in DOCS]); scores=(x@v.transform([q]).T).toarray().ravel(); return [(DOCS[i],float(scores[i])) for i in np.argsort(scores)[::-1][:3] if scores[i]>0]
def analyze(q,d,e):
    q=q.lower()
    if 'forecast' in q or 'demand' in q: return d.groupby('hospital')[['admissions','forecast']].mean().sort_values('forecast',ascending=False).round(2),'Mean daily admissions and model estimate (selected period)'
    if 'stay' in q or 'risk' in q: return e.groupby('department').agg(encounters=('los_days','size'),mean_stay=('los_days','mean'),mean_risk=('risk','mean')).sort_values('mean_risk',ascending=False).round(2),'Length of stay and modeled prolonged-stay risk'
    if 'occup' in q or 'capacity' in q or 'bed' in q: return d.groupby('hospital').agg(occupied=('occupied','mean'),beds=('beds','mean'),occupancy=('occupancy','mean')).sort_values('occupancy',ascending=False).round(2),'Mean midnight census / staffed beds'
    if 'admission' in q or 'volume' in q or 'emergency' in q: return e.groupby('department').agg(admissions=('age','size'),emergency_admissions=('emergency','sum')).sort_values('admissions',ascending=False),'Admission counts by department'
    return None,'Unsupported question. Try admissions, occupancy, length of stay or demand forecast.'
