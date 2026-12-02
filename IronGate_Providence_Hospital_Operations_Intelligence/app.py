import streamlit as st
import pandas as pd
from engine import build, search, analyze, DOCS
st.set_page_config(page_title='IronGate | Hospital Operations Intelligence',layout='wide')
@st.cache_resource
def load(): return build()
d,e,m,reg=load()
st.title('Hospital Operations Intelligence')
st.caption('Prepared for Providence • IronGate Data Solutions LLC • Independent synthetic demonstration')
st.info('Predict demand. Optimize capacity. Improve care delivery. | Synthetic data only; not for clinical decisions.')
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','Predictive Intelligence','AI Hospital Operations Copilot','Technology & Value'])
h=st.sidebar.selectbox('Hospital',['All hospitals']+sorted(d.hospital.unique().tolist())); period=st.sidebar.selectbox('Historical period',['Held-out: Jul–Dec 2025','All 24 months'])
D=d if h=='All hospitals' else d[d.hospital==h]; E=e if h=='All hospitals' else e[e.hospital==h]
if period.startswith('Held'): D=D[D.date>='2025-07-01']; E=E[E.date>='2025-07-01']
if page=='Executive Overview':
    c=st.columns(4); c[0].metric('Admissions',f'{len(E):,}'); c[1].metric('Midnight occupancy',f'{D.occupied.sum()/D.beds.sum():.1%}'); c[2].metric('Mean stay',f'{E.los_days.mean():.1f} days'); c[3].metric('Emergency admissions',f'{E.emergency.sum():,}')
    st.subheader('Daily admissions and occupied beds'); st.line_chart(D.groupby('date')[['admissions','occupied']].sum()); st.subheader('Capacity by hospital'); t,_=analyze('occupancy',D,E); st.dataframe(t,use_container_width=True)
    st.caption('Census is derived from admission and discharge dates; opening census assumes zero prior encounters. Occupancy can exceed 100% in synthetic scenarios.')
elif page in ['Ask Your Data','AI Hospital Operations Copilot']:
    st.subheader('Operational analytics' if page=='Ask Your Data' else 'Combined operational intelligence')
    q=st.text_input('Ask a question','Which hospitals have the highest occupancy?'); t,msg=analyze(q,D,E); st.write(msg)
    if t is not None: st.dataframe(t,use_container_width=True)
    if page!='Ask Your Data':
        st.subheader('Related operational guidance'); hits=search(q+' capacity forecast discharge' if t is not None else q)
        for (i,title,body),score in hits: st.markdown(f'**{i} · {title}**'); st.write(body)
        st.write('Planning action: review the displayed indicators with operations leadership and validate assumptions before making changes.')
    st.caption('Simulated Cortex Analyst / Agents: predefined keyword routing, not unrestricted natural-language SQL or an LLM.')
elif page=='Ask Your Knowledge':
    q=st.text_input('Search fictional operational guidance','discharge barriers'); hits=search(q)
    if not hits: st.write('No matching documents.')
    for (i,title,body),score in hits: st.markdown(f'**{i} · {title}**'); st.write(body); st.caption(f'TF-IDF similarity: {score:.2f}')
    st.caption('All 15 documents are fictional; simulated Cortex Search.')
elif page=='Predictive Intelligence':
    st.subheader('Chronological holdout evaluation · Jul–Dec 2025'); c=st.columns(4); c[0].metric('Admissions MAE',f'{m["forecast_mae"]:.2f}'); c[1].metric('Baseline MAE',f'{m["baseline_mae"]:.2f}'); c[2].metric('Prolonged stay AUC',f'{m["auc"]:.3f}'); c[3].metric('Brier score',f'{m["brier"]:.3f}')
    st.caption('Network-wide metrics; prolonged stay means ≥7 days. All results are synthetic.')
    st.subheader('Next 14 days · illustrative forecast'); future=pd.DataFrame([(date,row.hospital,row['size']) for date in pd.date_range('2026-01-01',periods=14) for _,row in D.drop_duplicates('hospital').iterrows()],columns=['date','hospital','size']); import numpy as np
    future['day']=future.date.dt.dayofweek; future['season']=np.sin(2*np.pi*future.date.dt.dayofyear/365.25); future['forecast']=reg.predict(future[['day','season','size']]).clip(0); st.line_chart(future.groupby('date').forecast.sum()); st.dataframe(future.groupby('hospital').forecast.sum().round(1).rename('14-day admissions estimate'))
    threshold=st.slider('Prolonged stay risk threshold',0.0,1.0,.5,.05); queue=E[E.risk>=threshold].sort_values('risk',ascending=False); st.write(f'{len(queue):,} historical encounters above threshold (illustrative review queue)'); st.dataframe(queue[['date','hospital','department','acuity','risk']].head(100)); st.caption('Not a live patient queue or a clinical recommendation.')
else:
    st.header('Bring AI to your data. Not your data to AI.'); st.markdown('**Save time. Reduce costs. Minimize security risks.**')
    st.table(pd.DataFrame({'Demo':['Keyword analytics','TF-IDF retrieval','Predictive models','Combined workflow','Streamlit'],'Enterprise target':['Cortex Analyst','Cortex Search','Snowpark ML','Cortex Agents','Streamlit in Snowflake']}))
    st.write('Proposed deployment: governed operational tables → semantic views and search services → validated ML → agent and application. Apply role-based access and auditing.')
    n=st.number_input('Annual admissions',min_value=0,value=100000); fraction=st.slider('Share of admissions with avoidable bed-day opportunity (%)',0,100,5); days=st.number_input('Bed-days released per applicable admission',min_value=0.,value=.5); value=st.number_input('Illustrative value per released bed-day ($)',min_value=0,value=300); released=n*fraction/100*days; st.metric('Illustrative bed-days released',f'{released:,.0f}'); st.metric('Illustrative capacity value',f'${released*value:,.0f}'); st.caption('Scenario only, not validated savings or a Providence estimate. Capacity value is not necessarily cash savings.')
    st.markdown('IronGate Data Solutions LLC | info@irongatedatasolutions.com')
