from pathlib import Path
import hashlib, math, json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT.parent/'data'/'insurance.csv'
ART=ROOT/'artifacts'
FIELDS=['age','sex','bmi','children','smoker','region']
NUM=['age','bmi','children','bmi_smoker_interaction']
CAT=['sex','smoker','region','bmi_category','age_group']
MODEL_PATH=ART/'model.joblib'
METRICS_PATH=ART/'metrics.json'
MODEL_VERSION='2.0.0'
def data_hash(): return hashlib.sha256(DATA.read_bytes()).hexdigest()
def load_data():
    df=pd.read_csv(DATA)
    if set(df.columns)!=set(FIELDS+['charges']): raise ValueError('Invalid dataset schema')
    df=df.drop_duplicates().reset_index(drop=True)
    if df.isna().any().any() or not np.isfinite(df[['age','bmi','children','charges']]).all().all():
        raise ValueError('Dataset contains missing or invalid numeric values')
    if (df.charges<=0).any() or (df.bmi<=0).any() or (df.children<0).any(): raise ValueError('Invalid dataset values')
    for k,allowed in {'sex':['male','female'],'smoker':['yes','no'],'region':['northeast','northwest','southeast','southwest']}.items():
        if not df[k].isin(allowed).all(): raise ValueError('Unexpected '+k)
    return df
class FeatureBuilder(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X):
        out=X[FIELDS].copy()
        out['bmi_category']=pd.cut(out.bmi,[-np.inf,18.5,25,30,np.inf],labels=['Underweight','Normal','Overweight','Obese'],right=False).astype(str)
        out['age_group']=pd.cut(out.age,[-np.inf,30,40,50,60,np.inf],labels=['18-29','30-39','40-49','50-59','60+'],right=False).astype(str)
        out['bmi_smoker_interaction']=out.bmi*(out.smoker=='yes').astype(int)
        return out
def pipeline(estimator,poly=False):
    numeric=Pipeline([('scale',StandardScaler()),('poly',PolynomialFeatures(2,include_bias=False))]) if poly else StandardScaler()
    return Pipeline([('features',FeatureBuilder()),('prep',ColumnTransformer([('num',numeric,NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])),('regressor',estimator)])
def predict_nonnegative(model,df): return np.maximum(0,model.predict(df))
def local_attribution(model,record,baseline):
    """Exact 6-feature Shapley decomposition of a single-reference model prediction.
    Not global SHAP/conditional expectations; derived features recomputed for every coalition."""
    n=len(FIELDS)
    rows=[{f:record[f] if mask&(1<<i) else baseline[f] for i,f in enumerate(FIELDS)} for mask in range(1<<n)]
    values=predict_nonnegative(model,pd.DataFrame(rows))
    contributions=[]
    for i,f in enumerate(FIELDS):
        amount=0.
        for mask in range(1<<n):
            if not mask&(1<<i):
                s=mask.bit_count()
                amount+=math.factorial(s)*math.factorial(n-s-1)/math.factorial(n)*(values[mask|(1<<i)]-values[mask])
        contributions.append({'feature':f,'value':record[f],'contribution':round(float(amount),2)})
    return {'baseline':round(float(values[0]),2),'contributions':contributions,'method':'Exact single-reference Shapley values (associational, not causal).'}
