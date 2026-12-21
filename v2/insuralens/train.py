"""Model comparison, tuning, calibration, and held-out audit. Run python -m insuralens.train."""
import argparse, json, os, warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,KFold,GridSearchCV
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from insuralens.model import *
def metrics(y,p):
    p=np.maximum(0,p);return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)),'bias':float(np.mean(np.asarray(y)-p))}
def candidates(extra=False):
    c=[('Mean baseline',DummyRegressor(),{},False),('Linear Regression',LinearRegression(),{},False),
       ('Polynomial Regression',LinearRegression(),{},True),('Ridge',Ridge(),{'regressor__alpha':[0.1,1,10]},False),
       ('Lasso',Lasso(max_iter=10000),{'regressor__alpha':[1,10,50]},False),
       ('Elastic Net',ElasticNet(max_iter=10000),{'regressor__alpha':[1,10],'regressor__l1_ratio':[.3,.7]},False),
       ('Decision Tree',DecisionTreeRegressor(random_state=42),{'regressor__max_depth':[3,5,8],'regressor__min_samples_leaf':[5,15]},False),
       ('Random Forest',RandomForestRegressor(n_estimators=120,random_state=42,n_jobs=1),{'regressor__max_depth':[4,8,None],'regressor__min_samples_leaf':[4,12]},False),
       ('Gradient Boosting',GradientBoostingRegressor(random_state=42),{'regressor__max_depth':[2,3],'regressor__n_estimators':[80,150],'regressor__learning_rate':[.05,.1]},False),
       ('Hist Gradient Boosting',HistGradientBoostingRegressor(random_state=42),{'regressor__max_leaf_nodes':[7,15],'regressor__l2_regularization':[0,2]},False)]
    if extra:
        from xgboost import XGBRegressor
        from catboost import CatBoostRegressor
        c += [('XGBoost',XGBRegressor(n_jobs=1,random_state=42,verbosity=0),{'regressor__max_depth':[2,3],'regressor__n_estimators':[100,180]},False),('CatBoost',CatBoostRegressor(verbose=False,thread_count=1,random_seed=42,allow_writing_files=False),{'regressor__depth':[3,5],'regressor__iterations':[100,200]},False)]
    return c
def run(extra=False):
    ART.mkdir(exist_ok=True)
    df=load_data(); X=df[FIELDS]; y=df.charges
    X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    X_fit,X_cal,y_fit,y_cal=train_test_split(X_dev,y_dev,test_size=.2,random_state=43)
    cv=KFold(5,shuffle=True,random_state=44)
    results=[]; winner=None; best=float('inf')
    from sklearn.metrics import make_scorer
    scorer=make_scorer(lambda y,p:float(np.sqrt(mean_squared_error(y,np.maximum(0,p)))),greater_is_better=False)
    for name,model,params,poly in candidates(extra):
        search=GridSearchCV(pipeline(model,poly),params,cv=cv,scoring=scorer,n_jobs=1,refit=True,error_score='raise')
        search.fit(X_fit,y_fit)
        score=-float(search.best_score_)
        row={'model':name,'cv_rmse':score,'cv_std':float(search.cv_results_['std_test_score'][search.best_index_]),'params':search.best_params_}
        results.append(row)
        print(f'{name}: CV RMSE {score:.2f}',flush=True)
        if score<best: best=score;winner=(name,search.best_estimator_)
    name,model=winner
    cal_err=np.abs(np.asarray(y_cal)-predict_nonnegative(model,X_cal))
    rank=min(len(cal_err),int(np.ceil((len(cal_err)+1)*.9)))
    radius=float(np.sort(cal_err)[rank-1])
    pred=predict_nonnegative(model,X_test)
    actual=np.asarray(y_test);residual=actual-pred
    covered=(actual>=np.maximum(0,pred-radius))&(actual<=pred+radius)
    audit=[]
    for field in ['sex','smoker','region']:
        for value in sorted(X_test[field].unique()):
            mask=(X_test[field]==value).to_numpy()
            audit.append({'feature':field,'group':str(value),'n':int(mask.sum()),**metrics(actual[mask],pred[mask]),'coverage':float(covered[mask].mean())})
    for value,mask in [('18–29',X_test.age<30),('30–49',X_test.age.between(30,49)),('50–64',X_test.age>=50)]:
        mask=mask.to_numpy();audit.append({'feature':'age','group':value,'n':int(mask.sum()),**metrics(actual[mask],pred[mask]),'coverage':float(covered[mask].mean())})
    high=actual>=np.quantile(actual,.9)
    imp=permutation_importance(model,X_test,y_test,scoring=scorer,n_repeats=5,random_state=42,n_jobs=1)
    baseline={f:float(X_fit[f].median()) if f=='bmi' else int(X_fit[f].median()) if f in ['age','children'] else str(X_fit[f].mode()[0]) for f in FIELDS}
    bounds={f:[float(X_fit[f].min()),float(X_fit[f].max())] for f in ['age','bmi','children']}
    train_profile={f:{'mean':float(X_fit[f].mean()),'std':float(X_fit[f].std())} for f in ['age','bmi','children']}
    train_categories={f:{str(k):float(v) for k,v in X_fit[f].value_counts(normalize=True).items()} for f in ['sex','smoker','region']}
    report={'version':MODEL_VERSION,'data_sha256':data_hash(),'dataset_rows':len(df),'fit_rows':len(X_fit),'calibration_rows':len(X_cal),'test_rows':len(X_test),'selected_model':name,
            'comparison':sorted(results,key=lambda r:r['cv_rmse']),'test':metrics(actual,pred),'interval':{'nominal':.9,'radius':radius,'test_coverage':float(covered.mean()),'calibration_n':len(X_cal)},'high_cost':{'n':int(high.sum()),**metrics(actual[high],pred[high])},
            'subgroups':audit,'importance':[{'feature':f,'rmse_increase':float(v)} for f,v in sorted(zip(FIELDS,imp.importances_mean),key=lambda t:-t[1])],
            'baseline':baseline,'bounds':bounds,'train_profile':train_profile,'train_categories':train_categories,'points':[{'actual':round(float(a),2),'predicted':round(float(p),2)} for a,p in zip(actual,pred)],
            'observed':{'mean_charges':float(df.charges.mean()),'smoking':[{'group':str(k),'mean':float(v),'n':int((df.smoker==k).sum())} for k,v in df.groupby('smoker').charges.mean().items()],
            'region':[{'group':str(k),'mean':float(v),'n':int((df.region==k).sum())} for k,v in df.groupby('region').charges.mean().items()]},
            'caveat':'Historical test partition was already used in V1; this is a retrospective audit, not external validation. Selection and interval calibration do not use that partition.'}
    # Write only artifacts trained locally; never load original ZIP joblib files.
    temp=ART/'model.tmp'; joblib.dump({'model':model,'report':report},temp);os.replace(temp,MODEL_PATH)
    temp_metrics=ART/'metrics.tmp';temp_metrics.write_text(json.dumps(report,indent=2));os.replace(temp_metrics,METRICS_PATH)
    print('Selected',name,'test',report['test'],'coverage',report['interval']['test_coverage'],flush=True)
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--extra',action='store_true',help='Include installed XGBoost and CatBoost');run(parser.parse_args().extra)
