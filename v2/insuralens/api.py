from __future__ import annotations
import csv, io, json, os, sqlite3, time, math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from insuralens.model import *

DB=Path(os.environ.get('INSURALENS_DB',str(ART/'history.sqlite3')))
class Profile(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    age:int=Field(ge=18,le=100)
    sex:Literal['female','male']
    bmi:float=Field(ge=10,le=80)
    children:int=Field(ge=0,le=20)
    smoker:Literal['yes','no']
    region:Literal['northeast','northwest','southeast','southwest']
class PredictionRequest(BaseModel):
    profile:Profile
    save:bool=False
class BatchRequest(BaseModel):
    csv_text:str=Field(max_length=150000)
STATE={}
def connect():
    DB.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(DB)
    db.execute('create table if not exists history (id integer primary key, created integer, data text)')
    return db
@asynccontextmanager
async def lifespan(app):
    if not MODEL_PATH.exists(): raise RuntimeError('Train a model first: python -m insuralens.train')
    # The startup scripts generate this trusted local artifact. Do not load arbitrary uploaded models.
    bundle=joblib.load(MODEL_PATH)
    if bundle['report']['data_sha256']!=data_hash() or bundle['report']['version']!=MODEL_VERSION:
        raise RuntimeError('Model artifact is outdated. Train it again.')
    STATE.update(bundle)
    with connect(): pass
    yield
app=FastAPI(title='InsuraLens AI',version=MODEL_VERSION,lifespan=lifespan)
def report(): return STATE['report']
def prediction(profile:Profile,explain=True):
    record=profile.model_dump()
    bounds=report()['bounds']
    warnings=[f'{f} is outside the observed training range ({lo:g}–{hi:g}).' for f,(lo,hi) in bounds.items() if not lo<=record[f]<=hi]
    p=float(predict_nonnegative(STATE['model'],pd.DataFrame([record]))[0])
    radius=report()['interval']['radius']
    result={'profile':record,'estimate':round(p,2),'lower':round(max(0,p-radius),2),'upper':round(p+radius,2),'warnings':warnings,'model':report()['selected_model'],'interval_note':'90% nominal marginal conformal interval; individual coverage is not guaranteed, especially outside the training distribution.'}
    if explain:result['explanation']=local_attribution(STATE['model'],record,report()['baseline'])
    return result
@app.get('/api/health')
def health():return {'status':'ready','model':report()['selected_model'],'version':MODEL_VERSION}
@app.get('/api/analytics')
def analytics(): return report()
@app.post('/api/predict')
def predict(req:PredictionRequest):
    value=prediction(req.profile)
    if req.save:
        with connect() as db:
            db.execute('insert into history(created,data) values(?,?)',(int(time.time()),json.dumps(value)))
    return value
@app.get('/api/history')
def history():
    with connect() as db:
        return [{'id':i,'created':t,**json.loads(d)} for i,t,d in db.execute('select id,created,data from history order by id desc limit 200')]
@app.delete('/api/history')
def clear_history():
    with connect() as db:db.execute('delete from history')
    return {'cleared':True}
@app.post('/api/batch')
def batch(req:BatchRequest):
    reader=csv.DictReader(io.StringIO(req.csv_text.lstrip('\ufeff')))
    if set(reader.fieldnames or [])!=set(FIELDS):raise HTTPException(422,'CSV must contain exactly: '+', '.join(FIELDS))
    rows=[];errors=[];valid=[]
    for i,row in enumerate(reader,2):
        if i>501:raise HTTPException(413,'Maximum 500 data rows per upload.')
        try:
            p=Profile.model_validate(row)
            result=prediction(p,False)
            rows.append({'row':i,**result['profile'],'estimate':result['estimate'],'lower':result['lower'],'upper':result['upper'],'warnings':'; '.join(result['warnings'])})
            valid.append(p.model_dump())
        except ValidationError as e:errors.append({'row':i,'error':'; '.join('.'.join(map(str,x['loc']))+': '+x['msg'] for x in e.errors())})
    drift=[]
    if valid:
        df=pd.DataFrame(valid)
        for field,stats in report()['train_profile'].items():
            mean=float(df[field].mean());shift=abs(mean-stats['mean'])/max(stats['std'],1e-9)
            drift.append({'feature':field,'metric':'standardized mean shift','value':round(shift,3),'flag':shift>.5})
        for f,base in report()['train_categories'].items():
            current=df[f].value_counts(normalize=True).to_dict()
            shift=.5*sum(abs(current.get(k,0)-base.get(k,0)) for k in set(base)|set(current))
            drift.append({'feature':f,'metric':'category distribution distance','value':round(shift,3),'flag':shift>.2})
    return {'rows':rows,'errors':errors,'drift':drift,'note':'Heuristic batch-vs-training drift check; small samples are noisy. No true performance monitoring without observed charges.'}
@app.get('/api/report.pdf')
def pdf():
    r=report();buf=io.BytesIO();styles=getSampleStyleSheet();doc=SimpleDocTemplate(buf)
    story=[Paragraph('InsuraLens AI — Model Evaluation',styles['Title']),Paragraph('Educational cost-estimation report. Not a medical bill, insurance quote, or underwriting decision.',styles['Normal']),Spacer(1,12),
           Paragraph('Selected model: '+r['selected_model'],styles['Heading2']),Paragraph(f"Retrospective holdout: RMSE USD {r['test']['rmse']:,.2f} | MAE USD {r['test']['mae']:,.2f} | R² {r['test']['r2']:.4f}",styles['Normal']),Paragraph(f"Nominal 90% interval; observed test coverage {r['interval']['test_coverage']:.1%}.",styles['Normal']),Spacer(1,12),Paragraph(r['caveat'],styles['Normal']),Spacer(1,12)]
    for heading,table in [('Cross-validation comparison',[['Model','RMSE (USD)','Fold SD']]+[[x['model'],f"{x['cv_rmse']:,.2f}",f"{x['cv_std']:,.2f}"] for x in r['comparison']]),('Subgroup audit',[['Feature','Group','N','MAE','Bias','Coverage']]+[[x['feature'],x['group'],x['n'],f"{x['mae']:,.0f}",f"{x['bias']:,.0f}",f"{x['coverage']:.0%}"] for x in r['subgroups']])]:
        story.append(Paragraph(heading,styles['Heading2']))
        t=Table(table,repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#183f45')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#edf4f2')]),('FONTSIZE',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([t,Spacer(1,14)])
    doc.build(story);buf.seek(0)
    return StreamingResponse(buf,media_type='application/pdf',headers={'Content-Disposition':'attachment; filename=InsuraLens-model-report.pdf'})
dist=ROOT/'frontend'/'dist'
if dist.is_dir():app.mount('/',StaticFiles(directory=dist,html=True),name='frontend')
