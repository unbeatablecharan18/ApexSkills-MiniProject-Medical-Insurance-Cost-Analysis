import os, tempfile, unittest
from pathlib import Path
from fastapi.testclient import TestClient
from insuralens import api
from insuralens.model import FIELDS,load_data,predict_nonnegative
import pandas as pd
P=dict(age=35,sex='female',bmi=27.,children=1,smoker='no',region='northeast')
class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        api.DB=Path(cls.temp.name)/'test.sqlite3'
        cls.client=TestClient(api.app);cls.client.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None);cls.temp.cleanup()
    def test_dataset(self):
        d=load_data();self.assertEqual(len(d),1337);self.assertEqual(d.duplicated().sum(),0)
    def test_analytics(self):
        r=self.client.get('/api/analytics').json()
        self.assertEqual(r['fit_rows']+r['calibration_rows']+r['test_rows'],r['dataset_rows'])
        self.assertEqual(r['selected_model'],min(r['comparison'],key=lambda x:x['cv_rmse'])['model'])
        self.assertGreaterEqual(len(r['comparison']),10)
        self.assertEqual(r['interval']['nominal'],.9)
    def test_explanation(self):
        r=self.client.post('/api/predict',json={'profile':P}).json()
        self.assertGreaterEqual(r['estimate'],0)
        self.assertLessEqual(r['lower'],r['estimate']);self.assertGreaterEqual(r['upper'],r['estimate'])
        self.assertAlmostEqual(r['estimate'],r['explanation']['baseline']+sum(x['contribution'] for x in r['explanation']['contributions']),delta=.05)
        self.assertEqual({x['feature'] for x in r['explanation']['contributions']},set(FIELDS))
    def test_boundary_and_invalid(self):
        r=self.client.post('/api/predict',json={'profile':{**P,'age':90}})
        self.assertEqual(r.status_code,200);self.assertTrue(r.json()['warnings'])
        for p in [{**P,'age':12},{**P,'smoker':'unknown'},{**P,'bmi':-10},{**P,'children':1.5},{**P,'charges':10000}]:
            self.assertEqual(self.client.post('/api/predict',json={'profile':p}).status_code,422)
    def test_history_opt_in(self):
        c=self.client;c.delete('/api/history')
        c.post('/api/predict',json={'profile':P})
        self.assertEqual(c.get('/api/history').json(),[])
        c.post('/api/predict',json={'profile':P,'save':True})
        self.assertEqual(len(c.get('/api/history').json()),1)
        c.delete('/api/history');self.assertEqual(c.get('/api/history').json(),[])
    def test_batch(self):
        csv='age,sex,bmi,children,smoker,region\n35,female,27,1,no,northeast\n2,male,20,0,no,southwest\n90,male,27,0,yes,southeast'
        r=self.client.post('/api/batch',json={'csv_text':csv}).json()
        self.assertEqual(len(r['rows']),2);self.assertEqual(len(r['errors']),1);self.assertEqual(len(r['drift']),6)
        self.assertTrue(r['rows'][1]['warnings'])
        self.assertEqual(self.client.post('/api/batch',json={'csv_text':'bad,header\na,b'}).status_code,422)
    def test_pdf(self):
        r=self.client.get('/api/report.pdf');self.assertEqual(r.status_code,200);self.assertTrue(r.content.startswith(b'%PDF'))
    def test_frontend(self):
        r=self.client.get('/');self.assertEqual(r.status_code,200);self.assertIn('InsuraLens',r.text)
    def test_health(self):
        self.assertEqual(self.client.get('/api/health').json()['status'],'ready')
if __name__=='__main__':unittest.main()
