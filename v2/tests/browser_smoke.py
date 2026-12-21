"""Run separately with Playwright and a compatible Chromium binary."""
import os,subprocess,tempfile,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
 env=dict(os.environ,INSURALENS_DB=str(Path(tmp)/'test.sqlite3'))
 server=subprocess.Popen(['python','-m','uvicorn','insuralens.api:app','--host','127.0.0.1','--port','8765'],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:
    for _ in range(50):
        try:urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=1).close();break
        except Exception:time.sleep(.2)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1440,'height':960})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:8765/')
        expect(page.get_by_text('Understand the cost.')).to_be_visible()
        page.screenshot(path=str(ROOT/'dashboard-preview.png'),full_page=True)
        page.get_by_role('button',name='Cost estimator').click()
        page.get_by_label('Save this estimate to local history').check()
        page.get_by_role('button',name='Estimate charges',exact=True).click()
        expect(page.get_by_text('Why this estimate?')).to_be_visible()
        page.locator('section').filter(has_text='What-if comparison').get_by_label('Age',exact=True).fill('50')
        page.get_by_role('button',name='Compare scenarios').click()
        expect(page.get_by_text('Difference:')).to_be_visible()
        page.evaluate('window.scrollTo(0,0)')
        page.screenshot(path=str(ROOT/'prediction-preview.png'),full_page=True)
        page.get_by_role('button',name='Model evaluation').click()
        expect(page.get_by_text('Actual vs. predicted')).to_be_visible()
        page.get_by_role('button',name='Subgroup audit').click()
        expect(page.get_by_text('Subgroup performance')).to_be_visible()
        page.get_by_role('button',name='Batch & drift').click()
        page.locator('input[type=file]').set_input_files({'name':'sample.csv','mimeType':'text/csv','buffer':b'age,sex,bmi,children,smoker,region\n35,female,27,1,no,northeast\n2,male,22,0,no,southeast'})
        page.get_by_role('button',name='Process CSV').click()
        expect(page.get_by_text('Results: 1 valid · 1 errors')).to_be_visible()
        expect(page.get_by_text('Input drift check')).to_be_visible()
        page.get_by_role('button',name='Prediction history').click()
        expect(page.get_by_text('Age 35 · BMI 27 · Non-smoker')).to_be_visible()
        with page.expect_download() as d:page.get_by_role('link',name='Model report').click()
        assert d.value.suggested_filename.endswith('.pdf')
        page.on('dialog',lambda d:d.accept())
        page.get_by_role('button',name='Clear history').click()
        expect(page.get_by_text('No saved estimates yet.')).to_be_visible()
        page.set_viewport_size({'width':390,'height':844})
        page.get_by_role('button',name='Overview').click()
        expect(page.get_by_text('Understand the cost.')).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        assert not errors,errors
        browser.close()
        print('Browser workflow PASS: estimate, explanation, what-if, comparison, subgroup, CSV/drift, history, PDF, mobile width')
 finally:
    server.terminate();server.wait(timeout=10)
