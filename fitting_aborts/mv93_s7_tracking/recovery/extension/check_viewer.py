# %% Test the local frame viewer in a fresh headless browser profile.
import json,subprocess,tempfile,time,urllib.request,base64,websocket
from pathlib import Path
import os,sys,csv
full = True
base = Path(os.environ["MV93_RUN"])/'recovery'/'extension'
with (base/'trial_index.csv').open() as f:
    rows = list(csv.DictReader(f))
example = int(next(r['trial'] for r in rows if r['shortlist']=='True' and r['rt_band']=='>200–350'))
with tempfile.TemporaryDirectory() as tmp:
    chrome=subprocess.Popen(['google-chrome','--headless','--disable-background-networking','--disable-sync','--no-default-browser-check','--no-first-run','--disable-dev-shm-usage','--remote-debugging-port=0','--user-data-dir='+tmp,'--window-size=1240,970','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        portfile=Path(tmp)/'DevToolsActivePort'
        for _ in range(80):
            if portfile.exists():break
            time.sleep(.1)
        addr='http://127.0.0.1:'+portfile.read_text().splitlines()[0]
        tabs=json.load(urllib.request.urlopen(addr+'/json/list'))
        page=next(t for t in tabs if t['type']=='page')
        sock=websocket.create_connection(page['webSocketDebuggerUrl'],suppress_origin=True,timeout=12)
        def request(method,**kw):
            sock.send(json.dumps(dict(id=1,method=method,params=kw)))
            while True:
                data=json.loads(sock.recv())
                if 'id' in data:
                    assert 'error' not in data and 'exceptionDetails' not in data.get('result',{}),str(data)[:320]
                    return data['result']
        def evaluate(expression):
            return request('Runtime.evaluate',expression=expression,returnByValue=True,awaitPromise=True)['result']['value']
        request('Page.navigate',url=(base/'review.html').as_uri())
        def ready():
            for _ in range(120):
                time.sleep(.05)
                if evaluate("typeof frames!=='undefined' && Array.isArray(frames) && frames.length>0 && (full ? frames[i].displayWidth===700 && frames.length===r.series.length : frames[i].complete && frames[i].naturalWidth===700)"):
                    return
            raise RuntimeError(evaluate("document.getElementById('why')?.textContent"))
        ready()
        assert evaluate(f"data.length==={len(rows)} && rows.length===108 && rows.every(q=>q.short && q.through_exit) && r.series[i][2]===r.start")
        evaluate(f"el('jump').value={example};el('go').click();true")
        ready()
        assert evaluate(f"r.trial==={example} && Math.abs(r.series[i][0])<13")
        evaluate("el('group').value='all';update(data.find(q=>q.trial===r.trial));true")
        ready()
        evaluate("el('exit').click();true")
        ready()
        assert evaluate("Math.abs(r.series[i][1])<13 && r.through_exit && r.series[i][2]===r.end && r.series[i][6]!=null && ctx.getImageData(0,0,700,500).data.some(x=>x>0)")
        (base/'preview.png').write_bytes(base64.b64decode(request('Page.captureScreenshot',format='png')['data']))
        for operation in ["el('forward').click()","el('back').click()","el('tracked').click();el('raw').click()","el('next').click()","el('prev').click()","el('type').value='fail';update()"]:
            evaluate(operation+';true')
            ready()
        assert evaluate("rows.length")==sum(r['tier']=='unresolved' for r in rows)
        for kind,n in [('short',108),('new',1265),('first',617),('flag',25),('original',6119),('pass',8001),('motion',8149),('relative',148)]:
            evaluate(f"el('type').value='{kind}';update();true")
            ready()
            assert evaluate("rows.length")==n
        evaluate("el('model').click();el('peak').click();true")
        assert evaluate("r.series[i][2]===r.peak && r.tier==='motion_only' && r.series[i][6]!=null && r.series[i][10]!=null")
        evaluate("el('type').value='pass';el('rt').value='2';update();true")
        ready()
        assert evaluate("rows.length===2249 && rows.every(q=>q.rt_ms>200 && q.rt_ms<=350 && q.through_exit)")
        target=int(rows[-1]['trial'])
        evaluate(f"el('jump').value={target};el('go').click();true")
        ready()
        assert evaluate(f"r.trial==={target} && Number(el('group').value)===r.session")
        evaluate("el('sound').click();el('play').click();true")
        time.sleep(.23)
        assert evaluate("i>nearest(0)")
        print('Viewer controls and images passed')
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
        time.sleep(.3)
