# %% Test the local frame viewer in a fresh headless browser profile.
import json,subprocess,tempfile,time,urllib.request,base64,websocket
from pathlib import Path
import os,sys,csv
full = True
base = Path(os.environ["MV93_RUN"])/'recovery'/'extension'/'final_pass'
with (base/'decisions_275.csv').open() as f:
    rows = list(csv.DictReader(f))
example = 30675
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
        assert evaluate("data.length===275 && rows.length===275 && r.series[i][2]===r.start")
        for kind,n in [('central',130),('zoom',8),('side',134),('partial',3),('flag',7)]:
            evaluate(f"el('type').value='{kind}';update();true")
            ready()
            assert evaluate("rows.length")==n
        evaluate("el('type').value='all';el('rt').value='2';update();true")
        ready()
        assert evaluate('rows.length===103 && rows.every(q=>q.rt_ms>200 && q.rt_ms<=350 && q.through_exit)')
        for t in (18851,19768,27929,30675,35093):
            evaluate(f"el('jump').value={t};el('go').click();true")
            ready()
            assert evaluate(f'r.trial==={t} && r.series[i][2]===r.start && r.series[i][8]===0')
            if t==18851:
                assert evaluate('r.series.filter(p=>p[10]===r.start).length===33 && r.series.filter(p=>p[10]===r.start+33).length===33 && r.series.find(p=>p[2]===r.start+33)[8]===0')
            if t==27929:
                evaluate("el('feature').selectedIndex=1;el('feature').onchange();true")
                assert evaluate("el('feature').value.startsWith('Segments') && r.series[i][6]!=null")
            evaluate("el('exit').click();true")
            assert evaluate("r.series[i][2]===r.end && ctx.getImageData(0,0,700,500).data.some(x=>x>0)")
            if t==19768:assert evaluate("r.series[i][1]<-42")
            if t==30675:
                assert evaluate("r.series[i][6]!=null && el('feature').value.includes('cap')")
                (base/'preview.png').write_bytes(base64.b64decode(request('Page.captureScreenshot',format='png')['data']))
        evaluate("el('sound').click();el('play').click();true")
        time.sleep(.25)
        assert evaluate("i>nearest(0)")
        print('Viewer passed. All filters, preview decoding, playback, feature switch, reference resets, exit gaps and RT selection checked.')
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
        time.sleep(.3)
