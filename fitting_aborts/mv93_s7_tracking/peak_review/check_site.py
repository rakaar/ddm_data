# %% Browser checks use a separate loopback listener, profile and review database.
import base64, csv, json, os, subprocess, sys, tempfile, time, urllib.request, websocket
from pathlib import Path

site = Path(os.environ["MV93_RUN"])/'peak_review'
port = 18743
# Simulate a remote browser's local forward, preserving its Host and Origin on every request.
address = 'http://localhost:36971/'
with tempfile.TemporaryDirectory() as tmp:
    profile = Path(tmp)/'chrome'
    test = subprocess.Popen([sys.executable, str(Path(__file__).with_name('serve.py'))],
        env=dict(os.environ, REVIEW_PORT=str(port), REVIEW_DB=tmp+'/test.sqlite3', REVIEW_TAIL_IP=''),
        stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen(['google-chrome','--headless','--disable-background-networking','--disable-sync',
        f'--host-resolver-rules=MAP localhost:36971 127.0.0.1:{port}',
        '--no-default-browser-check','--no-first-run','--disable-dev-shm-usage','--remote-debugging-port=0',
        '--user-data-dir='+str(profile),'--window-size=1440,960','about:blank'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for i in range(100):
            if (profile/'DevToolsActivePort').exists():break
            time.sleep(.1)
        assert test.poll() is None
        addr='http://127.0.0.1:'+(profile/'DevToolsActivePort').read_text().splitlines()[0]
        tabs=json.load(urllib.request.urlopen(addr+'/json/list'))
        page=next(t for t in tabs if t['type']=='page')
        sock=websocket.create_connection(page['webSocketDebuggerUrl'],suppress_origin=True,timeout=180)
        def request(method,**kw):
            sock.send(json.dumps(dict(id=1,method=method,params=kw)))
            while True:
                data=json.loads(sock.recv())
                if 'id' in data:
                    assert 'error' not in data and 'exceptionDetails' not in data.get('result',{}),str(data)[:700]
                    return data['result']

        def evaluate(expression):
            return request('Runtime.evaluate',expression=expression,returnByValue=True,awaitPromise=True)['result'].get('value')

        def wait_for(check):
            for i in range(140):
                time.sleep(.05)
                if evaluate(check):return
            raise RuntimeError([check,evaluate('document.body.innerText.slice(0,600)')])

        ready="typeof trial!=='undefined' && !!trial && !!pixels && $('loading').hidden"
        def screenshot(name,width,height):
            request('Emulation.setDeviceMetricsOverride',width=width,height=height,deviceScaleFactor=1,mobile=width<600)
            time.sleep(.15)
            assert evaluate("document.documentElement.scrollWidth<=innerWidth")
            (site/(name+'.png')).write_bytes(base64.b64decode(request('Page.captureScreenshot',format='png')['data']))

        # %% Check a fresh page, video controls and both samples.
        request('Page.navigate',url=address)
        wait_for(ready)
        assert evaluate("frame===trial.start && visible().length===100 && band===0 && catalog.trials.length===224")
        first=evaluate('trial.id')
        screenshot('desktop',1440,960)
        screenshot('laptop',1280,800)
        evaluate("$('play').click()")
        wait_for('frame>trial.start && playing')
        evaluate("pause();$('sound').click();$('forward').click()")
        assert evaluate("frame===trial.start+1")
        evaluate("$('exit').click();$('back').click()")
        assert evaluate("frame===trial.end-1")
        evaluate("$('restrict').click();$('loop').click();$('sound').click();$('play').click()")
        wait_for("!playing && frame===trial.end")
        evaluate("$('restrict').click();$('loop').click()")
        evaluate("for(const id of ['sides','dlc','bright','tracked','trail']){$(id).click();$(id).click()}$('zoom').click()")
        assert evaluate('zoomIndex===1')
        evaluate("$('zoom').click();$('zoom').click();document.querySelector('[data-peak=\"1\"]').click()")
        wait_for(ready)
        assert evaluate('band===1 && visible().length===100 && trial.rt>200 && trial.rt<=350')
        screenshot('mobile',390,844)
        second=evaluate('trial.id')
        evaluate("$('random').click()")
        wait_for(ready)
        assert evaluate('trial.id')!=second
        for band,count in [(1,11),(0,13)]:
            evaluate(f"""document.querySelector('[data-peak="{band}"]').click();$('filter').value='extras';$('filter').onchange()""")
            wait_for(ready)
            assert evaluate('trial.extra && visible().length')==count
        evaluate("$('jump').value=catalog.trials.find(t=>!t.extra && !t.center).id;$('searchBox').requestSubmit()")
        wait_for(ready)
        assert evaluate("!trial.center && $('labelCenter').textContent==='Feature'")
        evaluate("$('exit').click()")
        screenshot('movement_only',1390,920)
        evaluate("loadTrial(catalog.trials.reduce((a,b)=>a.rt<b.rt?a:b))")
        wait_for(ready)
        assert evaluate("$('rail').classList.contains('short')")
        screenshot('shortest',1260,820)
        evaluate(f"$('jump').value={first};$('searchBox').requestSubmit()")
        wait_for(ready)

        # %% Save and reload, mark a camera frame, export, and check trial diagnostics.
        evaluate("""$('exit').click();$('mark').click();document.querySelector('[data-grade="good"]').click();
            $('note').value='Verifying "quoted", note';$('note').dispatchEvent(new Event('input'))""")
        wait_for("!busy.size&&!pending.size&&!failed.size && $('saveState').textContent==='Saved'")
        request('Page.reload',ignoreCache=True)
        time.sleep(.2)
        wait_for(ready)
        assert evaluate("""status(trial.id)==='good' && $('note').value==='Verifying "quoted", note' && $('progress').textContent==='1 / 200 reviewed'""")
        evaluate("$('marked').click()")
        assert evaluate('frame===trial.end')
        for button in ['info','help','quality']:
            evaluate(f"$('{button}').click()")
            assert evaluate("$('dialog').open && $('content').innerText.length>100")
            if button=='quality':
                assert evaluate("$('content').innerText.includes('3,838')")
                screenshot('quality',1360,890)
            evaluate("$('close').click()")
        request('Browser.setDownloadBehavior',behavior='allow',downloadPath=tmp)
        evaluate("$('export').click()")
        download=Path(tmp)/'MV93_S7_tracking_review.csv'
        for i in range(100):
            if download.exists():break
            time.sleep(.05)
        with download.open(encoding='utf-8-sig') as file:
            rows=list(csv.DictReader(file))
        assert len(rows)==224 and sum(r['sample']=='random' for r in rows)==200
        assert rows[0]['review']=='good' and rows[0]['note']=='Verifying "quoted", note'
        assert int(rows[0]['marked_frame0'])==evaluate('trial.frames[trial.end][1]')
        print('Browser interaction, ratings and CSV passed',flush=True)

        # %% Decode each served clip through the actual player and check every original byte.
        verified=evaluate("""(async()=>{
          let total=0;
          for(const row of catalog.trials){
            await loadTrial(row);
            if(!pixels)throw Error('Missing trial '+row.id);
            const f=row.frames;
            if(!(f[row.start][0]<=0 && f[row.start+1][0]>0 && f[row.end][0]<=row.rt && f[row.end+1][0]>row.rt))throw Error('Wrong timing '+row.id);
            if(!f.every((p,i)=>(p[2]!=null)===(i>=row.start && i<=row.end)))throw Error('Missing coordinate '+row.id);
            if(!f.slice(row.start,row.end+1).every(p=>Math.abs(p[2]-clamp(focusX,55,645))<55 && Math.abs(p[3]-clamp(focusY,173/6,500-173/6))<173/6))throw Error('Outside detail crop '+row.id);
            const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',pixels));
            if(Array.from(bytes,x=>x.toString(16).padStart(2,'0')).join('')!==row.digest)throw Error('Bad trial '+row.id);
            total+=row.frames.length
          }
          return total
        })()""")
        assert verified==10650
        print(verified,'camera frames verified in browser')
    finally:
        chrome.terminate()
        test.terminate()
        chrome.wait(timeout=8)
        test.wait(timeout=8)
