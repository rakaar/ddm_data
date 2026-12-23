# %% Read-only isolated Sol vision calls using the signed-in Codex subscription. One job per group of images and view.
import base64,json,os,signal,subprocess,sys,tempfile,time,csv
from pathlib import Path
base=Path(sys.argv[1]).resolve()
out=base/'responses'
ctx=base
with (base/'plan.csv').open() as f:plan=list(csv.DictReader(f))
settings=sorted(set(r['job'] for r in plan))
jobs=sys.argv[2:]
assert jobs and all(j in settings or j=='limits' for j in jobs)
env=os.environ.copy()
for key in ('OPENAI_API_KEY','CODEX_API_KEY','OPENAI_BASE_URL','CODEX_ACCESS_TOKEN','OPENAI_ORG_ID'):
    env.pop(key,None)
assert 'using ChatGPT' in subprocess.run(['codex','login','status'],env=env,stderr=subprocess.STDOUT,stdout=subprocess.PIPE,text=True,check=True).stdout
flags=['--disable='+f for f in ('memories','multi_agent','apps','plugins','shell_tool','unified_exec','view_image','image_generation','shell_snapshot')]
cmd=['codex','app-server','--listen','stdio://','-c','web_search="disabled"','-c','service_tier="default"','--enable=skip_host_skill_discovery',*flags]
def send(method,params,idx=None):
    msg=dict(method=method,params=params)
    if idx is not None:msg['id']=idx
    proc.stdin.write(json.dumps(msg)+'\n')
    proc.stdin.flush()
def receive(idx):
    while True:
        line=proc.stdout.readline()
        if not line:raise RuntimeError('client closed: '+proc.stderr.read()[-600:])
        event=json.loads(line)
        if 'id' in event:
            if 'method' in event:raise RuntimeError(event['method'])
            assert event['id']==idx
            if 'error' in event:raise RuntimeError(str(event['error'])[:500])
            return event['result']
        if idx is None:return event
def text_part(t):return dict(type='text',text=t)
def picture(name):
    raw=(ctx/'inputs'/(name+'.png')).read_bytes()
    return dict(type='image',url='data:image/png;base64,'+base64.b64encode(raw).decode(),detail='high')
instructions=dict(brief=(base/'task.txt').read_text(),system="You are a precise visual annotator. Your only inputs are the supplied pictures and text. Return exactly the requested JSON array.")
with tempfile.TemporaryDirectory(prefix='rat_frames_') as work:
    proc=subprocess.Popen(cmd,cwd=work,env=env,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=1)
    try:
        signal.alarm(50)
        send('initialize',{'clientInfo':{'name':'mv_pose_check','title':'MV pose test','version':'1.0'},'capabilities':{'experimentalApi':True}},1)
        receive(1)
        send('initialized',{})
        for job in jobs:
            signal.alarm(60)
            send('account/rateLimits/read',{},2)
            result=receive(2)
            quota=result['rateLimits']
            print('window',quota.get('primary'),flush=True)
            used={k:(quota.get(k) or {}).get('usedPercent') for k in ('primary','secondary')}
            print(time.strftime('%T'),job,'quota used (%)',used,'ordinary usage allowed',result.get('ordinaryUsageAllowed'),flush=True)
            if job=='limits':continue
            if result.get('ordinaryUsageAllowed') is not True or used['primary'] is None or used['primary']>=33 or abs((quota['primary'].get('resetsAt') or 0)-1798322348)>120 or quota['primary'].get('windowDurationMins')!=10080 or (used['secondary'] or 0)>=70:raise RuntimeError('Near usage limit. Stopping.')
            effort='high'
            model='gpt-6.2-sol'
            path=out/(job+'.json')
            if path.exists():continue
            ids=[r['panel'] for r in plan if r['job']==job]
            send('thread/start',dict(model=model,modelProvider='openai',ephemeral=True,cwd=work,approvalPolicy='never',sandbox='read-only',baseInstructions=instructions['system'],developerInstructions='Use only the supplied pictures and text. Do not call tools. Return only the JSON array of initial placements.',config={'model_reasoning_effort':effort,'project_doc_max_bytes':0}),3)
            thread=receive(3)
            actual={k:thread.get(k) for k in ('model','modelProvider','reasoningEffort','serviceTier')}
            print(time.strftime('%T'),job,actual,flush=True)
            assert actual['model']==model and actual['reasoningEffort']==effort and actual['modelProvider']=='openai' and actual['serviceTier'] not in ['fast','priority']
            tid=thread['thread']['id']
            content=[text_part(instructions['brief'])]
            for k in ['E01','E02','E03']:content.extend([text_part('Human demonstration '+k),picture(k)])
            content.append(text_part('Now label targets '+', '.join(ids)+'.'))
            for k in ids:content.extend([text_part(k+' neighbors only'),picture(job+'/'+k+'_neighbors'),text_part(k+' unmarked test image'),picture(job+'/'+k)])
            start=time.monotonic()
            signal.alarm(480)
            send('turn/start',dict(threadId=tid,model=model,effort=effort,input=content),4)
            turn=receive(4)
            messages=[]; kinds=[]; usage=None
            while True:
                event=receive(None)
                method=event['method']
                p=event.get('params',{})
                if p.get('threadId')!=tid:continue
                if method=='thread/tokenUsage/updated':usage=p['tokenUsage']['total']
                if method=='model/rerouted':raise RuntimeError('Model reroute detected')
                if method=='error':print('event',str(p.get('error',{}).get('message'))[:220],flush=True)
                if method=='item/completed':
                    item=p['item']
                    kinds.append(item['type'])
                    if item['type']=='agentMessage':messages.append(item['text'])
                if method=='turn/completed':
                    if p['turn']['status']!='completed':raise RuntimeError(str(p['turn'].get('error'))[:350])
                    break
            rec=dict(job=job,settings=actual,ids=ids,seconds=round(time.monotonic()-start,3),usage=usage,items=kinds,messages=messages)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec,indent=2))
            tmp.rename(path)
            print(time.strftime('%T'),job,'done',rec['seconds'],usage,kinds,flush=True)
            assert set(kinds)<=set(['userMessage','agentMessage','reasoning'])
            t=messages[-1]
            rows=json.loads(t[t.index('['):t.rindex(']')+1])
            assert [r['id'] for r in rows]==ids
            send('thread/unsubscribe',dict(threadId=tid),5)
            receive(5)
    finally:
        signal.alarm(0)
        proc.terminate()
        proc.wait(timeout=10)
