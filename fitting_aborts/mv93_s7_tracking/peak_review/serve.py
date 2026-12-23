# %% Single-reviewer server. Only the sampled clips and listed application files are addressable.
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import threading
from urllib.parse import urlsplit

app = Path(__file__).parent
site = Path(os.environ["MV93_RUN"])/'peak_review'
public = site/'public'
port = int(os.environ.get('REVIEW_PORT',8743))
private_ip = os.environ.get('REVIEW_TAIL_IP','')
db = Path(os.environ.get('REVIEW_DB',site/'reviews.sqlite3'))
records = json.loads((public/'catalog.json').read_text())['trials']
counts = {r['id']:len(r['frames']) for r in records}
media = {f'/clips/{t}.gray':public/'clips'/f'{t}.gray' for t in counts}
assets = {'/':(app/'index.html','text/html'),'/style.css':(app/'style.css','text/css'),
          '/review.js':(app/'review.js','text/javascript'),'/catalog.json':(public/'catalog.json','application/json')}
hosts = {f'{ip}:{port}' for ip in ['127.0.0.1','localhost',private_ip] if ip}
with sqlite3.connect(db) as con:
    con.execute('''CREATE TABLE IF NOT EXISTS reviews (
        id INTEGER PRIMARY KEY, trial INTEGER NOT NULL, verdict TEXT NOT NULL, note TEXT NOT NULL,
        frame INTEGER NOT NULL, edited TEXT DEFAULT CURRENT_TIMESTAMP)''')

def who(ip):
    result=subprocess.check_output(['/usr/bin/tailscale','whois','--json',ip],timeout=3,stderr=subprocess.DEVNULL)
    identity=json.loads(result)
    return identity['Node']['User']

class ReviewServer(ThreadingHTTPServer):
    allow_reuse_address=True
    def verify_request(self,request,client_address):
        if client_address[0]=='127.0.0.1':
            return True
        try:
            # Restrict the tailnet listener to devices owned by this workstation's Tailscale user.
            return bool(private_ip) and who(client_address[0])==self.owner and bool(self.owner)
        except (OSError,ValueError,KeyError,subprocess.SubprocessError):
            return False

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def allowed_host(self,host):
        if host in hosts:
            return True
        # SSH local forwards preserve the browser's Host, including its dynamic local port.
        if self.client_address[0]!='127.0.0.1' or self.server.server_address[0]!='127.0.0.1':
            return False
        name,_,number=(host or '').rpartition(':')
        return (name.lower() in ('localhost','127.0.0.1','[::1]') and 1<=len(number)<=5
                and number.isascii() and number.isdecimal() and 1<=int(number)<=65535)

    def send_data(self,data,content='application/json',cache=False,encode=False):
        file=isinstance(data,Path)
        if not file and encode:
            data=gzip.compress(data,compresslevel=2)
        self.send_response(200)
        self.send_header('Content-Type',content)
        self.send_header('Cache-Control','private, max-age=86400' if cache else 'no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        if encode:self.send_header('Content-Encoding','gzip')
        self.send_header('Content-Length',str(data.stat().st_size if file else len(data)))
        self.end_headers()
        if self.command=='HEAD':return
        try:
            if file:
                with data.open('rb') as src:shutil.copyfileobj(src,self.wfile)
            else:
                self.wfile.write(data)
        except (ConnectionResetError,BrokenPipeError):
            self.close_connection=True

    def do_GET(self):
        if not self.allowed_host(self.headers.get('Host')):return self.send_error(403)
        path=urlsplit(self.path).path
        if path in assets:
            file,mime=assets[path]
            return self.send_data(file.read_bytes(),mime+'; charset=utf-8',encode='gzip' in self.headers.get('Accept-Encoding',''))
        if path in media:
            return self.send_data(media[path],'application/octet-stream',cache=True,encode=True)
        if path=='/reviews':
            with sqlite3.connect(db) as con:
                rows=con.execute('SELECT trial,verdict,note,frame,edited,id FROM reviews WHERE id IN (SELECT MAX(id) FROM reviews GROUP BY trial)')
                data={t:dict(verdict=v,note=note,frame=frame,edited=edited,version=rev) for t,v,note,frame,edited,rev in rows}
            return self.send_data(json.dumps(data).encode())
        self.send_error(404)
    do_HEAD=do_GET

    def do_POST(self):
        host=self.headers.get('Host')
        if (not self.allowed_host(host) or self.headers.get('Origin')!='http://'+host or self.path!='/reviews'
                or self.headers.get_content_type()!='application/json'):
            return self.send_error(403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=12000:raise ValueError
            row=json.loads(self.rfile.read(size))
            t,v,n,k,revision=[row[key] for key in ('id','verdict','note','frame','version')]
            if (t not in counts or v not in ('','good','unsure','error') or not isinstance(n,str)
                or len(n)>1000 or type(k)!=int or not -1<=k<counts[t] or type(revision)!=int):raise ValueError
        except (KeyError,TypeError,ValueError):
            return self.send_error(400)
        with sqlite3.connect(db) as con:
            con.execute('BEGIN IMMEDIATE')
            last=con.execute('SELECT COALESCE(MAX(id),0) FROM reviews WHERE trial=?',(t,)).fetchone()[0]
            if revision!=last:return self.send_error(409)
            new=con.execute('INSERT INTO reviews (trial,verdict,note,frame) VALUES (?,?,?,?) RETURNING id,edited',(t,v,n,k)).fetchone()
        self.send_data(json.dumps(dict(version=new[0],edited=new[1])).encode())

local=ReviewServer(('127.0.0.1',port),Handler)
if private_ip:
    def serve_private():
        while True:
            try:
                owner=who(private_ip)
                with ReviewServer((private_ip,port),Handler) as server:
                    server.owner=owner
                    server.serve_forever()
            except (OSError,ValueError,KeyError,subprocess.SubprocessError):
                threading.Event().wait(20)
    threading.Thread(target=serve_private,daemon=True).start()
local.serve_forever()
