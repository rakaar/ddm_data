# %% No new call if the budget check fails, a job fails, or a cached response exists.
from pathlib import Path
import subprocess,sys,time,queue,threading,os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
b = Path(sys.argv[1]).resolve()
jobs = pd.read_csv(b/'plan.csv').job.unique()
remaining = queue.Queue()
for job in sorted(jobs,key=lambda j:(j[1:],j[0])):
    if not (b/'responses'/f'{job}.json').exists():
        remaining.put(job)
stop = threading.Event()
def worker(i):
    while not stop.is_set():
        try:
            j = remaining.get_nowait()
        except queue.Empty:
            return
        log = b/'logs'/f'{j}.log'
        with log.open('a') as f:
            p = subprocess.run([sys.executable,str(Path(__file__).with_name('sol.py')),str(b),j],stdout=f,stderr=subprocess.STDOUT)
        print(time.strftime('%T'),i,j,p.returncode,log.read_text().splitlines()[-1][:240],flush=True)
        if p.returncode:
            stop.set()
(b/'logs').mkdir(exist_ok=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(worker,range(3)))
sys.exit(int(stop.is_set()))
