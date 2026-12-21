# %% Assemble the trial-level downloads with all clocks, labels, and reproducible sources.
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
out = here/'outputs'
dest = here.parents[1]/'docs/assets/results/2026-12-21/mv93_video_alignment'
dest.mkdir(exist_ok=True,parents=True)
for f in ['s7_check_100.csv','heldout_entries.csv']:
    shutil.copyfile(out/f,dest/f)
with ZipFile(dest/'mv93_s7_alignment.zip','w',compression=ZIP_DEFLATED,compresslevel=7) as z:
    for f in [here/'README.md',*sorted(here.glob('*.py')),*sorted((here/'inputs').glob('*')),*sorted(out.glob('*.csv'))]:
        z.write(f,f.relative_to(here.parent))
