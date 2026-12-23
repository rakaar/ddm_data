# %% Read-only Drive audit of the approved MV93 S7 review folder and each uploaded MP4.
import csv, hashlib, json, os, subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

site=Path(os.environ['MV93_RUN'])/'peak_review'
dest=site/'drive_review_20261222'
target=(dest/'destination.txt').read_text().strip()
assert target=='raga:MV93_S7_tracking_review_20261222'
folder_id=json.loads((dest/'folder_from_root.json').read_text())['ID']

def read_drive(*args):
    return json.loads(subprocess.check_output(['rclone',*args,'--retries','1','--low-level-retries','2']))

def owner_only(row):
    meta=row['Metadata']
    permissions=json.loads(meta['permissions'])
    return (meta['owner']==owner and len(permissions)==1 and
            permissions[0]['type']=='user' and permissions[0]['role']=='owner')

owner=read_drive('lsjson','--stat','--metadata','raga:ddm_fit_backup_ledgers/FIT_BACKUP_LEDGER.md')['Metadata']['owner']
assert owner.lower().endswith('@research.fchampalimaud.org') and 'raghavendra' in owner.lower()
[folder]=read_drive('backend','query','raga:',"name = 'MV93_S7_tracking_review_20261222' and 'root' in parents and trashed = false and 'me' in owners")
assert folder['id']==folder_id and folder['mimeType']=='application/vnd.google-apps.folder'
[acl]=[r for r in json.loads((dest/'folders_after.json').read_text()) if r['Name']==folder['name']]
assert acl['ID']==folder_id and owner_only(acl)
remote=json.loads((dest/'remote_files.json').read_text())
size=json.loads((dest/'remote_size.json').read_text())
by_parent=read_drive('backend','query','raga:',f"'{folder_id}' in parents and trashed = false and 'me' in owners")
assert len(by_parent)==len(remote)==size['count']==200
objects={r['id']:r for r in by_parent}
assert len(objects)==200

# %% Verify the approved two draws, including the six relative tracks and no flagged extras.
with (dest/'manifest.csv').open() as stream:
    manifest=list(csv.DictReader(stream))
with (site/'reports/sample.csv').open() as stream:
    selected={r['trial']:r for r in csv.DictReader(stream) if r['sample']=='random'}
local={r['name']:r for r in manifest}
assert len(selected)==len(manifest)==len(local)==200
assert {r['trial'] for r in manifest}==set(selected)
assert {r['Name'] for r in remote}==set(local)=={p.name for p in (dest/'clips').iterdir()}
assert {r['ID'] for r in remote}==set(objects)
groups=Counter()
index=[]
for entry in sorted(remote,key=lambda r:r['Name']):
    name=entry['Name']
    r=local[name]
    target_trial=selected[r['trial']]
    assert r['center']==target_trial['has_center']
    assert r['group']=={'0–200':'first_peak','>200–350':'second_bump'}[target_trial['band']]
    assert int(r['camera_frames'])==int(target_trial['exit_last_frame0'])-int(target_trial['reference_frame0'])+1
    groups[r['group']]+=1
    obj=objects[entry['ID']]
    assert owner_only(entry) and obj['parents']==[folder_id] and entry['MimeType']=='video/mp4'
    data=(dest/'clips'/name).read_bytes()
    assert obj['name']==name and int(obj['size'])==int(r['bytes'])==len(data)==entry['Size']
    assert hashlib.md5(data).hexdigest()==r['md5']==entry['Hashes']['md5']==obj['md5Checksum']
    assert hashlib.sha256(data).hexdigest()==r['sha256']==obj['sha256Checksum']
    assert hashlib.sha1(data).hexdigest()==obj['sha1Checksum']
    index.append(dict(trial=r['trial'],group=r['group'],filename=name,center=r['center'],url=obj['webViewLink']))
assert groups=={'first_peak':100,'second_bump':100}
assert sum(int(r['bytes']) for r in manifest)==size['bytes']
assert sum(r['center']=='False' for r in manifest)==6
with (dest/'drive_index.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=index[0]);writer.writeheader();writer.writerows(index)
report=dict(checked_at=datetime.now(timezone.utc).isoformat(),remote=target,url=folder['webViewLink'],
            files=size['count'],bytes=size['bytes'],groups=groups,centers=194,movement_only=6,flagged_extras=0,
            camera_frames=sum(int(r['camera_frames']) for r in manifest),owner_matches_backup=True,
            folder_owner_only=True,files_owner_only=len(remote),matching_md5_sha1_sha256=len(remote))
(dest/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
