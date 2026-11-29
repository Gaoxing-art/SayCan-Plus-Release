"""Verify and extract lossless repository asset packs without network access."""
import argparse,hashlib,json,tarfile,tempfile,shutil,os
from pathlib import Path,PurePosixPath
REPO=Path(__file__).resolve().parents[1]
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def extract(group,destination):
 index=json.loads((REPO/'artifacts/release/index.json').read_text());record=index['groups'][group]
 destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryFile()as joined:
  for part in record['parts']:
   p=REPO/part['path']
   if sha(p)!=part['sha256']:raise ValueError('Corrupt asset part: '+str(p))
   with p.open('rb')as f:shutil.copyfileobj(f,joined)
  joined.seek(0)
  if hashlib.file_digest(joined,'sha256').hexdigest()!=record['archive_sha256']:raise ValueError('Archive digest mismatch')
  joined.seek(0)
  with tarfile.open(fileobj=joined,mode='r:gz')as tar:
   members=tar.getmembers()
   for m in members:
    p=PurePosixPath(m.name)
    if p.is_absolute()or '..'in p.parts or not m.isfile():raise ValueError('Unsafe archive member: '+m.name)
    out=destination.joinpath(*p.parts)
    if not out.resolve().is_relative_to(destination):raise ValueError('Destination escapes through symlink')
    if out.exists():
     with tar.extractfile(m)as f:expected=hashlib.file_digest(f,'sha256').hexdigest()
     if not out.is_file()or sha(out)!=expected:raise FileExistsError('Existing data differs: '+str(out))
   # Reject all conflicts before any extraction; same-content reruns are allowed.
   for m in members:
    out=destination/m.name
    if out.exists():continue
    out.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(m)as src,out.open('xb')as dst:shutil.copyfileobj(src,dst)
  manifest=record['manifest']
  for item in manifest:
   p=destination/item['path']
   if not p.is_file()or p.stat().st_size!=item['bytes']or sha(p)!=item['sha256']:raise ValueError('Extracted identity differs: '+str(p))
 return dict(group=group,files=len(manifest),status='VERIFIED',destination=str(destination))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=['runtime','all'],default='runtime');p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
 groups=['runtime']if a.group=='all'else[a.group]
 for group in groups:print(json.dumps(extract(group,a.destination)))
