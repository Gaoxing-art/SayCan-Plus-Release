"""Print the latest complete SFT checkpoint produced by this release's worker."""
import argparse,hashlib,json
from pathlib import Path
def latest(root):
 valid=[]
 for folder in Path(root).glob('checkpoint-*'):
  receipt=folder/'SAYCAN_STAGE.json';adapter=folder/'adapter_model.safetensors'
  if not receipt.is_file()or not adapter.is_file():continue
  proof=json.loads(receipt.read_text())
  if (proof.get('completed') is not True or proof.get('native_assistant_CE') is not True
      or type(proof.get('step')) is not int or proof.get('expected_updates')!=proof['step'] or proof['step']<1):continue
  with adapter.open('rb')as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  if actual!=proof['adapter_sha256']:raise ValueError('Checkpoint identity changed: '+str(folder))
  valid.append((int(proof['step']),folder.resolve()))
 if not valid:raise FileNotFoundError('No completed SayCan SFT checkpoints')
 return str(max(valid)[1])
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();print(latest(a.output))
