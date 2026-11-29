"""Separate MLLM baseline on this run's GT-free positive exports; explicit API execution."""
import argparse,base64,copy,io,json,sys
from pathlib import Path
from types import SimpleNamespace
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'core/inference'))
sys.path.insert(0,str(REPO))
from core.inference.dual_adapter import official,worker_input
CATEGORIES=('READY','ACTIONABLE','INFEASIBLE')
def request_plan(rows):
 byquery={};positive={}
 for row in rows:
  if row!=worker_input(row):raise ValueError('Use exported GT-free inputs')
  key=(int(row['query']['task_id']),str(row['query']['query_id']))
  previous=byquery.setdefault(key,row)
  if previous['query']!=row['query']or previous['manifest']!=row['manifest']:raise ValueError('Inconsistent query context')
  k=(*key,row['target_category'])
  if k in positive:raise ValueError('Duplicate positive slot')
  positive[k]=row['record_id']
 plan=[dict(query=copy.deepcopy(row['query']),frames=copy.deepcopy(row['manifest']['frames']),category=category,key=key,
            score_record_id=positive.get((*key,category)))for key,row in byquery.items()for category in CATEGORIES]
 return plan

def run(a):
 rows=json.loads(a.inputs.read_text());plan=request_plan(rows)
 if not a.execute:
  print(json.dumps(dict(status='INPUTS_VERIFIED_NO_NETWORK',queries=len(plan)//3,requests=len(plan),scored_slots=len(rows),mode='Separate; all three categories',image_encoding='native dimensions JPEG95')));return
 if not a.base_url or not a.api_model or not a.output:raise ValueError('Execution requires base URL, requested model ID and output')
 allfile=a.output.with_name(a.output.stem+'.all_categories.json')
 if a.output.exists()or allfile.exists():raise FileExistsError('Use a new output path')
 baseline=official()
 def image_url(path):
  from PIL import Image
  with Image.open(path)as image:
   stream=io.BytesIO();image.convert('RGB').save(stream,format='JPEG',quality=95)
  return 'data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()
 baseline.image_data_url=image_url
 adapter=baseline.OpenAICompatibleAdapter(SimpleNamespace(api_base_url=a.base_url,api_model=a.api_model,api_key=None,
  api_key_env=a.api_key_env,api_timeout=300.,api_max_retries=5,max_new_tokens=1536,api_extra_json=a.extra_json,
  api_retry_base_seconds=2.,api_retry_max_seconds=60.))
 scored=[];allrows=[]
 for item in plan:
  raw=adapter.generate(item['query'],item['frames'],item['category'].title());raw=raw.rsplit('</think>',1)[-1].strip()
  allrows.append(dict(task_id=item['key'][0],query_id=item['key'][1],target_category=item['category'],raw_output=raw))
  if item['score_record_id']is not None:
   parsed,valid,error=baseline.parse_separate_prediction(raw,item['category'].title(),{'frames':item['frames']})
   first=json.dumps({'frame_id':parsed.get('frame_id')if valid and not parsed.get('is_null')else None})
   scored.append(dict(record_id=item['score_record_id'],raw_output=raw,first_output=first))
  a.output.parent.mkdir(parents=True,exist_ok=True)
  for path,data in [(a.output,scored),(allfile,allrows)]:
   temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
 print(json.dumps(dict(requests=len(allrows),positive_slots=len(scored),model=a.api_model,mode='Separate')))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--execute',action='store_true')
 p.add_argument('--base-url');p.add_argument('--api-model');p.add_argument('--api-key-env',default='GREATROUTER_API_KEY');p.add_argument('--extra-json',default='{}');p.add_argument('--output',type=Path)
 run(p.parse_args())
