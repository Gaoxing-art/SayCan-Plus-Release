"""Explicit synthetic raw metadata for augmentation CPU integration fixtures."""
import csv
import json
from pathlib import Path

from core.data_preparation.benchmark import build_benchmark_inputs,sha
from core.data_preparation.provenance import BATCHES


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value),encoding='utf-8')


def ensure_build(benchmark,tasks,output):
    benchmark,tasks=Path(benchmark),Path(tasks)
    index=json.loads(tasks.read_text())
    selected=[x for x in index['results'] if str(x['split']).lower()=='train']
    folder=benchmark/'annotation_provenance';folder.mkdir(exist_ok=True)
    entries=[]
    for task in selected:
        tid=task['task_id'];meta=json.loads((benchmark/f'data_meta/task_{tid}.json').read_text())
        task.update(fps=6.,video_path=f'videos/task_{tid}.mp4',frames=meta['size'],
            annotation_path=f'annotations/task_{tid}.json',data_meta_path=f'data_meta/task_{tid}.json')
        path=folder/f'task_{tid}.json'
        write(path,{'schema_version':1,'task_id':tid,'construction_group':'legacy_human','dataset_source':'explicit synthetic fixture',
            'batches':[{'name':name,'priority':i,'anchors':[],'trajectories':[]} for i,name in enumerate(BATCHES)],'human_full_tracks':[]})
        entries.append({'task_id':tid,'path':path.name,'sha256':sha(path)})
    write(tasks,index)
    write(folder/'manifest.json',{'schema_version':1,'kind':'raw_annotation_provenance','status':'COMPLETE',
        'batch_inventory':[{'name':name,'priority':i} for i,name in enumerate(BATCHES)],'tasks':entries})
    return Path(output),build_benchmark_inputs(benchmark,tasks,output,splits=['train'])


def build_for_rows(root,rows):
    root=Path(root);assets=root/'fixture_assets';benchmark=assets/'data/benchmark'
    labels=[{'id':i,'name':name,'attributes':[{'id':11,'name':'query_id'},{'id':12,'name':'object_id'},
        {'id':13,'name':'query_text'},{'id':14,'name':'reason'}]} for i,name in [(1,'object_ready'),(2,'object_actionable'),(3,'object_infeasible'),(4,'query')]]
    write(benchmark/'labels.json',{'results':labels})
    tasks=[]
    for row in rows:
        tid=row['task_id'];category={'READY':1,'ACTIONABLE':2,'INFEASIBLE':3}[row['category']]
        attrs=[{'spec_id':11,'value':str(row['query_id'])},{'spec_id':12,'value':str(row['object_id'])},
            {'spec_id':14,'value':row['source_reason']}]
        write(benchmark/f'annotations/task_{tid}.json',{'tags':[{'id':tid,'label_id':4,'frame':row['query_frame'],
            'attributes':[{'spec_id':11,'value':str(row['query_id'])},{'spec_id':13,'value':row['query_text']}]}],
            'tracks':[{'id':str(tid),'label_id':category,'attributes':attrs,'shapes':[{'id':tid,'frame':row['frame_index'],
                'type':'rectangle','points':row['bbox_pixel'],'outside':False,'occluded':False}]}],'shapes':[]})
        write(benchmark/f'data_meta/task_{tid}.json',{'size':row['query_frame']+1,'start_frame':0,'stop_frame':row['query_frame'],
            'frames':[{'width':row['width'],'height':row['height']}],'deleted_frames':[]})
        tasks.append({'task_id':tid,'split':'train','width':row['width'],'height':row['height']})
    tasks_path=root/'fixture_tasks.json';write(tasks_path,{'results':tasks})
    with (root/'queries.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['task_id','query_id','scene','split']);writer.writeheader()
        writer.writerows({'task_id':r['task_id'],'query_id':r['query_id'],'scene':'Kitchen','split':'train'} for r in rows)
    build,_=ensure_build(benchmark,tasks_path,root/'fixture_benchmark_build')
    return assets,tasks_path,build
