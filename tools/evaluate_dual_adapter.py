"""Score cached predictions with the unchanged formal multi-GT evaluator."""
import argparse,collections,json,statistics,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'core/inference'));sys.path.insert(0,str(REPO/'core/evaluation'))
from core.inference.dual_adapter import official, selected_rows
from core.inference.frame_contract import parse_frame,frame_hit
from core.evaluation.scoring import score,aggregate
from tools.export_inference_inputs import validation_rows

def evaluate(rows,predictions):
    if not rows:
        raise ValueError('At least one scoring row is required')
    by_id={r['record_id']:r for r in predictions}
    if not (len(by_id)==len(predictions)==len(rows)and set(by_id)=={r['record_id']for r in rows}):
        raise ValueError('Predictions must cover each scoring record exactly once')
    if any(r['target_category'] not in {'READY','ACTIONABLE','INFEASIBLE'} for r in rows):
        raise ValueError('Unknown target category')
    values=[]
    for row in rows:
        out=by_id[row['record_id']]
        source={**row,'unreachable_single_frame':False}
        value={'record_id':row['record_id'],'target_category':row['target_category'],
               **score(source,out['raw_output'],'sft2',official())}
        selected=parse_frame(out['first_output'],row['manifest']['frames'])
        value['pure_GT_frame_hit']=frame_hit(row,selected);values.append(value)
    cats={c:aggregate([r for r in values if r['target_category']==c])for c in ['READY','ACTIONABLE','INFEASIBLE']}
    missing=[c for c,v in cats.items() if not v['positive_slots']]
    present=[v['Positive_Micro_mIoU'] for v in cats.values() if v['positive_slots']]
    result={'all':aggregate(values),'per_category':cats,'denominator':'all positive slots; unavailable GT retained',
            'frame_GT_hit_rate':statistics.mean(v['pure_GT_frame_hit']for v in values),
            'Macro_mIoU':statistics.mean(present) if not missing else None,
            'Macro_mIoU_present_categories':statistics.mean(present),
            'missing_categories':missing}
    return result,values

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--rows',type=Path,required=True,help='Rebuilt eval/val.json or eval/test.json')
    p.add_argument('--limit', type=int, help='Score the same first N positive records as inference')
    a=p.parse_args()
    source = validation_rows(a.rows)
    result,per_record=evaluate(selected_rows(source, a.limit),json.loads(a.predictions.read_text()))
    if a.limit is not None:
        result['scope'] = dict(selection='ordered_prefix', records=a.limit, source_records=len(source))
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'metrics':result,'records':per_record},indent=2)+'\n')
    print(json.dumps(result,indent=2))
