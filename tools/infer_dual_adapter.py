"""Local Qwen runner using two frozen LoRA adapters and exact released prompts."""
import argparse,json,sys,os,hashlib
from pathlib import Path
from types import SimpleNamespace
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'core/inference'))
sys.path.insert(0,str(REPO))
from dual_adapter import official,worker_input,infer_one,messages,selected_rows

def main(args):
    source_rows = json.loads(args.inputs.read_text())
    if len(source_rows) != len({r['record_id'] for r in source_rows}):
        raise ValueError('Duplicate input record IDs')
    rows = selected_rows(source_rows, args.limit)
    if any(r != worker_input(r) for r in rows):
        raise ValueError('Input must have GT removed using export_inference_inputs.py')
    if args.check_only:
        print(json.dumps({'status':'INPUT_CONTRACT_PASS','records':len(rows),'model_loaded':False}));return
    if args.output.exists():raise FileExistsError('Choose a new output path')
    from core.inference.checkpoints import verify_inference_parents,verify_inference_inputs
    if args.benchmark_build is None:raise ValueError('Execution requires --benchmark-build for current raw/frame receipt checks')
    inputs_proof=verify_inference_inputs(args.inputs,args.benchmark_build,limit=args.limit)
    if args.bundle:
        from core.inference.bundle import verify_bundle
        parents = verify_bundle(args.bundle, args.model)
        args.frame_adapter = args.bundle.resolve() / 'frame'
        args.image_adapter = args.bundle.resolve() / 'image'
    else:
        parents = verify_inference_parents(args.model, args.frame_adapter, args.image_adapter, args.grpo_job)
    lineage = {**parents, **inputs_proof}
    settings = json.loads(args.config.read_text())
    devices = settings['gpus'] if args.gpus is None else args.gpus.split(',')
    workers = settings['workers_per_gpu'] if args.workers_per_gpu is None else args.workers_per_gpu
    if not devices or any(not str(d).isdigit() for d in devices):
        raise ValueError('GPU IDs must be nonnegative CUDA-visible device indices')
    from core.inference.parallel import partition, run_workers
    partition(rows, devices, workers)
    import torch
    if any(int(d) >= torch.cuda.device_count() for d in devices):
        raise ValueError('Requested GPU IDs exceed visible GPUs; set --gpus explicitly for this machine')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    physical = [visible.split(',')[int(d)] for d in devices] if visible else devices
    args.settings = settings
    lineage.update(inference_config=settings, inference_config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                   devices=devices, workers_per_gpu=workers)
    print(json.dumps(run_workers(rows, physical, workers, args.output, predict_worker, args,
                                 run_context=lineage)))


def predict_worker(args, rows, device, output):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
    import torch
    from peft import PeftModel
    torch.manual_seed(args.settings['torch_seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    base=official();adapter=base.LocalQwen3VLAdapter(SimpleNamespace(model_path=str(args.model), device_map={'':'cuda:0'},
        trust_remote_code=True, **args.settings['generation']))
    adapter.model=PeftModel.from_pretrained(adapter.model,str(args.frame_adapter),adapter_name='frame',is_trainable=False,
                                            autocast_adapter_dtype=True,local_files_only=True)
    adapter.model.load_adapter(str(args.image_adapter),adapter_name='image',is_trainable=False)
    adapter.model.eval();assert not any(p.requires_grad for p in adapter.model.parameters())
    original_builder=base.build_multimodal_messages;outputs=[]
    try:
        for row in rows:
            def generate(phase,frames,noun):
                adapter.model.set_adapter('frame'if phase=='frame'else'image')
                adapter.model.eval()
                # set_adapter may mark an active LoRA trainable; inference keeps all frozen.
                for p in adapter.model.parameters():p.requires_grad_(False)
                def builder(query,actual,factory,target_category=None):
                    assert query==row['query']and actual==frames
                    return messages(row,phase,frames,factory,noun)
                base.build_multimodal_messages=builder
                try:return adapter.generate(row['query'],frames,row['target_category'].title())
                finally:base.build_multimodal_messages=original_builder
            outputs.append(infer_one(row,generate))
            output.parent.mkdir(parents=True,exist_ok=True)
            tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(outputs,ensure_ascii=False,indent=2)+'\n');tmp.replace(output)
            print(row['record_id'],len(outputs),len(rows),flush=True)
    finally:base.build_multimodal_messages=original_builder

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--model',type=Path);p.add_argument('--frame-adapter',type=Path);p.add_argument('--image-adapter',type=Path)
    p.add_argument('--limit', type=int, help='Run the first N records in the verified export')
    p.add_argument('--bundle', type=Path, help='Portable GRPO inference bundle containing both adapters')
    p.add_argument('--config',type=Path,default=REPO/'configs/inference.json');p.add_argument('--gpus',help='Comma-separated CUDA-visible GPU indices');p.add_argument('--workers-per-gpu',type=int);p.add_argument('--output',type=Path);p.add_argument('--grpo-job',type=Path,help='Prepared job required for committed GRPO inference');p.add_argument('--benchmark-build',type=Path);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    if a.bundle and any((a.frame_adapter, a.image_adapter, a.grpo_job)):
        p.error('--bundle supplies both adapters and their training receipt')
    if not a.check_only:
        if not a.model or not a.output:
            p.error('Execution requires --model and --output')
        if not a.bundle and not (a.frame_adapter and a.image_adapter):
            p.error('Supply --bundle or both --frame-adapter and --image-adapter')
    main(a)
