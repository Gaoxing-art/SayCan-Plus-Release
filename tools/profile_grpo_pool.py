"""Profile this run's completed SFT2 on Train, then choose a new GRPO pool."""
import argparse
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from core.data_preparation.difficulty import prepare_profile, execute_profile, finalize_profile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    prepare=sub.add_parser('prepare')
    prepare.add_argument('--benchmark-build','--build',dest='build',type=Path,required=True)
    for name in ['frame-adapter','model','output']:
        prepare.add_argument('--'+name,type=Path,required=True)
    prepare.add_argument('--scenes',type=Path)
    prepare.add_argument('--seed',type=int,default=20261006)
    prepare.add_argument('--batch-size',type=int,default=4)
    prepare.add_argument('--max-new-tokens',type=int,default=1536)
    prepare.add_argument('--thinking-token-budget',type=int,default=1024)
    execute=sub.add_parser('execute')
    execute.add_argument('--job',type=Path,required=True)
    execute.add_argument('--python',default=sys.executable)
    execute.add_argument('--gpu',default='0')
    finalize=sub.add_parser('finalize')
    finalize.add_argument('--job',type=Path,required=True)
    finalize.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':
        path=prepare_profile(args.build,args.frame_adapter,args.model,args.output,scene_path=args.scenes,
            seed=args.seed,batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,thinking_token_budget=args.thinking_token_budget)
        print(json.dumps({'job':str(path),'GPU_work':False}))
    elif args.action=='execute':
        print(json.dumps(execute_profile(args.job,python=args.python,gpu=args.gpu)))
    else:
        print(json.dumps(finalize_profile(args.job,args.output)))


if __name__=='__main__':
    main()
