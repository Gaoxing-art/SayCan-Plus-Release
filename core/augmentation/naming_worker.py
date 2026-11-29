"""Explicit local Qwen3.5 naming worker; model/processor imports are deferred."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import os
from pathlib import Path

from . import naming


class SourceInputChanged(ValueError):
    pass


def messages(row):
    """Original task: full image + normalized bbox, without query/state/reason."""
    box = naming.canonical(row['bbox_norm1000'])
    return [dict(role='system',content=naming.SYSTEM),dict(role='user',content=[
        dict(type='image',image=row['image_path']),dict(type='text',text=
        f'Target bounding box: {box}. Coordinates are [x_min,y_min,x_max,y_max], normalized to [0,1000] over the supplied image. Identify only the object inside this box.')])]


def checked_spec(path):
    if Path(path).is_symlink():raise ValueError('Worker spec must not be a symlink')
    path=Path(path).resolve();spec=naming.read(path);run=Path(spec['run']).resolve()
    if path!=run/'naming/spec.json' or path.is_symlink() or spec['output_dir']!=str(run/'naming') or spec['records_dir']!=str(run/'naming/records'):
        raise ValueError('Worker spec/output must belong to this run')
    if naming.digest(spec['contract'])!=spec['contract_hash'] or spec['config']!=spec['contract']['config']:
        raise SourceInputChanged('Naming worker contract changed')
    if naming.preflight(spec['config'])!=spec['contract']['model_source']:
        raise SourceInputChanged('Local naming model/configuration metadata changed')
    if spec['contract']['scripts']!={n:naming.sha(Path(__file__).with_name(n))for n in ['naming.py','naming_worker.py']}:
        raise SourceInputChanged('Naming worker implementation changed')
    if spec['run']!=spec['contract']['run'] or spec['seed']!=spec['contract']['seed']:
        raise SourceInputChanged('Naming worker run/seed changed')
    ids=set()
    for row in spec['rows']:
        raw=copy.deepcopy(row);expected=raw.pop('input_sha256')
        if row['id']in ids or expected!=naming.digest(raw) or expected!=spec['contract']['inputs'].get(row['id']):
            raise SourceInputChanged('Naming input metadata changed')
        ids.add(row['id'])
    if ids!=set(spec['contract']['inputs']):raise SourceInputChanged('Naming input coverage changed')
    # Verify paths and current image bytes before importing a model library.
    try:
        if naming._inputs(run,[{k:v for k,v in row.items()if k!='input_sha256'}for row in spec['rows']])!=spec['rows']:
            raise SourceInputChanged('Naming source image changed')
    except ValueError as exc:
        raise SourceInputChanged('Naming source image changed')from exc
    return spec


def _image(row):
    from PIL import Image
    if naming.sha(row['image_path'])!=row['image_sha256']:
        raise SourceInputChanged('Source frame changed before naming')
    try:
        with Image.open(row['image_path'])as opened:
            image=opened.convert('RGB');image.load()
    except Exception as exc:
        raise SourceInputChanged('Original naming frame cannot be decoded')from exc
    if image.size!=(row['width'],row['height']) or hashlib.sha256(image.tobytes()).hexdigest()!=row['decoded_pixels_sha256']:
        image.close();raise SourceInputChanged('Original naming dimensions/pixels changed')
    return image


def _tokens(value):
    return value.tolist()if hasattr(value,'tolist')else list(value)


def configure_padding(processor,model):
    tokenizer=processor.tokenizer;tokenizer.padding_side='left'
    configured=getattr(model.generation_config,'eos_token_id',None)
    eos=configured if isinstance(configured,list)else [configured]
    eos=[x for x in eos if type(x)is int]
    token_eos=getattr(tokenizer,'eos_token_id',None)
    if type(token_eos)is int and token_eos not in eos:eos.append(token_eos)
    if not eos:raise ValueError('Explicit generation EOS token IDs required')
    fallback=getattr(tokenizer,'pad_token_id',None)is None
    if fallback:
        if getattr(tokenizer,'eos_token',None):tokenizer.pad_token=tokenizer.eos_token
        if getattr(tokenizer,'pad_token_id',None)is None:tokenizer.pad_token_id=eos[0]
    model.generation_config.pad_token_id=tokenizer.pad_token_id
    return eos,tokenizer.pad_token_id,fallback


def validate_batch_inputs(inputs,batch_size):
    ids=inputs.get('input_ids');mask=inputs.get('attention_mask');grid=inputs.get('image_grid_thw')
    shape=tuple(getattr(ids,'shape',()))
    if len(shape)!=2 or shape[0]!=batch_size or shape[1]<1:
        raise ValueError('Naming input_ids must be [batch,padded_length]')
    if tuple(getattr(mask,'shape',()))!=shape:
        raise ValueError('Naming attention mask must match padded input_ids')
    if tuple(getattr(grid,'shape',()))!=(batch_size,3):
        raise ValueError('Naming image_grid_thw must contain exactly one grid per source image')
    values=_tokens(grid)
    if any(len(row)!=3 or any(type(v)is not int or v<1 for v in row)for row in values):
        raise ValueError('Naming image grid dimensions must be positive integers')
    # Qwen packs visual PATCHES along pixel_values[0], not B images. A batch
    # assertion on that dimension would reject correct variable-size inputs.
    pixels=inputs.get('pixel_values');pixel_shape=tuple(getattr(pixels,'shape',()))
    if not pixel_shape or pixel_shape[0]<1:
        raise ValueError('Naming processor returned no visual patches')
    return shape[1]


def process_batches(spec,model,processor,torch_module,*,image_loader=None,device='cuda:0'):
    """Batched execution seam for CPU fake-model tests; no loading occurs here."""
    config=spec['config'];naming.validate_config(config)
    existing={r['id']:r for r in naming.collect_results(spec)}
    pending=[r for r in spec['rows']if r['id']not in existing]
    eos,pad,fallback=configure_padding(processor,model)
    if spec['seed']is not None:
        torch_module.manual_seed(spec['seed'])
    loader=image_loader or _image
    batches=0
    for offset in range(0,len(pending),config['batch_size']):
        batch=pending[offset:offset+config['batch_size']];images=[]
        try:
            images=[loader(row)for row in batch]
            texts=[processor.apply_chat_template(messages(row),tokenize=False,add_generation_prompt=True,
                                                  enable_thinking=False)for row in batch]
            inputs=processor(text=texts,images=images,padding=True,truncation=False,return_tensors='pt')
            width=validate_batch_inputs(inputs,len(batch))
            if inputs.get('num_truncated_tokens')is not None and any(_tokens(inputs['num_truncated_tokens'])):
                raise ValueError('Naming processor truncated input')
            inputs=inputs.to(device)
            arguments=dict(max_new_tokens=config['max_new_tokens'],do_sample=config['do_sample'],
                           use_cache=True,pad_token_id=pad,eos_token_id=eos)
            if config['do_sample']:
                arguments.update(temperature=config['temperature'],top_p=config['top_p'])
            with torch_module.inference_mode():
                output=model.generate(**inputs,**arguments)
            sequences=getattr(output,'sequences',output)
            if len(sequences)!=len(batch):raise ValueError('Naming generation batch cardinality differs')
            for index,row in enumerate(batch):
                sequence=_tokens(sequences[index]);prompt=_tokens(inputs['input_ids'][index])
                if sequence[:width]!=prompt:raise ValueError('Generated sequence does not retain padded input prefix')
                # Decoder-only output contains the entire PADDED input width,
                # never attention_mask.sum() tokens for a shorter left-padded row.
                generated=sequence[width:]
                eos_at=next((i for i,t in enumerate(generated)if t in eos),None)
                if eos_at is not None:generated=generated[:eos_at+1]
                else:
                    while generated and generated[-1]==pad:generated.pop()
                raw=processor.tokenizer.decode(generated,skip_special_tokens=True)
                noun,error=naming.parse_name(raw)
                cap=(eos_at is None and len(generated)>=config['max_new_tokens'])or len(generated)>config['max_new_tokens']
                if len(generated)>config['max_new_tokens']:error='generation_exceeded_requested_limit';noun=None
                elif cap:error='generation_length_cap_without_eos';noun=None
                elif eos_at is None:error='generation_missing_eos';noun=None
                result=dict(status='success'if noun else'invalid',object_name=noun,raw_response=raw,
                    generated_tokens=len(generated),length_cap_hit=cap,eos_found=eos_at is not None,error=error)
                existing[row['id']]=naming.write_result(spec,row,result)
            batches+=1
        except SourceInputChanged:
            raise
        except Exception as exc:
            # A failed batch is terminal for its remaining rows. Do not silently
            # reduce batch size, change sampling, or retry until a valid noun.
            for row in batch:
                if row['id']in existing:continue
                result=dict(status='error',object_name=None,raw_response='',generated_tokens=0,
                            length_cap_hit=False,eos_found=False,error='batch_error:'+type(exc).__name__)
                existing[row['id']]=naming.write_result(spec,row,result)
            naming.atomic(Path(spec['output_dir'])/'worker_progress.json',dict(status='FAILED',
                completed=len(existing),total=len(spec['rows']),error_type=type(exc).__name__,
                automatic_semantic_retries=0))
            raise
        finally:
            for image in images:
                if hasattr(image,'close'):image.close()
        naming.atomic(Path(spec['output_dir'])/'worker_progress.json',dict(
            status='RUNNING',completed=len(existing),total=len(spec['rows']),batches=batches,
            counts=dict(sorted(Counter(r['status']for r in existing.values()).items())),
            pad_token_id=pad,pad_fallback_to_eos=fallback,padding_side='left',
            source_input_truncation=False,shared_processor_and_model=True))
    return list(existing.values())


def _runtime(config):
    # These imports and all weight/model access occur ONLY in the explicitly
    # launched external worker, never during preparation or names receipt load.
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible or ','in visible or visible=='-1':
        raise RuntimeError('Qwen naming worker requires exactly one visible CUDA GPU')
    import torch
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Qwen naming worker requires exactly one visible CUDA GPU')
    processor=AutoProcessor.from_pretrained(config['model_path'],local_files_only=True,trust_remote_code=False)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(config['model_path'],local_files_only=True,
        trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'})
    naming.validate_model_config(model.config)
    model.eval();model.requires_grad_(False)
    return model,processor,torch


def run_spec(path):
    spec=checked_spec(path)
    existing=naming.collect_results(spec)
    if len(existing)==len(spec['rows']):return existing
    model,processor,torch=_runtime(spec['config'])
    results=process_batches(spec,model,processor,torch)
    progress_path=Path(spec['output_dir'])/'worker_progress.json'
    progress=naming.read(progress_path)if progress_path.exists()else{}
    naming.atomic(progress_path,dict(progress,status='WORKER_FINISHED',
        completed=len(results),total=len(spec['rows']),counts=dict(sorted(Counter(r['status']for r in results).items())),
        model_loaded_once=True,processor_loaded_once=True,automatic_semantic_retries=0))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    args=parser.parse_args();run_spec(args.spec)
