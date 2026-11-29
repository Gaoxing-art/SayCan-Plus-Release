"""One batch per process; encoder and editor load separately and then exit."""
import argparse,time
from pathlib import Path
from .common import config, identity, read, sha, atomic
from .render_assets import verify_inputs,compose,audit

def validate_info(info):
    c=config()
    if info.get('backend_fingerprint')!=c['_backend_fingerprint']:
        raise ValueError('Render input model/config fingerprint differs from this worker')
    verify_inputs(info)
    if read(Path(info['output_dir'])/'render_inputs.json')!=info:
        raise ValueError('Render input file differs from the supplied batch')

def validate_embedding(info):
    out=Path(info['output_dir']);value=read(out/'embedding.json')
    if (value.get('render_inputs_sha256')!=sha(out/'render_inputs.json') or
        value.get('prompt_sha256')!=identity(info['prompt']) or
        value.get('backend_fingerprint')!=config()['_backend_fingerprint'] or
        sha(value['path'])!=value['sha256']):
        raise ValueError('Cached prompt embedding contract changed')
    return value

def encode(infos):
    import torch
    from transformers import AutoProcessor,Mistral3ForConditionalGeneration
    from diffusers import Flux2Pipeline
    from diffusers.pipelines.flux2.pipeline_flux2 import format_input,SYSTEM_MESSAGE
    from safetensors.torch import save_file
    pending=[]
    for info in infos:
        validate_info(info);p=Path(info['output_dir'])/'embedding.json'
        if p.exists():validate_embedding(info)
        else:pending.append(info)
    if not pending:return
    model_path=config()['flux_model_path']
    processor=AutoProcessor.from_pretrained(model_path,subfolder='tokenizer',local_files_only=True)
    model=Mistral3ForConditionalGeneration.from_pretrained(model_path,subfolder='text_encoder',dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa',low_cpu_mem_usage=True,local_files_only=True).eval()
    model.requires_grad_(False)
    memo={}
    for info in pending:
        out=Path(info['output_dir']);key=identity(info['prompt'])
        if key not in memo:
            messages=format_input(prompts=[info['prompt']],system_message=SYSTEM_MESSAGE)
            tokens=processor.apply_chat_template(messages,add_generation_prompt=False,tokenize=True,return_dict=True,return_tensors='pt',padding=False,truncation=False)
            count=int(tokens['input_ids'].shape[-1]);assert count<=512,'FLUX prompt exceeds512; never truncate'
            with torch.inference_mode():
                embedding=Flux2Pipeline._get_mistral_3_small_prompt_embeds(text_encoder=model,tokenizer=processor,
                    prompt=info['prompt'],dtype=torch.bfloat16,device=torch.device('cuda'),max_sequence_length=512)
            assert torch.isfinite(embedding).all();memo[key]=(embedding.cpu().contiguous(),count)
        embedding,count=memo[key]
        p=out/'prompt_embedding.safetensors';save_file({'prompt_embeds':embedding},str(p))
        atomic(out/'embedding.json',{'path':str(p),'sha256':sha(p),'tokens':count,'prompt_sha256':identity(info['prompt']),
            'render_inputs_sha256':sha(out/'render_inputs.json'),'separate_encoder_process':True,
            'backend_fingerprint':config()['_backend_fingerprint'],
            'identical_text_only_prompt_embedding_reused_within_batch':True})
        print('ENCODED',info['case_id'],info['attempt'],count,flush=True)

def edit(infos):
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import Flux2Pipeline,Flux2Transformer2DModel,AutoencoderKLFlux2,FlowMatchEulerDiscreteScheduler
    from safetensors.torch import load_file
    pending=[]
    for info in infos:
        validate_info(info);p=Path(info['output_dir'])/'generation.json'
        if p.exists():
            g=read(p);assert sha(g['final_image_path'])==g['final_image_sha256']
            assert g.get('render_inputs_sha256')==sha(Path(info['output_dir'])/'render_inputs.json')
            assert g.get('backend_fingerprint')==config()['_backend_fingerprint']
            assert audit(info,np.asarray(Image.open(g['final_image_path']).convert('RGB')))==g['checks']
        else:pending.append(info)
    if not pending:return
    c=config();assert c['flux_steps']==28 and c['flux_guidance_scale']==4 and c['flux_ROI_size']==512
    model_path=c['flux_model_path'];torch.cuda.set_per_process_memory_fraction(.94)
    transformer=Flux2Transformer2DModel.from_pretrained(model_path,subfolder='transformer',torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,device_map={'':0},local_files_only=True).eval();transformer.requires_grad_(False)
    vae=AutoencoderKLFlux2.from_pretrained(model_path,subfolder='vae',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda').eval();vae.requires_grad_(False)
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(model_path,subfolder='scheduler',local_files_only=True)
    pipe=Flux2Pipeline(transformer=transformer,vae=vae,scheduler=scheduler,text_encoder=None,tokenizer=None)
    pipe.set_progress_bar_config(disable=True)
    for info in pending:
        out=Path(info['output_dir']);e=validate_embedding(info)
        refs=[Image.open(out/name).convert('RGB') for name in ['scene_roi_512.png','reference_512.png','target_guide_512.png']]
        encoded=load_file(e['path'])['prompt_embeds'].to('cuda');torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        with torch.inference_mode():
            raw=pipe(image=refs,prompt_embeds=encoded,height=512,width=512,num_inference_steps=28,guidance_scale=4.,
                generator=torch.Generator(device='cuda').manual_seed(info['seed'])).images[0]
        raw.save(out/'flux_raw_roi.png');final,checks=compose(info,raw);path=out/'added_final.png';Image.fromarray(final).save(path)
        g={'status':'PASS' if checks['program_pass'] else 'FAIL','program_pass':checks['program_pass'],
            'case_id':info['case_id'],'attempt':info['attempt'],'model':'black-forest-labs/FLUX.2-dev','model_path':model_path,
            'steps':28,'guidance':4.0,'seed':info['seed'],'elapsed_seconds':time.monotonic()-start,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'render_inputs_sha256':sha(out/'render_inputs.json'),'final_image_path':str(path),'final_image_sha256':sha(path),
            'backend_fingerprint':c['_backend_fingerprint'],'weights_content_hashed':False,
            'actual_bbox_pixel':info['object_bbox_pixel'],'actual_bbox_norm1000':info['object_bbox_norm1000'],
            'checks':checks,'scale':1.0,'requires_visual_review':True,'FLUX_only_exterior_shadow_and_seams':True}
        atomic(out/'generation.json',g);print('EDITED',info['case_id'],info['attempt'],g['status'],round(g['elapsed_seconds'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['encode','edit']);p.add_argument('--jobs',required=True);a=p.parse_args()
    infos=read(a.jobs);assert infos
    (encode if a.phase=='encode' else edit)(infos)
