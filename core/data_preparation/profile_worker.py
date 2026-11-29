"""Offline, read-only Train difficulty inference with this run's completed SFT2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from core.inference.frame_contract import parse_frame


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def verify_job(path):
    path = Path(path).resolve()
    from core.data_preparation.difficulty import verify_profile_job
    job = verify_profile_job(path)
    if identity({k: v for k, v in job.items() if k != 'job_identity'}) != job['job_identity']:
        raise ValueError('Profiling job changed')
    if sha(job['query_inputs_path']) != job['query_inputs_sha256']:
        raise ValueError('Profiling inputs changed')
    if sha(Path(job['frame_adapter']) / 'adapter_model.safetensors') != job['frame_adapter_sha256']:
        raise ValueError('Profiling SFT2 adapter changed')
    if sha(Path(job['frame_adapter']) / 'SAYCAN_STAGE.json') != job['frame_stage_sha256']:
        raise ValueError('Profiling SFT2 receipt changed')
    if sha(Path(job['frame_adapter']) / 'adapter_config.json') != job['adapter_config_sha256']:
        raise ValueError('Profiling SFT2 LoRA configuration changed')
    if sha(Path(job['base_model']) / 'config.json') != job['base_model_config_sha256']:
        raise ValueError('Profiling backbone configuration changed')
    for key in ['runtime_hashes', 'media_sha256']:
        for filename, digest in job[key].items():
            if sha(filename) != digest:
                raise ValueError('Profiling source/media changed: ' + filename)
    if sha(job['source_build_manifest_path']) != job['source_build_manifest_sha256']:
        raise ValueError('Profiling benchmark receipt changed')
    return job


def _final(raw):
    return raw.rsplit('</think>', 1)[-1].strip()


def generate_outputs(model, processor, queries, generation, *, sample, device='cuda:0'):
    """Real generate path; CPU tests inject processor/model, never load weights."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    messages = [q['messages'] for q in queries]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt', padding=True, truncation=False, enable_thinking=True)
    ids = inputs['input_ids']
    if ids.ndim != 2 or ids.shape[0] != len(queries) or inputs['attention_mask'].shape != ids.shape:
        raise ValueError('Profiling processor batch/attention shape differs')
    mask = inputs['attention_mask']
    if (not bool(((mask == 0) | (mask == 1)).all()) or not bool((mask.sum(dim=1) > 0).all())
            or bool((mask[:, 1:] < mask[:, :-1]).any())):
        raise ValueError('Profiling expects nonempty binary left-padded prompts')
    if int(ids.shape[1]) > generation.get('max_prompt_tokens', 12288):
        raise ValueError('Profiling prompt exceeds the GRPO budget; never truncate')
    image_count = sum(len(q['images']) for q in queries)
    if (inputs.get('image_grid_thw') is None or inputs['image_grid_thw'].shape != (image_count, 3)
            or not bool((inputs['image_grid_thw'] > 0).all())
            or inputs.get('pixel_values') is None or inputs['pixel_values'].numel() == 0):
        raise ValueError('Profiling vision tensors must cover every supplied image')
    if 'num_truncated_tokens' in inputs and any(int(x) for x in inputs['num_truncated_tokens']):
        raise ValueError('Profiling processor truncated inputs')
    if sample and len(queries) != 1:
        raise ValueError('Four sampled responses are generated per query with independent query seeds')
    inputs = inputs.to(device)
    prefix = inputs['input_ids']
    width = int(prefix.shape[1])
    think_end = processor.tokenizer.convert_tokens_to_ids('</think>')
    if think_end is None or think_end == getattr(processor.tokenizer, 'unk_token_id', None):
        raise ValueError('Tokenizer must expose a distinct thinking terminator')

    class ForceThinkEnd(LogitsProcessor):
        def __call__(self, input_ids, scores):
            generated = input_ids[:, width:]
            if generated.shape[1] >= generation['thinking_token_budget']:
                open_rows = ~(generated == think_end).any(dim=1)
                scores[open_rows] = float('-inf')
                scores[open_rows, think_end] = 0
            return scores

    count = generation['sample_n'] if sample else 1
    kwargs = dict(do_sample=sample, max_new_tokens=generation['max_new_tokens'], use_cache=True,
        num_return_sequences=count, logits_processor=LogitsProcessorList([ForceThinkEnd()]))
    if sample:
        seed = int(identity([generation['seed'], queries[0]['record_id']])[:8], 16)
        torch.manual_seed(seed)
        if str(device).startswith('cuda'):
            torch.cuda.manual_seed_all(seed)
        kwargs.update(temperature=generation['temperature'], top_p=generation['top_p'], top_k=0)
    with torch.inference_mode():
        outputs = model.generate(**inputs, **kwargs)
    expected = prefix.repeat_interleave(count, dim=0)
    if outputs.shape[0] != len(queries) * count or not torch.equal(outputs[:, :width], expected):
        raise ValueError('Profiling generation changed the supplied prompt/order')
    eos = getattr(model.generation_config, 'eos_token_id', None)
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    if not eos:
        raise ValueError('Profiling generation must expose EOS tokens')
    rows = []
    for sequence in outputs[:, width:].detach().cpu().tolist():
        end = next((i for i, token in enumerate(sequence) if token in eos), None)
        valid = end is not None and 0 < end + 1 <= generation['max_new_tokens']
        text_tokens = sequence[:end] if end is not None else sequence
        raw = processor.tokenizer.decode(text_tokens, skip_special_tokens=True)
        rows.append(dict(raw_output=raw, generation_valid=valid,
                         tokens=end + 1 if end is not None else len(sequence)))
    return rows


def execute(path):
    # All contracts are checked before importing or loading model frameworks.
    path = Path(path).resolve()
    job = verify_job(path)
    output = Path(job['output'])
    if output != path.parent or not output.is_absolute():
        raise ValueError('Profiling output must be its own new job directory')
    inputs = read(job['query_inputs_path'])
    generation = job['generation']
    if generation['sample_n'] != 4 or generation['batch_size'] < 4:
        raise ValueError('Profiling uses one greedy and four sampled responses, batch >=4')
    measurements = output / 'measurements.jsonl'
    if measurements.exists():
        raise FileExistsError('Profiling is fail-closed; prepare a fresh profile after partial/error work')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('Profiling execution needs a local CUDA GPU')
    processor = AutoProcessor.from_pretrained(job['base_model'], local_files_only=True, trust_remote_code=False,
        min_pixels=65536, max_pixels=262144)
    processor.image_processor.min_pixels = 65536
    processor.image_processor.max_pixels = 262144
    if hasattr(processor.image_processor, 'size'):
        processor.image_processor.size = dict(shortest_edge=65536, longest_edge=262144)
    processor.tokenizer.padding_side = 'left'
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    base = Qwen3VLForConditionalGeneration.from_pretrained(job['base_model'], local_files_only=True,
        dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa', trust_remote_code=False)
    model = PeftModel.from_pretrained(base, job['frame_adapter'], is_trainable=False,
        autocast_adapter_dtype=True, local_files_only=True)
    saved = load_file(str(Path(job['frame_adapter']) / 'adapter_model.safetensors'), device='cpu')
    live = get_peft_model_state_dict(model)
    if (set(saved) != set(live)
            or any(saved[name].dtype != live[name].dtype or not torch.equal(saved[name], live[name].detach().cpu()) for name in saved)):
        raise ValueError('Profiling did not load the exact current SFT2 tensors')
    model.eval().requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Difficulty profiling must be read-only')
    greedy = {}
    for start in range(0, len(inputs), generation['batch_size']):
        batch = inputs[start:start + generation['batch_size']]
        results = generate_outputs(model, processor, batch, generation, sample=False)
        greedy.update((q['record_id'], result) for q, result in zip(batch, results))
    try:
        with measurements.open('x') as stream:
            for measured, query in enumerate(inputs, start=1):
                samples = generate_outputs(model, processor, [query], generation, sample=True)
                results = [greedy[query['record_id']], *samples]
                raw_outputs = [result['raw_output'] for result in results]
                valid = [result['generation_valid'] for result in results]
                parsed = [parse_frame(_final(raw), query['frames']) for raw in raw_outputs]
                row = dict(record_id=query['record_id'], job_identity=job['job_identity'],
                    source_row_sha256=query['source_row_sha256'], status='success',
                    raw_outputs=raw_outputs, generation_valid=valid,
                    greedy_frame_id=parsed[0]['frame_id'] if valid[0] and parsed[0]['valid'] else None,
                    sampled_frame_ids=[p['frame_id'] if ok and p['valid'] else None for p, ok in zip(parsed[1:], valid[1:])],
                    response_tokens=[r['tokens'] for r in results], training_updates=0)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                print(json.dumps(dict(record_id=row['record_id'], measured=measured, total=len(inputs), GPU_work=True)), flush=True)
    except Exception as error:
        atomic(output / 'PROFILE_ERROR.json', dict(status='ERROR', error_type=type(error).__name__,
            job_identity=job['job_identity'], automatic_retry=False))
        raise
    verify_job(path)
    atomic(output / 'measurements_receipt.json', dict(schema_version=1, status='COMPLETE',
        job_identity=job['job_identity'], query_inputs_sha256=job['query_inputs_sha256'],
        measurements_sha256=sha(measurements), frame_adapter_sha256=job['frame_adapter_sha256'],
        unchanged_adapter=True, training_updates=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    execute(parser.parse_args().job)
