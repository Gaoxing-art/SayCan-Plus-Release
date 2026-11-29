"""Original-donor SAM2 box prompts only; no compositing, editing or placement."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from .common import atomic, identity, read, sha, config as external_config


def checked_image(row):
    from PIL import Image
    if sha(row['image_path']) != row['image_sha256']:
        raise ValueError('Original donor image hash changed')
    image = Image.open(row['image_path']).convert('RGB')
    if image.size != (row['width'], row['height']):
        raise ValueError('Original donor dimensions changed')
    return image


def box_prompt(row):
    box = row['bbox_pixel']
    if (len(box) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in box)
            or not 0 <= box[0] < box[2] <= row['width']
            or not 0 <= box[1] < box[3] <= row['height']):
        raise ValueError('Invalid frozen original bbox')
    return list(box)


def reason_guide(row, output):
    """One full original donor image with a box overlay for inspection only."""
    from PIL import ImageDraw
    output = Path(output)
    image = checked_image(row)
    draw = ImageDraw.Draw(image)
    draw.rectangle(box_prompt(row), outline=(255, 0, 255), width=max(2, image.width//400))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    image.close()
    return str(output)


def validate_asset(asset, row):
    if asset.get('donor_id') != row['id'] or asset.get('image_sha256') != row['image_sha256']:
        raise ValueError('SAM2 asset donor identity mismatch')
    if asset.get('bbox_pixel') != box_prompt(row):
        raise ValueError('SAM2 asset bbox mismatch')
    if asset['status'] not in ('PASS', 'EMPTY_MASK'):
        raise ValueError('Unexpected SAM2 asset status')
    for path, digest in asset.get('files_sha256', {}).items():
        if sha(path) != digest:
            raise ValueError('SAM2 asset file changed')
    if asset['status'] == 'PASS':
        from PIL import Image
        required = [asset.get(k) for k in ['foreground_path', 'rgba_path', 'mask_path']]
        if any(not isinstance(p, str) or p not in asset.get('files_sha256', {}) for p in required):
            raise ValueError('SAM2 asset missing hash-locked foreground, RGBA or mask')
        bounds = asset.get('native_bounds')
        if (not isinstance(bounds, list) or len(bounds) != 4 or
                any(type(x) is not int for x in bounds) or
                not 0 <= bounds[0] < bounds[2] <= row['width'] or
                not 0 <= bounds[1] < bounds[3] <= row['height']):
            raise ValueError('Invalid native SAM2 foreground bounds')
        expected_size = (bounds[2]-bounds[0], bounds[3]-bounds[1])
        for key in ['foreground_path', 'rgba_path']:
            with Image.open(asset[key]) as image:
                if image.size != expected_size:
                    raise ValueError('SAM2 native foreground dimensions changed')
        with Image.open(asset['mask_path']) as image:
            if image.size != (row['width'], row['height']):
                raise ValueError('SAM2 original mask canvas changed')
    return asset


def export_mask(row, mask, output, diagnostics):
    """Only isolate original pixels; foreground bounding crop does not trim its mask."""
    import numpy as np
    from PIL import Image
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image = checked_image(row)
    array = np.asarray(mask)
    if array.shape != (image.height, image.width) or not np.isfinite(array).all():
        raise ValueError('SAM2 mask dimensions or values invalid')
    selected = array > 0
    base = {'donor_id': row['id'], 'image_sha256': row['image_sha256'],
            'bbox_pixel': box_prompt(row), 'diagnostics': diagnostics,
            'sam2_prompt': 'frozen original GT bbox; object_name is not a SAM2 text prompt',
            'no_resizing': True, 'no_additional_GT_bbox_mask_clipping': True, 'no_RGB_synthesis': True}
    if selected.sum() < 16:
        result = dict(base, status='EMPTY_MASK', files_sha256={}, reason='fewer_than16_mask_pixels')
        atomic(output/'asset.json', result)
        return result
    yy, xx = np.nonzero(selected)
    bounds = [int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1]
    mask_path = output/'mask.png'
    Image.fromarray(selected.astype('uint8')*255).save(mask_path)
    alpha = Image.fromarray(selected.astype('uint8')*255)
    foreground = image.convert('RGBA')
    foreground.putalpha(alpha)
    foreground = foreground.crop(bounds)
    rgba_path = output/'foreground_rgba.png'
    foreground.save(rgba_path)
    gray = Image.new('RGB', foreground.size, (128, 128, 128))
    gray.paste(foreground, mask=foreground.getchannel('A'))
    visible = output/'foreground_gray.png'
    gray.save(visible)
    result = dict(base, status='PASS', mask_pixels=int(selected.sum()), native_bounds=bounds,
                  foreground_path=str(visible), rgba_path=str(rgba_path), mask_path=str(mask_path),
                  files_sha256={str(p): sha(p) for p in [mask_path, rgba_path, visible]})
    atomic(output/'asset.json', result)
    image.close()
    return result


def worker(spec):
    import numpy as np
    from PIL import Image
    processor = model = None
    config = spec['config']
    if external_config() != config:
        raise ValueError('SAM worker config differs from the frozen batch input')
    device = config.get('sam2_device','cuda')
    if device not in ('cpu','cuda'):
        raise ValueError('Unsupported SAM2 device')
    for job in spec['jobs']:
        row = job['donor']
        image = checked_image(row)
        box = box_prompt(row)
        import torch
        from transformers import Sam2Model, Sam2Processor
        if model is None:
            torch.set_num_threads(config.get('sam2_cpu_threads',4))
            processor = Sam2Processor.from_pretrained(config['sam2_model_path'], local_files_only=True)
            model = Sam2Model.from_pretrained(config['sam2_model_path'], local_files_only=True,
                                              device_map={'': device}).eval()
            model.requires_grad_(False)
        inputs = processor(images=image, input_boxes=[[box]], return_tensors='pt').to(device)
        with torch.inference_mode():
            output = model(**inputs)
        scores = output.iou_scores[0, 0].float().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite SAM2 scores')
        best = int(scores.argmax())
        candidates = processor.post_process_masks(output.pred_masks.cpu(), inputs['original_sizes'].cpu())[0]
        mask = candidates[0, best].numpy().astype(bool)
        diagnostics = {'method': 'original_donor_SAM2_bbox', 'sam2_model_path': config['sam2_model_path'],
                       'device':device,'predicted_iou': float(scores[best]), 'candidate_index': best,
                       'backend_contract_sha256': identity(job['contract']),
                       'model_source_fingerprint': config['_backend_fingerprint']['models']['sam2'],
                       'weights_content_hashed': False}
        export_mask(row, mask, job['output'], diagnostics)
        image.close()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', required=True)
    args = parser.parse_args()
    sys.exit(worker(read(args.jobs)))
