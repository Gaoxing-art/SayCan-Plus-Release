"""Shared scale-one foreground rotation for planning and compositing.

Quarter turns use exact numpy permutations. Other angles use deterministic
premultiplied bicubic rasterization on an expanded transparent canvas, then
remove transparent padding only. No source part is cropped or resized.
Arbitrary-angle output is not claimed to preserve raster area or source bytes.
"""
from __future__ import annotations

import math
import numbers

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

VERSION = 'scale-one-anyangle-premultiplied-bicubic-v1'
_GUARD = 4


def normalize_angle(value):
    """Validate, rather than silently wrap or snap, a model-proposed angle."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError('Rotation must be a finite numeric angle in [0,360)')
    angle = float(value)
    if not math.isfinite(angle) or not 0 <= angle < 360:
        raise ValueError('Rotation must be a finite numeric angle in [0,360)')
    return angle


def _source_mask(mask):
    value = np.asarray(mask, dtype=bool)
    if value.ndim != 2 or not value.shape[0] or not value.shape[1] or not value.any():
        raise ValueError('Source foreground mask must be a nonempty 2D array')
    return value


def _bbox(mask):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError('Rotation produced no visible foreground')
    return [int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1]


def rotation_geometry(width, height, angle):
    """Return the scale-one affine and padded raster canvas, not a suggested pose.

    For actual tight foreground bounds use rotate_mask: a nonrectangular object
    can have a smaller footprint than its source rectangle after rotation.
    """
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError('Positive integer source pixel dimensions required')
    angle = normalize_angle(angle)
    quarter = angle % 90 == 0
    if quarter:
        k = int(angle // 90)
        c, s = ((1.,0.),(0.,1.),(-1.,0.),(0.,-1.))[k]
        output_width, output_height = (height,width) if k % 2 else (width,height)
        source_padding = 0
    else:
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        # Guard the bicubic kernel support; this expands canvas, never the object.
        output_width = math.ceil(abs(width*c)+abs(height*s)) + 2*_GUARD
        output_height = math.ceil(abs(width*s)+abs(height*c)) + 2*_GUARD
        source_padding = _GUARD
    matrix = [[c,-s],[s,c]]  # Clockwise in the image's x-right/y-down convention.
    determinant = c*c+s*s
    source_cx, source_cy = width/2+source_padding, height/2+source_padding
    output_cx, output_cy = output_width/2, output_height/2
    inverse = [c,s,source_cx-c*output_cx-s*output_cy,
               -s,c,source_cy+s*output_cx-c*output_cy]
    return dict(protocol_version=VERSION,angle_degrees_clockwise=angle,scale=1.0,
        rotation_matrix=matrix,rotation_matrix_determinant=determinant,
        source_width_pixels=width,source_height_pixels=height,
        expanded_width_pixels=output_width,expanded_height_pixels=output_height,
        source_padding_pixels=source_padding,inverse_affine_for_padded_source=inverse,
        exact_quarter_turn=quarter,rasterization_resampled=not quarter,
        resampling='none; numpy quarter-turn permutation' if quarter else 'premultiplied bicubic',
        alpha_quantization='uint8 round to nearest',pillow_version=PILLOW_VERSION)


def _float_transform(channel, geometry):
    padded = np.pad(np.asarray(channel,dtype=np.float32), geometry['source_padding_pixels'])
    opened = Image.fromarray(padded)
    transformed = opened.transform(
        (geometry['expanded_width_pixels'],geometry['expanded_height_pixels']),
        Image.Transform.AFFINE,geometry['inverse_affine_for_padded_source'],
        resample=Image.Resampling.BICUBIC,fillcolor=0)
    value = np.asarray(transformed,dtype=np.float32).copy()
    transformed.close();opened.close()
    return value


def _alpha(mask, angle):
    mask = _source_mask(mask)
    geometry = rotation_geometry(mask.shape[1],mask.shape[0],angle)
    if geometry['exact_quarter_turn']:
        alpha = np.ascontiguousarray(np.rot90(mask,k=-int(geometry['angle_degrees_clockwise']//90))).astype(np.uint8)*255
        edge_clear = True
    else:
        floating = np.clip(_float_transform(mask.astype(np.float32),geometry),0.,1.)
        alpha = np.rint(floating*255).astype(np.uint8)
        edge_clear = not (alpha[0].any() or alpha[-1].any() or alpha[:,0].any() or alpha[:,-1].any())
        if not edge_clear:
            raise ValueError('Expanded canvas did not contain the complete rotated kernel support')
    bounds = _bbox(alpha > 0)
    x0,y0,x1,y1 = bounds
    tight = np.ascontiguousarray(alpha[y0:y1,x0:x1])
    geometry.update(tight_bbox_in_expanded_canvas_pixel=bounds,
        rotated_width_pixels=x1-x0,rotated_height_pixels=y1-y0,
        transparent_padding_only_trimmed=True,expanded_outer_edge_is_transparent=edge_clear,
        rotated_extent_not_clipped=True,source_foreground_pixel_count=int(mask.sum()),
        rotated_foreground_pixel_count=int((tight>0).sum()),
        source_raster_area_exactly_preserved=(int((tight>0).sum())==int(mask.sum())) if geometry['exact_quarter_turn'] else None,
        arbitrary_angle_area_difference_is_rasterization_not_scale=not geometry['exact_quarter_turn'])
    return tight,geometry


def rotate_mask(mask, angle):
    """Tight rotated raster support used by both planner geometry and rendering."""
    alpha,_ = _alpha(mask,angle)
    return alpha > 0


def rotate_foreground(rgb, mask, angle):
    """Return rgb/alpha/mask plus an honest continuous-vs-raster geometry audit."""
    source = np.asarray(rgb)
    mask = _source_mask(mask)
    if source.dtype != np.uint8 or source.shape != (*mask.shape,3):
        raise ValueError('RGB must be a uint8 HxWx3 array matching its source mask')
    alpha,geometry = _alpha(mask,angle)
    x0,y0,x1,y1 = geometry['tight_bbox_in_expanded_canvas_pixel']
    if geometry['exact_quarter_turn']:
        rotated = np.rot90(source,k=-int(geometry['angle_degrees_clockwise']//90))
        rotated = np.ascontiguousarray(rotated[y0:y1,x0:x1])
    else:
        # Interpolate premultiplied colors and coverage with the same affine.
        # Unpremultiplication prevents transparent black from darkening edges.
        floating_alpha = np.clip(_float_transform(mask.astype(np.float32),geometry),0.,1.)
        channels=[]
        for index in range(3):
            premultiplied=(source[:,:,index].astype(np.float32)/255.)*mask
            transformed=np.clip(_float_transform(premultiplied,geometry),0.,floating_alpha)
            straight=np.divide(transformed,floating_alpha,out=np.zeros_like(transformed),where=floating_alpha>1e-8)
            channels.append(np.rint(np.clip(straight,0.,1.)*255).astype(np.uint8))
        rotated = np.ascontiguousarray(np.stack(channels,axis=2)[y0:y1,x0:x1])
    support = alpha > 0
    assert rotated.shape[:2] == alpha.shape == support.shape
    return {'rgb':rotated,'mask':support,'alpha':alpha,'metadata':geometry}


def rotate_object(rgb, mask, angle):
    """Compatibility tuple API; alpha-aware compositing uses rotate_foreground."""
    value=rotate_foreground(rgb,mask,angle)
    return value['rgb'],value['mask']


def composite_rotated(original_patch, rgb, alpha):
    """Blend source antialiasing once, before the foreground is locked to FLUX."""
    original=np.asarray(original_patch)
    rgb=np.asarray(rgb)
    alpha=np.asarray(alpha)
    if original.dtype != np.uint8 or rgb.dtype != np.uint8 or alpha.dtype != np.uint8:
        raise ValueError('Compositing expects uint8 RGB and alpha')
    if original.shape != rgb.shape or alpha.shape != original.shape[:2]:
        raise ValueError('RGB/alpha destination dimensions differ')
    weight=alpha.astype(np.float64)/255.
    return np.rint(rgb.astype(np.float64)*weight[:,:,None]+
        original.astype(np.float64)*(1-weight[:,:,None])).astype(np.uint8)
