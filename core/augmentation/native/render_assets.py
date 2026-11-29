"""Native-size addition geometry and exact pixel preservation; no model loading."""
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from pathlib import Path
from .common import atomic, identity, read, sha, freeze
from .assets import checked_image,validate_asset
from .rotation_geometry import rotate_foreground,composite_rotated
from .placement_policy import validate_position

SHADOW_PROMPT=(
    'Image 1 already contains the additional reference object rigidly placed at its final native pixel size. '
    'Image 2 is the exact reference object. Image 3 marks only its exterior contact-shadow and seam region. '
    'Blend only that exterior ring onto the existing visible scene surface. Do not generate, move, resize, rotate, '
    'crop, repaint, repair or clean the object. Preserve every content, stain, damage and texture detail. '
    'Keep the original protected object and all unmasked scene pixels unchanged. '
    'Only exterior contact shadows and edge blending; no additional objects, text or guide marks.')

def arrays(asset,row):
    validate_asset(asset,row)
    assert asset['status']=='PASS'
    rgba=np.asarray(Image.open(asset['rgba_path']).convert('RGBA'))
    return rgba[:,:,:3].copy(),rgba[:,:,3]>0

def bbox(mask):
    yy,xx=np.nonzero(mask);assert len(xx)
    return [int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1]

def geometry(job,ready_asset):
    rgb,mask=arrays(job['donor_asset'],job['donor'])
    validate_asset(ready_asset,job['ready']);assert ready_asset['status']=='PASS'
    protected=np.asarray(Image.open(ready_asset['mask_path']).convert('L'))>0
    return {'canvas_width':job['ready']['width'],'canvas_height':job['ready']['height'],
        'source_object_width_pixels':int(mask.shape[1]),'source_object_height_pixels':int(mask.shape[0]),
        'source_mask_crop':mask,'protected_original_bbox_pixel':job['ready']['bbox_pixel']},protected,rgb,mask

def inspection(job,path,previous=(),current=None):
    image=checked_image(job['ready']);d=ImageDraw.Draw(image);width=max(2,image.width//400)
    d.rectangle(job['ready']['bbox_pixel'],outline='red',width=width)
    for old in previous:d.rectangle(old,outline='orange',width=width)
    if current:d.rectangle(current,outline='lime',width=width)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);image.save(path);return str(path)

def plan_request(job,ready_asset,previous,out):
    geo,_,_,_=geometry(job,ready_asset)
    p={k:v for k,v in geo.items() if k!='source_mask_crop'}
    p.update({'case_id':job['case_id'],'target_query':job['ready']['query_text'],
        'object_name':job['donor']['object_name'],'expected_added_category':job['category'],
        'selected_donor_reason':job['donor']['source_reason'],'scale':1.0,
        'previous_rejected_locations':[{k:x.get(k) for k in ['attempt','bbox_pixel','decision','feedback']} for x in previous],
        'preserve_original_READY':True,'required_context':job.get('required_context',[]),
        'foreground_dimensions_are_native_pixels':True})
    guide=inspection(job,Path(out)/'planning_guide.png',[x['bbox_pixel'] for x in previous if x.get('bbox_pixel')])
    return p,[job['ready']['image_path'],job['donor']['image_path'],job['donor_asset']['foreground_path'],guide]

def letterbox(image,size=512):
    scale=min(size/image.width,size/image.height)
    dims=[max(1,round(image.width*scale)),max(1,round(image.height*scale))]
    offset=[(size-dims[0])//2,(size-dims[1])//2]
    output=Image.new('RGB',(size,size),(128,128,128))
    output.paste(image.resize(tuple(dims),Image.Resampling.LANCZOS),tuple(offset))
    return output,{'offset':offset,'resized_dimensions':dims,'original_dimensions':list(image.size),'size':size}

def context_box(box,width,height):
    x0,y0,x1,y1=box;margin=max(24,round(max(x1-x0,y1-y0)*.25))
    return [max(0,x0-margin),max(0,y0-margin),min(width,x1+margin),min(height,y1+margin)]

def prepare(job,ready_asset,plan,previous,out,attempt):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    geo,protected,source_rgb,source_mask=geometry(job,ready_asset)
    position=validate_position(plan,geo,[x['bbox_pixel'] for x in previous if x.get('bbox_pixel')],protected)
    atomic(out/'position_check.json',position)
    if not position['valid']:return None,position
    original=np.asarray(checked_image(job['ready']));rot=rotate_foreground(source_rgb,source_mask,plan['rotation_degrees_clockwise'])
    x0,y0,x1,y1=position['bbox_pixel'];h,w=rot['mask'].shape
    assert [x1-x0,y1-y0]==[w,h]
    rigid=original.copy();rigid[y0:y1,x0:x1]=composite_rotated(original[y0:y1,x0:x1],rot['rgb'],rot['alpha'])
    obj=np.zeros(protected.shape,dtype=bool);obj[y0:y1,x0:x1]=rot['mask']
    assert not np.any(obj&protected)
    base=Image.fromarray(obj.astype('uint8')*255)
    radius=max(3,min(24,round(min(w,h)*.08)));kernel=2*radius+1
    envelope=np.asarray(base.filter(ImageFilter.MaxFilter(kernel)))>0
    shadow=envelope&~obj&~protected
    weight=np.asarray(base.filter(ImageFilter.MaxFilter(max(3,2*(radius//3)+1))).filter(ImageFilter.GaussianBlur(max(1,radius/2))),dtype=np.float32)/255
    weight[~shadow]=0;weight*=.75
    roi=context_box(position['bbox_pixel'],original.shape[1],original.shape[0])
    rx0,ry0,rx1,ry1=roi;inside=np.zeros(protected.shape,dtype=bool);inside[ry0:ry1,rx0:rx1]=True
    shadow&=inside;weight[~shadow]=0
    Image.fromarray(rigid).save(out/'rigid_canvas.png')
    for name,mask in [('rigid_object_mask',obj),('shadow_mask',shadow),('protected_ready_mask',protected)]:
        Image.fromarray(mask.astype('uint8')*255).save(out/(name+'.png'))
    Image.fromarray(rot['rgb']).save(out/'rotated_object_rgb.png');Image.fromarray(rot['alpha']).save(out/'rotated_object_alpha.png')
    np.save(out/'composite_alpha.npy',weight)
    scene,lb=letterbox(Image.fromarray(rigid).crop(roi));scene.save(out/'scene_roi_512.png')
    ref,_=letterbox(Image.open(job['donor_asset']['foreground_path']).convert('RGB'));ref.save(out/'reference_512.png')
    guide=rigid.copy();guide[shadow]=np.rint(.5*guide[shadow]+.5*np.array([255,0,255])).astype('uint8')
    g,_=letterbox(Image.fromarray(guide).crop(roi));g.save(out/'target_guide_512.png')
    inspection(job,out/'inspection_guide.png',[p['bbox_pixel'] for p in previous if p.get('bbox_pixel')],position['bbox_pixel'])
    Image.fromarray(source_rgb).save(out/'source_object_rgb.png');Image.fromarray(source_mask.astype('uint8')*255).save(out/'source_object_mask.png')
    donor_context=context_box(job['donor_asset']['native_bounds'],job['donor']['width'],job['donor']['height'])
    checked_image(job['donor']).crop(donor_context).save(out/'source_context.png')
    data={'version':'07-native-addition-v1','case_id':job['case_id'],'attempt':attempt,
        'job_sha256':identity(job),'plan_sha256':identity(plan),'previous_sha256':identity(previous),
        'protected_asset_sha256':identity(ready_asset),'required_context':job.get('required_context',[]),
        'backend_fingerprint':job['backend_fingerprint'],'original_image_path':job['ready']['image_path'],
        'original_image_sha256':job['ready']['image_sha256'],'donor_image_sha256':job['donor']['image_sha256'],
        'object_bbox_pixel':position['bbox_pixel'],
        'object_bbox_norm1000':[round(v/geo['canvas_width' if i%2==0 else 'canvas_height']*1000,4) for i,v in enumerate(position['bbox_pixel'])],
        'roi_pixel':roi,'letterbox':lb,'rotation_metadata':rot['metadata'],
        'rotation_degrees_clockwise':plan['rotation_degrees_clockwise'],'scale':1.0,
        'seed':int(identity([job['case_id'],attempt])[:8],16),'prompt':SHADOW_PROMPT,
        'conditioning_resized_only':True,'final_foreground_resize':False,
        'files_sha256':{str(p):sha(p) for p in out.iterdir() if p.suffix in ('.png','.npy')},
        'output_dir':str(out)}
    freeze(out/'render_inputs.json',data);return data,position

def verify_inputs(info):
    assert sha(info['original_image_path'])==info['original_image_sha256']
    for p,digest in info['files_sha256'].items():assert sha(p)==digest

def compose(info,raw):
    out=Path(info['output_dir']);verify_inputs(info)
    original=np.asarray(Image.open(info['original_image_path']).convert('RGB'))
    rigid=np.asarray(Image.open(out/'rigid_canvas.png').convert('RGB'))
    obj=np.asarray(Image.open(out/'rigid_object_mask.png').convert('L'))>0
    shadow=np.asarray(Image.open(out/'shadow_mask.png').convert('L'))>0
    protected=np.asarray(Image.open(out/'protected_ready_mask.png').convert('L'))>0
    alpha=np.load(out/'composite_alpha.npy');assert not np.any(alpha[obj|protected])
    lb=info['letterbox'];ox,oy=lb['offset'];lw,lh=lb['resized_dimensions'];rx0,ry0,rx1,ry1=info['roi_pixel']
    patch=np.asarray(raw.crop((ox,oy,ox+lw,oy+lh)).resize((rx1-rx0,ry1-ry0),Image.Resampling.LANCZOS))
    proposed=rigid.copy();proposed[ry0:ry1,rx0:rx1]=patch
    final=np.rint(proposed.astype('float64')*alpha[:,:,None]+rigid*(1-alpha[:,:,None])).astype('uint8')
    final[obj]=rigid[obj];final[protected]=original[protected];final[~(obj|shadow)]=original[~(obj|shadow)]
    return final,audit(info,final)

def audit(info,final):
    out=Path(info['output_dir']);verify_inputs(info)
    original=np.asarray(Image.open(info['original_image_path']).convert('RGB'));rigid=np.asarray(Image.open(out/'rigid_canvas.png').convert('RGB'))
    obj=np.asarray(Image.open(out/'rigid_object_mask.png').convert('L'))>0;shadow=np.asarray(Image.open(out/'shadow_mask.png').convert('L'))>0
    protected=np.asarray(Image.open(out/'protected_ready_mask.png').convert('L'))>0
    srgb=np.asarray(Image.open(out/'source_object_rgb.png').convert('RGB'));smask=np.asarray(Image.open(out/'source_object_mask.png').convert('L'))>0
    rot=rotate_foreground(srgb,smask,info['rotation_degrees_clockwise']);x0,y0,x1,y1=info['object_bbox_pixel']
    expected=composite_rotated(original[y0:y1,x0:x1],rot['rgb'],rot['alpha']);changed=np.any(final!=original,axis=2)
    checks={'object_pixels_exact_rotated_reference':bool(np.array_equal(final[obj],rigid[obj]) and np.array_equal(final[y0:y1,x0:x1][rot['mask']],expected[rot['mask']])),
        'rigid_transform_scale_one':bool(rot['metadata']['scale']==1.0 and abs(rot['metadata']['rotation_matrix_determinant']-1)<1e-12),
        'rotated_extent_not_clipped':rot['metadata']['rotated_extent_not_clipped'] is True,
        'rotated_extent_exact':bbox(obj)==info['object_bbox_pixel'],
        'transformed_mask_exact':bool(np.array_equal(obj[y0:y1,x0:x1],rot['mask']) and obj.sum()==rot['mask'].sum()),
        'original_READY_changed_pixels':int(changed[protected].sum()),
        'outside_object_and_shadow_changed_pixels':int(changed[~(obj|shadow)].sum()),
        'changed_pixels':int(changed.sum()),'source_mask_pixels':int(smask.sum()),'rotated_mask_pixels':int(obj.sum()),
        'object_pixels_changed_by_FLUX':int(np.any(final[obj]!=rigid[obj],axis=1).sum()),
        'mask_raster_area_change_is_not_scale':not rot['metadata']['exact_quarter_turn']}
    checks['program_pass']=bool(all(checks[k] for k in ['object_pixels_exact_rotated_reference','rigid_transform_scale_one','rotated_extent_not_clipped','rotated_extent_exact','transformed_mask_exact']) and checks['original_READY_changed_pixels']==checks['outside_object_and_shadow_changed_pixels']==0 and checks['changed_pixels']>=16)
    return checks

def review_request(job,info,generation):
    out=Path(info['output_dir']);final=Image.open(generation['final_image_path']).convert('RGB')
    final.crop(info['roi_pixel']).save(out/'candidate_context.png')
    return {'case_id':job['case_id'],'attempt':info['attempt'],
        'object_name':job['donor']['object_name'],
        'original_reason':job['donor']['source_reason'],'required_context':job.get('required_context',[]),
        'state_cue_evidence':job.get('state_cue_evidence',job['donor'].get('reason_filter',{}).get('visible_state_evidence','')),
        'review_scope':'physical placement, Ready/foreground/state-cue preservation and required-context fulfillment; do not reclassify A/I','actual_added_bbox_pixel':info['object_bbox_pixel'],
        'protected_original_bbox_pixel':job['ready']['bbox_pixel'],'program_checks':generation['checks'],
        'scale':1.0,'rotation_degrees_clockwise':info['rotation_degrees_clockwise']},[
        job['ready']['image_path'],job['donor']['image_path'],str(out/'source_context.png'),
        generation['final_image_path'],str(out/'candidate_context.png'),str(out/'inspection_guide.png'),job['donor_asset']['foreground_path']]
