"""GT 2D box prompts: independent queries or all eligible boxes jointly per image.

Labels are used only to group predictions for the official evaluator. No class
name or GT 3D geometry enters the network. Keep model confidence and predicted
2D/3D boxes; do not overwrite predictions with prompt boxes.
"""
from __future__ import annotations

def boxes_by_category(row, categories, native=None):
    if native is not None:
        return native['visual_boxes'][str(row['source_image_id'])]
    from scipy.spatial.transform import Rotation
    from .omni3d import raw_annotations
    from evalkit.wilddet3d import select_bbox_xywh, coco3d_ignore
    result={c:[] for c in categories}
    for ann in raw_annotations(row):
        cat=ann.get('category_name')
        if cat not in result: continue
        box=select_bbox_xywh(ann)
        if box is None or coco3d_ignore(ann,box,image_height=int(row['height']),
                truncation_thres=.33333333,visibility_thres=.33333333,
                min_height_thres=.0625,max_height_thres=1.50,max_depth=1e8): continue
        try: Rotation.from_matrix(ann['R_cam']).as_quat()
        except ValueError: continue
        x,y,w,h=box
        result[cat].append([x,y,x+w,y+h])
    return result

def normalized_box_prompt(box, size):
    w,h=size
    x1,y1,x2,y2=box
    coords=[max(0.,min(1000.,x1/w*1000)),max(0.,min(1000.,y1/h*1000)),
            max(0.,min(1000.,x2/w*1000)),max(0.,min(1000.,y2/h*1000))]
    if coords[2]<=coords[0] or coords[3]<=coords[1]:
        raise ValueError(f'Eligible prompt box is empty after clipping: {box}, {size}')
    return {'type':'bbox','coordinates':coords}

def normalized_point_prompt(box, size):
    """One positive point at the clipped eligible 2D box center."""
    x1, y1, x2, y2 = normalized_box_prompt(box, size)['coordinates']
    return {'type': 'point', 'coordinates': [(x1+x2)/2, (y1+y2)/2]}


def run_visual_query_batch(*, boxes, batch_size, categories, query_mode="independent", prompt_type="box", **kwargs):
    from .worldground3d_omni3d import _run_query_batch
    if prompt_type not in ("box", "point"):
        raise ValueError(f"Unknown visual prompt type: {prompt_type}")
    make_prompt = normalized_point_prompt if prompt_type == "point" else normalized_box_prompt
    result=[dict(index=-1,sub_dataset=kwargs['subset'],image_id=kwargs['image_id'],
                 category=c,geometry_predictions=[],prompt_count=len(boxes.get(c,[]))) for c in categories]
    work=[(i,b) for i,c in enumerate(categories) for b in boxes.get(c,[])]
    if query_mode == "joint":
        # Match the inference API/training limit without dropping dense-scene targets.
        for offset in range(0, len(work), 100):
            group = work[offset:offset + 100]
            prompts = [make_prompt(b, kwargs['image'].size) for _, b in group]
            rows = _run_query_batch(categories=['object'], visual_prompt_lists=[prompts], **kwargs)
            predictions = rows[0]['geometry_predictions']
            if len(predictions) != len(group):
                raise ValueError('Joint box predictions must match every input prompt')
            for (i, _), prediction in zip(group, predictions):
                result[i]['geometry_predictions'].append(prediction)
        return result
    if query_mode != "independent":
        raise ValueError(f'Unknown visual query mode: {query_mode}')
    for offset in range(0,len(work),batch_size):
        chunk=work[offset:offset+batch_size]
        prompts=[[make_prompt(b,kwargs['image'].size)] for _,b in chunk]
        rows=_run_query_batch(categories=['object']*len(chunk),visual_prompt_lists=prompts,**kwargs)
        for (i,_),row in zip(chunk,rows):
            if len(row['geometry_predictions'])!=1:
                raise ValueError('Expected exactly one prediction per independent box prompt')
            result[i]['geometry_predictions'].extend(row['geometry_predictions'])
    return result
