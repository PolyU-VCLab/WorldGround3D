"""CPU-only native integer-pixel labels for train-only query surface depth.

No depth interpolation, model-dependent point selection, or repeated pixels.
The 2x2 or 4x4 strata provide spatial coverage; empty strata are filled from remaining
eligible pixels. At most 16 labels per object, independently of raster size.
"""
import numpy as np
import torch

POINTS_PER_OBJECT = 16


def _stratified_indices(x, y, bounds, rng, limit=POINTS_PER_OBJECT):
    if limit != POINTS_PER_OBJECT:
        raise ValueError(f"Surface16 requires {POINTS_PER_OBJECT} points")
    grid = 4
    n = len(x)
    if n <= limit:
        return rng.permutation(n)
    left, top, right, bottom = bounds
    sx = np.clip(((x-left) * grid / max(right-left, 1)).astype(int), 0, grid-1)
    sy = np.clip(((y-top) * grid / max(bottom-top, 1)).astype(int), 0, grid-1)
    strata = sy * grid + sx
    order = rng.permutation(n)
    _, first = np.unique(strata[order], return_index=True)
    chosen = order[first]
    if len(chosen) < limit:
        used = np.zeros(n, bool); used[chosen] = True
        chosen = np.concatenate((chosen, order[~used[order]][:limit-len(chosen)]))
    return rng.permutation(chosen)


def sample_query_surface_xyz_points(record, selected, valid3d, boxes_current, *,
                              original_K, original_to_current, image_size_wh, rng,
                              tolerance_m=.05, points=POINTS_PER_OBJECT):
    """Return fixed [GT,points] small tensors; disabled slots carry finite zeros.

    Geometry is tested in source XYZ box axes. Only integer source pixels are
    read. Dataset augmentation maps coordinates and K, never the depth raster.
    """
    if type(points) is not int or points != POINTS_PER_OBJECT:
        raise ValueError(f"Surface16 requires {POINTS_PER_OBJECT} points")
    count = len(selected); shape = (count, points)
    ann=record["annotation"]
    if ann.get("coordinate_system") != "opencv_camera" or ann.get("length_unit") != "m":
        raise ValueError("XYZ supervision requires OpenCV RGB camera coordinates in meters")
    result = dict(offset_xyz_m=np.zeros((*shape,3),np.float32), surface_xyz_m=np.zeros((*shape,3),np.float32), depth_m=np.ones(shape, np.float32),
        rays=np.zeros((*shape, 3), np.float32), pixel_xy=np.zeros((*shape, 2), np.float32),
        original_pixel_xy=np.zeros((*shape, 2), np.int64),
        weights=np.zeros(shape, np.float32), valid=np.zeros(shape, bool),
        is_original=np.zeros(shape, bool), eligible_count=np.zeros(count, np.int64))
    w,h = record['annotation']['image_size_wh']
    def plane(key,mask):
        d=record.get(key)
        if d is None:return np.zeros((h,w),np.float32),np.zeros((h,w),bool)
        d=np.asarray(d,dtype=np.float32)
        if d.shape!=(h,w):raise ValueError('Surface label must use native RGB grid')
        valid=np.asarray(record[mask],bool)&np.isfinite(d)&(d>0)
        return np.where(valid,d,0),valid
    original,observed=plane('depth_m','depth_valid_mask')
    complete,completed=plane('depth_dense_m','depth_dense_valid_mask')
    depth=np.where(observed,original,complete)
    depth_valid=observed|completed
    if not depth_valid.any() or not any(valid3d):
        return {k:torch.from_numpy(v) for k,v in result.items()}
    K=np.asarray(original_K,np.float64); invK=np.linalg.inv(K)
    A=np.asarray(original_to_current,np.float64); invA=np.linalg.inv(A)
    size=np.asarray(image_size_wh,np.float64)
    for slot,(idx,active) in enumerate(zip(selected,valid3d)):
        if not active:continue
        inst=record['annotation']['instances'][idx]
        center=np.asarray(inst['center_cam_m'],np.float64)
        dims=np.asarray(inst['dimensions_xyz_m'],np.float64)
        R=np.asarray(inst['rotation_cam'],np.float64)
        if not (np.isfinite(center).all() and np.isfinite(dims).all() and (dims>0).all()
                and np.isfinite(R).all() and np.allclose(R.T@R,np.eye(3),atol=2e-4)):
            raise ValueError('Invalid active cuboid for surface labels')
        l,t,r,b=boxes_current[slot]
        corners=np.array([[l,t,1],[r,t,1],[l,b,1],[r,b,1]],np.float64)@invA.T
        corners=corners[:,:2]/corners[:,2:]
        lo=np.maximum(np.ceil(corners.min(0)).astype(int),0)
        hi=np.minimum(np.ceil(corners.max(0)).astype(int),[w,h])
        if np.any(hi<=lo):continue
        ys,xs=np.nonzero(depth_valid[lo[1]:hi[1],lo[0]:hi[0]])
        xs=xs+lo[0];ys=ys+lo[1]
        z=depth[ys,xs]
        # Chunk large ROIs to bound CPU peak memory.
        accepted=[]
        for start in range(0,len(xs),65536):
            xx,yy=xs[start:start+65536],ys[start:start+65536]
            pix=np.stack((xx,yy,np.ones(len(xx))),-1)
            rays=pix@invK.T;rays/=rays[:,2:]
            local=(rays*z[start:start+65536,None]-center)@R
            current=pix@A.T;current=current[:,:2]/current[:,2:]
            keep=(np.abs(local)<=dims*.5+tolerance_m).all(-1)
            keep&=(current>=0).all(-1)&(current<size).all(-1)
            keep&=(current[:,0]>=l)&(current[:,0]<r)&(current[:,1]>=t)&(current[:,1]<b)
            accepted.append(np.flatnonzero(keep)+start)
        good=np.concatenate(accepted) if accepted else np.empty(0,int)
        result['eligible_count'][slot]=len(good)
        if not len(good):continue
        chosen=good[_stratified_indices(xs[good],ys[good],(*lo,*hi),rng,limit=points)]
        x,y,z=xs[chosen],ys[chosen],z[chosen];n=len(chosen)
        pix=np.stack((x,y,np.ones(n)),-1)
        rays=pix@invK.T;rays/=rays[:,2:]
        current=pix@A.T;current=current[:,:2]/current[:,2:]
        is_original=observed[y,x]
        # Native and completed depth have equal weight, including depth boundaries.
        weights=np.ones(n, dtype=np.float32)
        surface_xyz=rays*z[:,None]
        offset_xyz=surface_xyz-center
        for key,value in dict(offset_xyz_m=offset_xyz,surface_xyz_m=surface_xyz,depth_m=z,rays=rays,pixel_xy=current,
                              original_pixel_xy=np.stack((x,y),-1),weights=weights,
                              valid=np.ones(n,bool),is_original=is_original).items():
            result[key][slot,:n]=value
    return {k:torch.from_numpy(v) for k,v in result.items()}
