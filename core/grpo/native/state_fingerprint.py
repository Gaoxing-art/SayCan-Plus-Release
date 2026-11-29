"""Read-only state hashing, including FSDP DTensor's rank-local payload.

No full_tensor collectives, checkpoint/optimizer mutation, or dtype conversions.
"""
import hashlib
import numpy as np
import torch
from torch.distributed.tensor import DTensor


def signature(obj):
    if isinstance(obj,torch.Tensor):
        distributed=isinstance(obj,DTensor)
        local=obj.to_local() if distributed else obj
        tensor=local.detach().cpu().contiguous()
        value={'shape':list(obj.shape),'dtype':str(tensor.dtype),
               'sha256':hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
        if distributed:
            value.update(local_shape=list(tensor.shape),placements=[str(p) for p in obj.placements],
                         mesh_shape=list(obj.device_mesh.mesh.shape))
        return value
    if isinstance(obj,np.ndarray):
        return {'shape':list(obj.shape),'dtype':str(obj.dtype),'sha256':hashlib.sha256(obj.tobytes()).hexdigest()}
    if isinstance(obj,dict):return {str(k):signature(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [signature(v) for v in obj]
    return obj
