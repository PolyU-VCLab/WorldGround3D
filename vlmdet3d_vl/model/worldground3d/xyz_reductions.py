import torch
from torch import distributed as dist

def _global_sum(value: torch.Tensor) -> torch.Tensor:
    result = value.detach().float().clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


def global_instance_mean(local_sum: torch.Tensor, local_count: torch.Tensor):
    stats = _global_sum(torch.stack((local_sum.detach().float(),
                                    local_count.detach().float())))
    if not bool(torch.isfinite(stats).all().item()):
        raise FloatingPointError("non-finite log-depth/offset global loss numerator/count")
    count = stats[1]
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    local = local_sum * world / count.clamp_min(1)
    mean = stats[0] / count.clamp_min(1)
    if not bool(torch.isfinite(local).all().item()):
        raise FloatingPointError("non-finite log-depth/offset rank-scaled loss")
    return local + (mean - local.detach()), mean, count


