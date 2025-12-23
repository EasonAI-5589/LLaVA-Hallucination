"""
Distributed training utilities for InstructBLIP.
Adapted from LAVIS.
"""

import os
import torch
import torch.distributed as dist


def is_dist_avail_and_initialized():
    """Check if distributed training is available and initialized."""
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    """Get world size for distributed training."""
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """Get rank for distributed training."""
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    """Check if current process is the main process."""
    return get_rank() == 0


def init_distributed_mode(args=None):
    """
    Initialize distributed training mode.

    Args:
        args: Arguments containing distributed training settings.
    """
    if args is None:
        # Auto-detect distributed settings from environment
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            gpu = int(os.environ.get("LOCAL_RANK", 0))
        elif "SLURM_PROCID" in os.environ:
            rank = int(os.environ["SLURM_PROCID"])
            gpu = rank % torch.cuda.device_count()
            world_size = int(os.environ.get("SLURM_NTASKS", 1))
        else:
            print("Not using distributed mode")
            return

        torch.cuda.set_device(gpu)
        dist_backend = "nccl"
        print(f"| distributed init (rank {rank}): env://", flush=True)

        dist.init_process_group(
            backend=dist_backend,
            init_method="env://",
            world_size=world_size,
            rank=rank,
        )
        dist.barrier()
        return

    if hasattr(args, "dist_url") and args.dist_url == "env://":
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            args.rank = int(os.environ["RANK"])
            args.world_size = int(os.environ["WORLD_SIZE"])
            args.gpu = int(os.environ.get("LOCAL_RANK", 0))
        elif "SLURM_PROCID" in os.environ:
            args.rank = int(os.environ["SLURM_PROCID"])
            args.gpu = args.rank % torch.cuda.device_count()
        else:
            print("Not using distributed mode")
            args.distributed = False
            return

        args.distributed = True

        torch.cuda.set_device(args.gpu)
        args.dist_backend = "nccl"
        print(
            f"| distributed init (rank {args.rank}): {args.dist_url}", flush=True
        )
        dist.init_process_group(
            backend=args.dist_backend,
            init_method=args.dist_url,
            world_size=args.world_size,
            rank=args.rank,
        )
        dist.barrier()


def setup_for_distributed(is_master):
    """
    Disable printing when not in master process.
    """
    import builtins as __builtin__

    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def all_gather(data):
    """
    Run all_gather on arbitrary picklable data.
    """
    world_size = get_world_size()
    if world_size == 1:
        return [data]

    # Serialize to tensor
    buffer = torch.ByteTensor(torch.ByteStorage.from_buffer(data))
    size = torch.LongTensor([buffer.numel()])

    # Gather sizes
    size_list = [torch.LongTensor([0]) for _ in range(world_size)]
    dist.all_gather(size_list, size)
    size_list = [int(size.item()) for size in size_list]
    max_size = max(size_list)

    # Pad tensors
    tensor = buffer.new_zeros(max_size)
    tensor[: buffer.numel()] = buffer

    tensor_list = [torch.ByteTensor(size=(max_size,)) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor)

    data_list = []
    for size, tensor in zip(size_list, tensor_list):
        data_list.append(tensor[:size].numpy().tobytes())

    return data_list


def concat_all_gather(tensor):
    """
    Gather tensors from all GPUs and concatenate.
    """
    if not is_dist_avail_and_initialized():
        return tensor

    tensors_gather = [
        torch.ones_like(tensor) for _ in range(get_world_size())
    ]
    dist.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


@torch.no_grad()
def reduce_across_processes(val):
    """
    Reduce a value across all processes.
    """
    if not is_dist_avail_and_initialized():
        return val

    t = torch.tensor(val, device="cuda")
    dist.barrier()
    dist.all_reduce(t)
    return t.item() / get_world_size()
