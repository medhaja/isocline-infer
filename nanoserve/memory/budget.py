
import torch

from dataclasses import dataclass


@dataclass
class CacheBudget:

    free_memory_bytes: int
    safety_reserve_bytes: int
    usable_cache_bytes: int
    bytes_per_token: int
    max_capacity: int


def estimate_cache_capacity(
    model,
    batch_size=1,
    safety_reserve_mib=1024,
    cache_memory_fraction=0.8
):

    if batch_size <= 0:
        raise ValueError("Invalid batch size")

    if safety_reserve_mib < 0:
        raise ValueError("Invalid safety reserve")

    if not 0 < cache_memory_fraction <= 1:
        raise ValueError("Invalid memory fraction")

    param = next(model.parameters())

    config = model.config

    free_memory, _ = torch.cuda.mem_get_info(
        param.device
    )

    safety_reserve = (
        safety_reserve_mib * 1024**2
    )

    usable_memory = max(

        0,

        int(
            (free_memory - safety_reserve)
            * cache_memory_fraction
        )
    )

    bytes_per_token = (

        2

        * config.num_hidden_layers

        * batch_size

        * config.num_key_value_heads

        * config.head_dim

        * param.element_size()
    )

    capacity = usable_memory // bytes_per_token

    capacity = min(

        capacity,

        config.max_position_embeddings
    )

    return CacheBudget(

        free_memory_bytes=free_memory,

        safety_reserve_bytes=safety_reserve,

        usable_cache_bytes=usable_memory,

        bytes_per_token=bytes_per_token,

        max_capacity=capacity
    )
