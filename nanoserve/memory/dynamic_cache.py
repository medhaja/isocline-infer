
import torch

from dataclasses import dataclass


@dataclass
class LayerKVCache:

    key: torch.Tensor
    value: torch.Tensor

    @property
    def seq_len(self):
        return self.key.shape[-2]

    @property
    def memory_bytes(self):

        return (
            self.key.numel()
            * self.key.element_size()
            +
            self.value.numel()
            * self.value.element_size()
        )

    def append(self, key, value):

        if key.shape != value.shape:
            raise ValueError("K/V shape mismatch")

        return LayerKVCache(

            key=torch.cat(
                [self.key, key],
                dim=-2
            ),

            value=torch.cat(
                [self.value, value],
                dim=-2
            )
        )


@dataclass
class DynamicKVCache:

    layers: list[LayerKVCache]

    @property
    def seq_len(self):

        if not self.layers:
            return 0

        return self.layers[0].seq_len

    @property
    def memory_bytes(self):

        return sum(
            layer.memory_bytes
            for layer in self.layers
        )

    @property
    def memory_mib(self):

        return self.memory_bytes / 1024**2
