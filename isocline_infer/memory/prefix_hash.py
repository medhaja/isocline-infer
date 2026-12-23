import hashlib
import struct


class PrefixHasher:

    def __init__(
        self,
        block_size=16,
        namespace="qwen2.5-0.5b-fp16-v1"
    ):
        if block_size <= 0:
            raise ValueError("Invalid block size")

        self.block_size = block_size

        self.root_hash = hashlib.sha256(
            namespace.encode("utf-8")
        ).digest()

    def hash_block(self, parent_hash, tokens):

        if len(tokens) != self.block_size:
            raise ValueError("Expected a complete block")

        payload = struct.pack(
            f"<{self.block_size}I",
            *tokens
        )

        return hashlib.sha256(
            parent_hash + payload
        ).digest()

    def hash_prefix(self, token_ids, known=()):
        """Hash every complete block, reusing `known` leading block hashes."""

        hashes = list(known)

        parent = hashes[-1] if hashes else self.root_hash

        for start in range(
            len(hashes) * self.block_size,
            len(token_ids) - self.block_size + 1,
            self.block_size
        ):

            block = token_ids[
                start:start + self.block_size
            ]

            parent = self.hash_block(
                parent, block
            )

            hashes.append(parent)

        return hashes