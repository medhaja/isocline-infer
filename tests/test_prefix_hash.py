import pytest

from isocline_infer.memory.prefix_hash import PrefixHasher


def test_deterministic_hash():

    a = PrefixHasher(block_size=4)
    b = PrefixHasher(block_size=4)

    tokens = list(range(12))

    assert a.hash_prefix(tokens) == b.hash_prefix(tokens)


def test_common_prefix():

    hasher = PrefixHasher(block_size=4)

    a = hasher.hash_prefix([1, 2, 3, 4, 5, 6, 7, 8])
    b = hasher.hash_prefix([1, 2, 3, 4, 9, 9, 9, 9])

    assert a[0] == b[0]
    assert a[1] != b[1]


def test_parent_hash_dependency():

    hasher = PrefixHasher(block_size=4)

    a = hasher.hash_prefix([1, 1, 1, 1, 5, 6, 7, 8])
    b = hasher.hash_prefix([2, 2, 2, 2, 5, 6, 7, 8])

    assert a[0] != b[0]
    assert a[1] != b[1]


def test_partial_block_ignored():

    hasher = PrefixHasher(block_size=4)

    assert len(hasher.hash_prefix(list(range(11)))) == 2


def test_namespace_isolation():

    a = PrefixHasher(4, namespace="model-a")
    b = PrefixHasher(4, namespace="model-b")

    assert a.hash_prefix([1, 2, 3, 4]) != b.hash_prefix(
        [1, 2, 3, 4]
    )


def test_invalid_block_size():

    with pytest.raises(ValueError):
        PrefixHasher(block_size=0)