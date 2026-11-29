import numpy as np
import pytest

from vcrvq.channel import gilbert_loss_mask, iid_loss_mask
from vcrvq.entropy import HuffmanTable
from vcrvq.transport import allocate_parity, rs_encode, rs_recover


def test_huffman_roundtrip_and_unseen_symbol_support() -> None:
    training = np.array([0, 0, 1, 1, 1])
    table = HuffmanTable.from_symbols(training, alphabet_size=4)
    symbols = np.array([3, 2, 1, 0, 3, 3], dtype=np.int32)
    encoded = table.encode(symbols)
    assert np.array_equal(table.decode(encoded, len(symbols)), symbols)
    assert HuffmanTable.deserialize(table.serialize()) == table


def test_huffman_truncation_rejected() -> None:
    table = HuffmanTable.from_symbols(np.array([0, 1, 1]), 2)
    payload = table.encode(np.array([0, 1, 0, 1] * 5))
    with pytest.raises(ValueError):
        table.decode(payload[:-1], 20)


def test_equal_budget_largest_remainder() -> None:
    counts = [5, 4, 3, 2]
    equal = allocate_parity(counts, 5, [1, 1, 1, 1])
    unequal = allocate_parity(counts, 5, [8, 4, 2, 1])
    assert sum(equal) == sum(unequal) == 5
    assert unequal[0] > unequal[-1]


def test_rs_recovers_up_to_parity_and_rejects_excess() -> None:
    source = [b"alpha", b"beta!!", b"gamma"]
    encoded, lengths = rs_encode(source, parity_shards=2)
    received = encoded.copy()
    received[0] = None
    received[4] = None
    assert rs_recover(received, 3, lengths) == source
    received[1] = None
    with pytest.raises(ValueError):
        rs_recover(received, 3, lengths)


def test_channels_are_deterministic_and_stationary() -> None:
    assert np.array_equal(iid_loss_mask(100, 0.03, 7), iid_loss_mask(100, 0.03, 7))
    mask = gilbert_loss_mask(200_000, 0.03, 5, 9)
    assert abs(mask.mean() - 0.03) < 0.003
    assert np.array_equal(mask, gilbert_loss_mask(200_000, 0.03, 5, 9))
