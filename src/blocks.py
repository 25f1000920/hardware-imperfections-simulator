from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockLayout:
    block_length: int
    pilot_symbol: complex

    def block_index(self, n):
        return np.asarray(n) // self.block_length

    def position(self, n):
        return np.asarray(n) % self.block_length

    def is_pilot(self, n):
        return self.position(n) == 0

    def is_data(self, n):
        return self.position(n) != 0

    def pilot_indices(self, n):
        n = np.asarray(n)
        return n[self.is_pilot(n)]

    def pilot_of(self, n):
        return self.block_index(n) * self.block_length

    @property
    def data_fraction(self):
        return 1.0 - 1.0 / self.block_length


def make_layout(cfg):
    if cfg.block_length is None:
        return None
    return BlockLayout(int(cfg.block_length), complex(cfg.pilot_symbol))


def round_to_blocks(num_symbols, layout):
    if layout is None:
        return int(num_symbols)
    n = layout.block_length
    return int(-(-int(num_symbols) // n) * n)


def batch_length(batch_size, layout):
    if layout is None:
        return int(batch_size)
    n = layout.block_length
    return max(n, (int(batch_size) // n) * n)
