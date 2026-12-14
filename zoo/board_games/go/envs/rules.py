"""Size-scoped access to PettingZoo's Minigo rules."""

from contextlib import contextmanager
from functools import lru_cache, wraps
from threading import RLock

import numpy as np
from pettingzoo.classic.go import go_base as go

_FIELDS = ('N', 'ALL_COORDS', 'EMPTY_BOARD', 'NEIGHBORS', 'DIAGONALS')
_lock = RLock()


@lru_cache(maxsize=8)
def _geometry(size):
    coordinates = [(row, col) for row in range(size) for col in range(size)]

    def connections(offsets):
        return {
            (row, col): [
                (row + dy, col + dx) for dy, dx in offsets
                if 0 <= row + dy < size and 0 <= col + dx < size
            ]
            for row, col in coordinates
        }

    neighbors = connections(((1, 0), (-1, 0), (0, 1), (0, -1)))
    diagonals = connections(((1, 1), (1, -1), (-1, 1), (-1, -1)))
    return dict(zip(_FIELDS, (size, coordinates, np.zeros((size, size), dtype=np.int8), neighbors, diagonals)))


@contextmanager
def board_size(size):
    # Minigo consults module geometry while generating moves, updating
    # liberties, and scoring. Scope it to a single operation.
    with _lock:
        if go.N == size:
            yield
            return
        namespace = vars(go)
        previous = {field: namespace[field] for field in _FIELDS}
        namespace.update(_geometry(size))
        try:
            yield
        finally:
            namespace.update(previous)


def with_board_size(method):
    @wraps(method)
    def run(env, *args, **kwargs):
        with board_size(env._N):
            return method(env, *args, **kwargs)
    return run
