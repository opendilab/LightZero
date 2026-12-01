"""Durable state and memory admission primitives for isolated Atari runs."""
import os
from pathlib import Path
import time

import torch


class GPUResourcePressure(RuntimeError):
    """Retry on another GPU from the last fully completed update."""


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to('cpu', copy=True)
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def atomic_torch_save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(cpu_tree(state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_payload(policy_state, train_iter, envstep):
    return dict(policy_state, last_iter=int(train_iter), last_step=int(envstep),
                resilience=dict(counter_semantics='completed_updates', saved_at=time.time(),
                                replay_and_ale_restored=False))


def latest_checkpoint(directory, fallback, optimizer_key='optimizer_world_model'):
    for path in sorted(Path(directory).glob('safe_*.pth.tar'), reverse=True):
        try:
            state = torch.load(path, map_location='cpu', weights_only=False)
            required = {'model', 'target_model', optimizer_key, 'last_iter', 'last_step'}
            if required <= state.keys():
                return str(path)
        except Exception as error:
            # Checkpoint validation is intentionally a recovery boundary. Corrupt
            # files stay on disk for diagnosis; earlier durable files are tried.
            print(f'Ignoring unreadable checkpoint {path}: {error!r}', flush=True)
    return fallback


def wait_for_memory(read_available, required, *, sleep=time.sleep, poll_seconds=15,
                    timeout_seconds=600, on_wait=None):
    waited = 0
    while read_available() < required:
        if on_wait is not None:
            on_wait(waited)
        if waited >= timeout_seconds:
            raise GPUResourcePressure(f'Insufficient GPU headroom for {waited}s')
        sleep(poll_seconds)
        waited += poll_seconds


def chunked_encode(encode, observations, chunk_sequences=16):
    if observations.ndim != 5 or observations.shape[0] <= chunk_sequences:
        return encode(observations)
    return torch.cat([encode(part) for part in observations.split(chunk_sequences, dim=0)], dim=0)
