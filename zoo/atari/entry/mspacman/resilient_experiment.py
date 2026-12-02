"""Operational safeguards; model objectives and optimizer update size stay unchanged."""
import json
import os
from pathlib import Path
import time

import torch

from zoo.atari.entry.mspacman.resilient_core import (
    atomic_torch_save, checkpoint_payload, chunked_encode, wait_for_memory,
)
from zoo.atari.entry.mspacman.segment_experiment import SegmentExperiment, atomic_json


def install_policy_guards(policy):
    tokenizer = policy._target_model.world_model.tokenizer
    if any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in tokenizer.modules()):
        raise ValueError('Chunked target encoding requires the configured per-sample normalization.')
    original = tokenizer.encode_to_obs_embeddings
    tokenizer.encode_to_obs_embeddings = lambda x, task_id=0: chunked_encode(
        lambda part: original(part, task_id=task_id), x, 16)
    policy.recompute_pos_emb_diff_and_clear_cache()


class ResilientExperiment(SegmentExperiment):
    prepare_policy = staticmethod(install_policy_guards)
    evaluation_seed = 0

    def __init__(self, run_dir, job_dir, eval_interval, budget, *, save_updates=1000,
                 memory_headroom_gib=12, pressure_timeout=600, inject_oom_after=None):
        super().__init__(run_dir, eval_interval, budget)
        self.job_dir = Path(job_dir)
        self.checkpoint_dir = self.job_dir / 'checkpoints'
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.save_updates = save_updates
        self.headroom = memory_headroom_gib * 1024**3
        self.pressure_timeout = pressure_timeout
        self.inject_oom_after = inject_oom_after
        self.bound = False
        self.last_save_iter = -1
        self.last_save_time = 0

    def save(self, force=False):
        first_update = self.learner.train_iter > 0 and self.last_save_iter == 0
        if not force and not first_update and self.learner.train_iter - self.last_save_iter < self.save_updates and time.time() - self.last_save_time < 600:
            return
        path = self.checkpoint_dir / f'safe_{self.learner.train_iter:08d}_{self.collector.envstep:012d}.pth.tar'
        atomic_torch_save(path, checkpoint_payload(self.learner.policy.state_dict(), self.learner.train_iter, self.collector.envstep))
        atomic_json(self.job_dir / 'latest_checkpoint.json', dict(path=str(path), train_iter=self.learner.train_iter,
                     envstep=self.collector.envstep, saved_at=time.time(), attempt=str(self.run_dir)))
        self.last_save_iter = self.learner.train_iter
        self.last_save_time = time.time()
        # Three complete recovery checkpoints are retained; temporary files are never candidates.
        for stale in sorted(self.checkpoint_dir.glob('safe_*.pth.tar'))[:-3]:
            stale.unlink()

    def gate(self, phase):
        def available():
            free, _ = torch.cuda.mem_get_info()
            return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        def waiting(waited):
            torch.cuda.empty_cache()
            if waited == 0:
                self.save(force=True)  # Called only between complete operations.
            self.progress(self.learner, self.collector, self.buffer, state='waiting_for_gpu_memory',
                          waiting_phase=phase, waited_seconds=waited)
        wait_for_memory(available, self.headroom, timeout_seconds=self.pressure_timeout, on_wait=waiting)

    def bind(self, learner, collector, evaluator, replay_buffer):
        self.learner, self.collector, self.buffer = learner, collector, replay_buffer
        self.bound = True
        original_train = learner.train
        def train(*args, **kwargs):
            self.gate('learner')
            result = original_train(*args, **kwargs)
            self.save()
            marker = self.job_dir / 'injected_oom_once'
            if self.inject_oom_after is not None and learner.train_iter >= self.inject_oom_after and not marker.exists():
                marker.write_text('Explicit smoke-test fault; never enabled for production.\n')
                raise torch.cuda.OutOfMemoryError('Injected post-checkpoint OOM for recovery acceptance test')
            return result
        learner.train = train
        original_sample = replay_buffer.sample
        def sample(*args, **kwargs):
            self.gate('replay_sample')
            return original_sample(*args, **kwargs)
        replay_buffer.sample = sample
        def save_named(name=None):
            path = self.run_dir / 'ckpt' / (name or f'iteration_{learner.train_iter}.pth.tar')
            atomic_torch_save(path, checkpoint_payload(learner.policy.state_dict(), learner.train_iter, collector.envstep))
        learner.save_checkpoint = save_named
        self.save(force=True)

    def before_collect(self, learner, collector, evaluator, replay_buffer):
        if not self.bound:
            self.bind(learner, collector, evaluator, replay_buffer)
        self.gate('evaluate_or_collect')
        self.save()
        return super().before_collect(learner, collector, evaluator, replay_buffer)

    def record_update(self, logs):
        super().record_update(logs)
        if self.learner.train_iter % 100 == 0:
            self.progress(self.learner, self.collector, self.buffer)

    def finish(self, learner, collector, evaluator, replay_buffer):
        if not self.bound:
            self.bind(learner, collector, evaluator, replay_buffer)
        self.save(force=True)
        self.gate('final_evaluation')
        super().finish(learner, collector, evaluator, replay_buffer)
