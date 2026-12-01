"""Optional env-step evaluation and in-process milestones for segment experiments.

Pausing leaves the collector, replay buffer, optimizer and RNGs alive. A checkpoint-only
restart is deliberately not presented as equivalent to uninterrupted training.
"""

import json
import math
import os
import resource
import time
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


class SegmentExperiment:
    def __init__(self, run_dir, eval_env_steps, max_env_steps, milestone_env_steps=None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.eval_env_steps = int(eval_env_steps)
        self.max_env_steps = int(max_env_steps)
        self.milestone_env_steps = milestone_env_steps
        if self.eval_env_steps <= 0 or self.max_env_steps <= 0:
            raise ValueError('Evaluation interval and training budget must be positive')
        if milestone_env_steps is not None and not 0 < milestone_env_steps < max_env_steps:
            raise ValueError('Milestone must be strictly inside the training budget')
        self.last_eval_envstep = None
        self.next_eval_envstep = 0
        self.milestone_released = False
        self.started_at = time.time()
        self.latest_metrics = {}
        self.latest_eval = None
        self.stop_reason = None

    def should_evaluate(self, envstep):
        return self.last_eval_envstep != envstep and envstep >= self.next_eval_envstep

    def record_update(self, log_vars):
        metrics = log_vars[0] if isinstance(log_vars, list) else log_vars
        if not metrics:
            return
        keep = ('loss/', 'value_calibration/', 'grad/', 'schedule/', 'analysis/open_loop', 'open_loop_',
                'analysis/rolling_', 'analysis/teacher_forced_',
                'replay/', 'simulation/', 'segment/', 'reanalyze/', 'stability/', 'norm/x_token/')
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                if (key.startswith('loss/') or key in ('weighted_total_loss', 'total_loss', 'total_grad_norm_before_clip_wm')) and not math.isfinite(value):
                    raise FloatingPointError(f'Nonfinite learner metric {key}={value}')
                if math.isfinite(value) and (key.startswith(keep) or key in (
                    'weighted_total_loss', 'total_loss', 'obs_loss', 'reward_loss', 'value_loss',
                    'policy_loss', 'cur_lr_world_model', 'total_grad_norm_before_clip_wm',
                )):
                    self.latest_metrics[key] = value

    def progress(self, learner, collector, replay_buffer, state='running', **extra):
        policy_mode = getattr(learner, 'policy', None)
        getter = getattr(policy_mode, 'get_attribute', None)
        world_model = getattr(getter('model'), 'world_model', None) if getter is not None else None
        if world_model is not None:
            for label, hit_name, query_name in (
                    ('root', 'root_hit_cnt', 'root_total_query_cnt'),
                    ('search', 'hit_count', 'total_query_count')):
                hits = int(getattr(world_model, hit_name, 0))
                queries = int(getattr(world_model, query_name, 0))
                self.latest_metrics.update({f'cache/{label}_queries': queries,
                                            f'cache/{label}_misses': queries - hits,
                                            f'cache/{label}_hit_rate': hits / max(queries, 1)})
            self.latest_metrics['cache/exact_reset_samples'] = int(getattr(world_model, 'exact_kv_reset_samples', 0))
        value = dict(
            pid=os.getpid(), state=state, updated_at=time.time(), started_at=self.started_at,
            envstep=int(collector.envstep), train_iter=int(learner.train_iter),
            replay_transitions=int(replay_buffer.get_num_of_transitions()),
            last_eval=self.latest_eval, metrics=self.latest_metrics,
            max_env_steps=self.max_env_steps, milestone_env_steps=self.milestone_env_steps,
            stop_reason=self.stop_reason,
            peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )
        value.update(extra)
        atomic_json(self.run_dir / 'status.json', value)

    def evaluate(self, learner, collector, evaluator):
        stop, info = evaluator.eval(learner.save_checkpoint, learner.train_iter, collector.envstep)
        if not info or 'eval_episode_return' not in info:
            raise RuntimeError(f'Evaluator did not return episode returns: {info}')
        returns = [float(value) for value in info['eval_episode_return']]
        if not returns or not all(math.isfinite(value) for value in returns):
            raise FloatingPointError(f'Invalid evaluation returns: {returns}')
        self.latest_eval = dict(
            envstep=int(collector.envstep), train_iter=int(learner.train_iter),
            returns=returns, mean=sum(returns) / len(returns), timestamp=time.time(),
        )
        for key, convert in (('first_life_raw', float), ('later_lives_raw', float),
                             ('episode_decisions', int), ('time_limit_truncated', bool)):
            if key in info:
                self.latest_eval[key] = [convert(x) for x in info[key]]
        with (self.run_dir / 'evaluations.jsonl').open('a') as stream:
            stream.write(json.dumps(self.latest_eval, allow_nan=False) + '\n')
        self.last_eval_envstep = int(collector.envstep)
        self.next_eval_envstep = (int(collector.envstep) // self.eval_env_steps + 1) * self.eval_env_steps
        if stop:
            self.stop_reason = 'score_threshold'
        return bool(stop)

    def before_collect(self, learner, collector, evaluator, replay_buffer):
        if self.should_evaluate(collector.envstep):
            if self.evaluate(learner, collector, evaluator):
                return True
        if (self.milestone_env_steps is not None and not self.milestone_released
                and collector.envstep >= self.milestone_env_steps):
            if self.last_eval_envstep != collector.envstep:
                self.evaluate(learner, collector, evaluator)
            learner.save_checkpoint(f'milestone_{self.milestone_env_steps}.pth.tar')
            self.progress(learner, collector, replay_buffer, state='paused', paused_at=time.time())
            command_path = self.run_dir / 'milestone_command.json'
            while True:
                if command_path.exists():
                    command = json.loads(command_path.read_text())
                    if command.get('envstep') != int(collector.envstep):
                        raise ValueError('Milestone command belongs to a different training state')
                    if command.get('action') == 'continue':
                        self.milestone_released = True
                        break
                    if command.get('action') == 'stop':
                        self.stop_reason = 'screening_complete'
                        return True
                    raise ValueError(f'Invalid milestone command: {command}')
                time.sleep(10)
        self.progress(learner, collector, replay_buffer)
        return False

    def finish(self, learner, collector, evaluator, replay_buffer):
        if self.last_eval_envstep != collector.envstep:
            self.evaluate(learner, collector, evaluator)
        if self.stop_reason is None:
            self.stop_reason = 'env_step_budget'
        self.progress(learner, collector, replay_buffer, state='completed')
