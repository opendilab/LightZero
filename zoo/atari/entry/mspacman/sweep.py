"""Prepare Atari baseline and history comparisons or read their status."""
import argparse
import json
import os
import subprocess
from pathlib import Path

from zoo.atari.config.atari_muzero_segment_config import build_config as muzero_config
from zoo.atari.config.atari_unizero_segment_config import build_config

ARMS = {'control': (False, 5), 'history': (True, 5), 'td30': (False, 30), 'history_td30': (True, 30)}
ADDITIONAL_ARMS = ('muzero_mspacman', 'pong_control', 'pong_history')
LONG_RUN_ARMS = ('mspacman_history_local', 'qbert_history')


def write_once(path, value):
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise ValueError(f'Existing configuration differs at {path}')
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def unizero_recipe(env_id, seed, aligned, td_steps):
    cfg, create, _ = build_config(env_id, seed)
    cfg.env.update(collector_episode_life=True, collector_reward_scale=.1, clip_rewards=False,
                   evaluator_env_num=6, n_evaluator_episode=6)
    cfg.policy.update(evaluator_env_num=6, td_steps=td_steps, learner_replay_context=True,
                      learner_transition_context=aligned, restore_collect_history=True, bootstrap_value_context=True,
                      replay_boundary_targets=True, eval_mcts_deterministic=True, log_metric=True, tb_log_all=False,
                      use_wandb=False, ignore_checkpoint_save_errors=False, periodic_ckpt_keep_last=2,
                      reward_label_smoothing_eps=None, value_label_smoothing_eps=None, use_continuous_label_smoothing=True)
    cfg.policy.model.world_model_cfg.update(open_loop_diagnostic_freq=1000, open_loop_diagnostic_batch_size=16)
    cfg.policy.tb_metric_filter = {k: True for k in (
        'loss/total', 'loss/policy', 'loss/value', 'loss/reward', 'simulation/depth_mean', 'reanalyze/count',
        'cache/root_hit_rate', 'eval/mean_return', 'analysis/open_loop_exposure_ratio')}
    return cfg, create


def prepare(root, seed, arms, smoke=False):
    source = Path(__file__).resolve().parents[4]
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    for arm in arms:
        pong = arm in ('pong_control', 'pong_history')
        job = root / ('validation' if smoke else 'runs') / arm
        job.mkdir(parents=True, exist_ok=True)
        if arm == 'muzero_mspacman':
            cfg, create, _ = muzero_config('ALE/MsPacman-v5', seed, max_env_step_override=10_000_000,
                                           save_ckpt_after_iter_override=50000, periodic_ckpt_keep_last_override=2)
            cfg.policy.update(use_wandb=False, ignore_checkpoint_save_errors=False)
        elif arm in LONG_RUN_ARMS:
            env_id = 'ALE/Qbert-v5' if arm == 'qbert_history' else 'ALE/MsPacman-v5'
            cfg, create = unizero_recipe(env_id, seed, True, 5)
            if arm == 'mspacman_history_local':
                cfg.policy.scalar_label_smoothing_mode = 'local'
        elif pong:
            cfg, create = unizero_recipe('ALE/Pong-v5', seed, arm == 'pong_history', 5)
        else:
            cfg, create = unizero_recipe('ALE/MsPacman-v5', seed, *ARMS[arm])
        budget = 400_000 if pong else 10_000_000
        if smoke:
            cfg.env.update(evaluator_env_num=1, n_evaluator_episode=1, eval_max_episode_steps=16)
            cfg.policy.update(evaluator_env_num=1, collect_num_simulations=2, eval_num_simulations=2,
                              train_start_after_envsteps=0, update_per_collect=1,
                              num_segments=8, game_segment_length=32)
            if create.policy.type == 'unizero':
                cfg.policy.model.world_model_cfg.game_segment_length = 32
            else:
                cfg.policy.num_simulations = 2
            budget = 1024
        cfg.exp_name = str(job)
        write_once(job / 'recipe.json', dict(main=cfg, create=create))
        spec = dict(kind=arm, seed=seed, evaluation_seed=0, budget=budget, revision=revision,
                   initial_checkpoint=None, warmup_transitions=256 if smoke else 10000, save_updates=1000, headroom_gib=8,
                   memory_cap_gib=32, minimum_free_mib=36 * 1024, eval_interval=20000 if pong else 100000, pressure_timeout=600,
                   gpu_lock_dir=str(root.parent / 'gpu_locks'), allow_score_stop=pong)
        if arm in ADDITIONAL_ARMS:
            spec.update(idle_gpu_only=True, heldout=False)
        if arm in LONG_RUN_ARMS:
            spec.update(idle_gpu_only=True, env_id=cfg.env.env_id)
        write_once(job / 'job.json', spec)
        link = job / 'source'
        if not link.exists():
            link.symlink_to(os.path.relpath(source, job))
        if link.resolve() != source:
            raise ValueError(f'Existing source differs at {link}')


def status(root):
    result = {}
    for job in sorted((root / 'runs').glob('*')):
        def read(path):
            return json.loads(path.read_text()) if path.is_file() else {}
        control = read(job / 'controller.json')
        attempt = Path(control['attempt']) if control.get('attempt') else None
        state = read(attempt / 'status.json') if attempt else {}
        timeline = []
        for trial in sorted((job / 'attempts').glob('attempt_*')):
            resume = read(trial / 'manifest.json').get('resume_counters')
            if resume:
                cutoff = (resume['last_step'], resume['last_iter'])
                timeline = [row for row in timeline if (row['envstep'], row['train_iter']) <= cutoff]
            path = trial / 'evaluations.jsonl'
            for line in path.read_text().splitlines() if path.exists() else ():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A concurrent writer may still be appending the last line.
                if not resume or row['envstep'] > resume['last_step']:
                    timeline.append(row)
        result[job.name] = dict(state=control.get('state', 'prepared'), gpu=control.get('gpu', {}).get('index'),
            revision=read(job / 'job.json').get('revision'), envstep=state.get('envstep', 0),
            train_iter=state.get('train_iter', 0), attempt=attempt.name if attempt else None,
            updated_at=state.get('updated_at', control.get('updated_at')),
            checkpoint=read(job / 'latest_checkpoint.json'), evaluations=timeline,
            failure=read(attempt / 'failure.json') if attempt else None, heldout=read(job / 'heldout/result.json'))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'status'))
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--arms', nargs='+', choices=[*ARMS, *ADDITIONAL_ARMS, *LONG_RUN_ARMS], default=list(ARMS))
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.action == 'status':
        print(json.dumps(status(args.root.resolve())))
    else:
        prepare(args.root.resolve(), args.seed, args.arms, args.smoke)
