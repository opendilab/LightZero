"""Time UniZero searches and evaluate a saved checkpoint on seeded ALE games."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import torch
from ding.utils import set_pkg_seed
from easydict import EasyDict

from lzero.model.unizero_model import UniZeroModel
from lzero.policy.unizero import UniZeroPolicy
from zoo.atari.envs.atari_lightzero_env import AtariEnvLightZero


def benchmark(config, checkpoint, width, seed, max_batches=None, simulations=None, warmup=4, *,
              leaf_width=1, replay=None, record_actions=False, device=None):
    if warmup < 0 or (max_batches is not None and max_batches <= warmup):
        raise ValueError('The batch limit must leave at least one timed batch after warm-up')
    if simulations is not None and simulations < 1:
        raise ValueError('The visit budget must be positive')

    cfg = EasyDict(runpy.run_path(str(config))['exp_config'])
    if replay is not None and (replay['env_id'], replay['seed'], replay['max_batches']) != (
            cfg.env.env_id, seed, max_batches):
        raise ValueError('Use the action trace from the same environment, seed and batch limit')

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    cuda = device.type == 'cuda'
    torch.set_num_threads(1)
    set_pkg_seed(seed, use_cuda=cuda)
    policy_cfg = cfg.policy
    policy_cfg.update(cuda=cuda, device=str(device), mcts_sibling_batch_size=width, mcts_leaf_batch_size=leaf_width)
    policy_cfg.model.world_model_cfg.device = str(device)
    if simulations is not None:
        policy_cfg.eval_num_simulations = simulations
    model = UniZeroModel(**policy_cfg.model).to(device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('model', state))
    counters_at_save = {name: state.get(name) for name in ('last_step', 'last_iter')}
    del state
    policy = UniZeroPolicy(policy_cfg, model=model, enable_field=['eval'])

    search = policy._mcts_eval.search
    samples = []
    counters = Counter()
    root_visits = []

    def measure(roots, *args, **kwargs):
        if cuda:
            torch.cuda.synchronize(device)
        start = perf_counter()
        result = search(roots, *args, **kwargs)
        if cuda:
            torch.cuda.synchronize(device)
        samples.append((roots.num, perf_counter() - start))
        visits = roots.get_distributions()
        if len(samples) > warmup:
            counters.update(getattr(policy._mcts_eval, 'last_search_batch_stats', {}))
            if record_actions or replay is not None:
                root_visits.extend(visits)
        if any(sum(counts) != policy_cfg.eval_num_simulations for counts in visits):
            raise RuntimeError('Search did not commit its configured visit budget')
        return result

    policy._mcts_eval.search = measure
    envs = [AtariEnvLightZero(env) for env in AtariEnvLightZero.create_evaluator_env_cfg(cfg.env)]
    obs = {}
    scores = [0.] * len(envs)
    steps = [0] * len(envs)
    truncated = [None] * len(envs)
    action_hashes = [hashlib.sha256() for _ in envs]
    action_trace = [[] for _ in envs] if record_actions else None
    replay_trace = replay['action_trace'] if replay is not None else None
    try:
        if replay_trace is not None and len(replay_trace) != len(envs):
            raise ValueError('Action trace has a different number of environments')
        for i, env in enumerate(envs):
            env.seed(seed + i, dynamic_seed=False)
            obs[i] = env.reset()
        while obs and (max_batches is None or len(samples) < max_batches):
            ids = sorted(obs)
            data = np.ascontiguousarray(np.stack([obs[i]['observation'] for i in ids]))
            outputs = policy.eval_mode.forward(
                torch.as_tensor(data, dtype=torch.float32, device=device),
                [obs[i]['action_mask'] for i in ids], [int(obs[i]['to_play']) for i in ids],
                ready_env_id=ids, timestep=[int(obs[i]['timestep']) for i in ids])
            for i in ids:
                action = int(outputs[i]['action'])
                if replay_trace is not None:
                    if steps[i] >= len(replay_trace[i]):
                        raise ValueError(f'Action trace ended before environment {i} reached the batch limit')
                    action = int(replay_trace[i][steps[i]])
                    if not 0 <= action < len(obs[i]['action_mask']) or not obs[i]['action_mask'][action]:
                        raise ValueError(f'Illegal action in the trace for environment {i}, step {steps[i]}')
                    # The next root observes the action applied to ALE.
                    policy.last_batch_action_eval[i] = action
                if action_trace is not None:
                    action_trace[i].append(action)
                action_hashes[i].update(bytes([action]))
                transition = envs[i].step(action)
                steps[i] += 1
                scores[i] += float(transition.info['raw_reward'])
                policy.eval_mode.reset(env_id=i, current_steps=steps[i], reset_init_data=False)
                if transition.done:
                    truncated[i] = bool(transition.info.get('TimeLimit.truncated', False))
                    del obs[i]
                    policy.eval_mode.reset([i])
                else:
                    obs[i] = transition.obs
    finally:
        for env in envs:
            env.close()

    timed = samples[warmup:]
    if not timed:
        raise ValueError('Timing requires at least one batch after warm-up')
    seconds = sum(t for _, t in timed)
    decisions = sum(n for n, _ in timed)
    report = dict(checkpoint=counters_at_save, torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda if cuda else None,
                gpu=torch.cuda.get_device_name(device) if cuda else None,
                env_id=cfg.env.env_id, seed=seed, width=width, leaf_width=leaf_width,
                max_batches=max_batches, simulations=policy_cfg.eval_num_simulations,
                warmup_batches=warmup,
                batches=len(timed), decisions=decisions, tree_seconds=seconds, decisions_per_second=decisions / seconds,
                batch_median_ms=float(np.median([t for _, t in timed])) * 1000, counters=dict(counters),
                episodes=[dict(seed=seed + i, decisions=steps[i], complete=i not in obs, time_limit_truncated=truncated[i],
                               return_raw=scores[i] if i not in obs else None, actions_sha256=digest.hexdigest())
                          for i, digest in enumerate(action_hashes)])
    if action_trace is not None:
        report['action_trace'] = action_trace
    if replay is not None and report['episodes'] != replay['episodes']:
        raise RuntimeError('ALE replay did not reproduce the recorded trajectory')
    if action_trace is not None or replay is not None:
        report['root_visits'] = root_visits
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Compiled total_config.py from the training run')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--width', type=int, default=1, help='Sibling prefetch width')
    parser.add_argument('--leaf-width', type=int, default=1, help='Concurrent leaf width')
    parser.add_argument('--seed', type=int, default=733001)
    parser.add_argument('--device', choices=('cpu', 'cuda'), help='Defaults to CUDA when available')
    parser.add_argument('--simulations', type=int, help='Override the evaluation visit budget for timing')
    parser.add_argument('--max-batches', type=int, help='Omit to evaluate complete games')
    parser.add_argument('--warmup', type=int, default=4, help='Initial batches excluded from timing')
    parser.add_argument('--output', type=Path)
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument('--record-actions', action='store_true', help='Include applied ALE actions in the report')
    trace.add_argument('--replay-actions', type=Path, help='Use ALE actions recorded by a previous report')
    args = parser.parse_args()
    replay = json.loads(args.replay_actions.read_text(encoding='utf-8')) if args.replay_actions else None
    result = benchmark(args.config, args.checkpoint, args.width, args.seed, args.max_batches, args.simulations,
                       args.warmup, leaf_width=args.leaf_width, replay=replay,
                       record_actions=args.record_actions, device=args.device)
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + '\n', encoding='utf-8')
    else:
        print(report)


if __name__ == '__main__':
    main()
