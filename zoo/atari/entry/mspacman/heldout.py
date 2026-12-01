"""Evaluate a completed run's last safe checkpoint on preassigned unseen ALE seeds."""
import argparse
import hashlib
import json
import math
import os
from functools import partial
from pathlib import Path
import runpy
from statistics import mean

import torch
from ding.envs import create_env_manager
from ding.utils import set_pkg_seed
from easydict import EasyDict
from zoo.atari.entry.mspacman.segment_experiment import atomic_json
from lzero.model.unizero_model import UniZeroModel
from lzero.policy import DiscreteSupport, InverseScalarTransform
from lzero.policy.unizero import UniZeroPolicy
from lzero.worker import MuZeroEvaluator
from zoo.atari.envs.atari_lightzero_env import AtariEnvLightZero


class SeededAtari(AtariEnvLightZero):
    def step(self, action):
        step = super().step(action)
        if step.done:
            step.info.setdefault('episode_info', {})['heldout_seed'] = self._seed
        return step


def evaluate(job, device):
    ctrl = json.loads((job / 'controller.json').read_text())
    spec = json.loads((job / 'job.json').read_text())
    attempt = Path(ctrl['attempt'])
    status = json.loads((attempt / 'status.json').read_text())
    latest = json.loads((job / 'latest_checkpoint.json').read_text())
    if ctrl['state'] != 'completed' or status['envstep'] < spec['budget']:
        raise ValueError('Final evaluation requires a completed training budget.')
    if not status['last_eval'] or status['last_eval']['envstep'] != status['envstep']:
        raise ValueError('Final training evaluation has not been recorded.')
    cfg = EasyDict(runpy.run_path(str(attempt / 'total_config.py'))['exp_config'])
    assert cfg.env.env_id == spec.get('env_id', 'ALE/MsPacman-v5')
    smoke = job.parent.name == 'validation'
    if not smoke:
        assert spec['budget'] == 10_000_000 and len(status['last_eval']['returns']) == 6
    cfg.policy.update(device=device, cuda=device == 'cuda')
    cfg.policy.model.world_model_cfg.device = device
    torch.set_num_threads(2 if device == 'cpu' else 1)
    checkpoint = Path(latest['path'])
    with checkpoint.open('rb') as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b''):
            hasher.update(chunk)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert (state['last_step'], state['last_iter']) == (status['envstep'], status['train_iter'])
    assert state['optimizer_world_model']['state'] and state['target_model']
    model = UniZeroModel(**cfg.policy.model).to(device).eval()
    model.load_state_dict(state['model'], strict=True)
    del state
    policy = UniZeroPolicy(cfg.policy, model=model, enable_field=['collect', 'eval'])
    policy.pad_token_id = -1
    policy.value_inverse_scalar_transform_handle = InverseScalarTransform(
        DiscreteSupport(*cfg.policy.model.value_support_range, device), cfg.policy.model.categorical_distribution)
    policy.recompute_pos_emb_diff_and_clear_cache()
    results = []
    width = cfg.env.evaluator_env_num
    total = width if smoke else 30
    seeds = list(range(12_260_001, 12_260_001 + total))
    output = job / 'heldout'
    output.mkdir(exist_ok=True)
    for lo in range(0, total, width):
        group = seeds[lo:lo + width]
        set_pkg_seed(group[0], use_cuda=device == 'cuda')
        env_cfg = EasyDict(cfg.env)
        env_cfg.evaluator_env_num = len(group)
        envs = AtariEnvLightZero.create_evaluator_env_cfg(env_cfg)
        assert all(not env.episode_life and not env.clip_rewards for env in envs)
        cfg.env.manager.episode_num = 1
        manager = create_env_manager(cfg.env.manager, [partial(SeededAtari, env) for env in envs])
        manager.seed(group.copy(), dynamic_seed=False)
        evaluator = MuZeroEvaluator(n_evaluator_episode=len(group), env=manager, policy=policy.eval_mode,
                                    exp_name=os.path.relpath(output), policy_config=cfg.policy)
        try:
            _, info = evaluator.eval(None, status['train_iter'], status['envstep'])
            assert sorted(info['heldout_seed']) == group
            for seed, score, first, later in zip(info['heldout_seed'], info['eval_episode_return'],
                                                  info['first_life_raw'], info['later_lives_raw']):
                assert math.isclose(float(score), float(first + later), abs_tol=1e-5)
                results.append(dict(seed=int(seed), raw=float(score), first_life_raw=float(first), later_lives_raw=float(later)))
        finally:
            evaluator.close()
    assert sorted(r['seed'] for r in results) == seeds
    atomic_json(output / 'result.json', dict(checkpoint=str(checkpoint), sha256=hasher.hexdigest(), device=device,
                envstep=status['envstep'], train_iter=status['train_iter'], episodes=results,
                mean=mean(r['raw'] for r in results)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = p.parse_args()
    try:
        evaluate(args.job.resolve(), args.device)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(75)
