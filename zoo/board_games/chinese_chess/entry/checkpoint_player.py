"""Inference-only loading and batched play for Xiangqi checkpoints."""

import json
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np

from zoo.board_games.chinese_chess.config import load_config, sync_env_counts

CHECKPOINT_ALGORITHMS = ('muzero', 'unizero')


def _load_model_config(algorithm: str, path: Path, weights: Mapping, model) -> None:
    for directory in (path.parent, path.parent.parent):
        metadata = directory / 'xiangqi_model.json'
        if metadata.is_file():
            spec = json.loads(metadata.read_text(encoding='utf-8'))
            if spec['algorithm'] != algorithm:
                raise ValueError(f'{path.name} was trained with {spec["algorithm"]}')
            model.update(spec['model'])
            return

    conv = weights.get('representation_network.conv.weight')
    if conv is not None:
        model.num_channels = int(conv.shape[0])
        blocks = {
            key.split('.')[2] for key in weights if key.startswith('representation_network.resblocks.')
        }
        model.num_res_blocks = len(blocks)
    reward_head = weights.get('dynamics_network.fc_reward_head.3.weight')
    if algorithm == 'muzero' and reward_head is not None and reward_head.shape[0] == 2:
        # The original Xiangqi preset used two bins for both heads.
        model.reward_support_range = model.value_support_range = (-1.0, 1.0, 1.0)


class CheckpointPlayer:
    """Manage a single evaluation policy with an independent context per game slot."""

    def __init__(
        self,
        algorithm: str,
        checkpoint: Path,
        *,
        simulations: Optional[int] = None,
        device: str = 'cpu',
        slots: int = 1,
        num_res_blocks: Optional[int] = None,
        num_channels: Optional[int] = None,
    ) -> None:
        import torch
        from ding.config import compile_config
        from ding.policy import create_policy

        if algorithm not in CHECKPOINT_ALGORITHMS:
            raise ValueError(f'unsupported Xiangqi checkpoint algorithm: {algorithm!r}')
        if slots < 1 or (simulations is not None and simulations < 1):
            raise ValueError('slots and simulations must be positive')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('the selected CUDA device is unavailable')

        checkpoint = Path(checkpoint).resolve()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        weights = state['model'] if 'model' in state else state
        config, create_config = load_config(algorithm)
        _load_model_config(algorithm, checkpoint, weights, config.policy.model)
        if num_res_blocks is not None:
            config.policy.model.num_res_blocks = num_res_blocks
        if num_channels is not None:
            config.policy.model.num_channels = num_channels
        config.env.collector_env_num = 1
        config.env.evaluator_env_num = slots
        config.policy.device = str(self.device)
        config.policy.cuda = self.device.type == 'cuda'
        if algorithm == 'unizero':
            config.policy.model.world_model_cfg.device = str(self.device)
            if simulations is not None:
                config.policy.eval_num_simulations = simulations
        elif simulations is not None:
            config.policy.num_simulations = simulations
        sync_env_counts(config)
        config = compile_config(config, auto=True, create_cfg=create_config, save_cfg=False)
        policy = create_policy(config.policy, enable_field=['eval'])
        self._policy = policy.eval_mode
        self._policy.load_state_dict({'model': weights})
        self._torch = torch

    def reset(self, slot: int) -> None:
        self._policy.reset([slot])

    def actions(self, observations: Mapping[int, dict]) -> Dict[int, int]:
        slots = list(observations)
        if not slots:
            return {}
        observations = list(observations.values())
        boards = np.stack([obs['observation'] for obs in observations])
        masks = [obs['action_mask'] for obs in observations]
        steps = [int(obs['timestep']) // (2 if obs['to_play'] != -1 else 1) for obs in observations]
        data = self._torch.as_tensor(boards, device=self.device)
        results = self._policy.forward(data, masks, [-1] * len(slots), ready_env_id=slots, timestep=steps)
        return {slot: int(results[slot]['action']) for slot in slots}
