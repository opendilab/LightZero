"""Go 9×9 and 19×19 for LightZero's MuZero and UniZero policies."""

import copy
from typing import List

import numpy as np
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY
from easydict import EasyDict
from gymnasium import spaces

from .bot import GoBot
from .rules import go, with_board_size

_GTP_COLUMNS = 'ABCDEFGHJKLMNOPQRST'


@ENV_REGISTRY.register('go_lightzero')
class GoLightZeroEnv(BaseEnv):
    config = dict(board_size=9, komi=7.5, battle_mode='self_play_mode', bot_difficulty='easy', max_episode_steps=None)

    @classmethod
    def default_config(cls):
        config = EasyDict(copy.deepcopy(cls.config))
        config.cfg_type = cls.__name__ + 'Dict'
        return config

    def __init__(self, cfg=None):
        self.cfg = self.default_config()
        if cfg is not None:
            self.cfg.update(cfg)
        self._N = int(self.cfg.board_size)
        if self._N not in (9, 19):
            raise ValueError('Go board_size must be 9 or 19')
        self.battle_mode = self.cfg.battle_mode
        if self.battle_mode not in ('self_play_mode', 'play_with_bot_mode', 'eval_mode'):
            raise ValueError(f'unsupported Go battle mode: {self.battle_mode!r}')
        self.pass_action = self._N ** 2
        self.max_episode_steps = 2 * self.pass_action if self.cfg.max_episode_steps is None else int(
            self.cfg.max_episode_steps
        )
        if self.max_episode_steps < 1:
            raise ValueError('max_episode_steps must be positive')
        self._rng = np.random.default_rng()
        self._bot = GoBot(self.cfg.bot_difficulty)
        self._action_space = spaces.Discrete(self.pass_action + 1)
        self._observation_space = spaces.Dict(
            observation=spaces.Box(0, 1, shape=(17, self._N, self._N), dtype=np.float32),
            action_mask=spaces.Box(0, 1, shape=(self._action_space.n,), dtype=np.int8),
        )
        self._reward_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        self.reset()

    @with_board_size
    def reset(self, start_player_index=0, init_state=None, katago_policy_init=False, katago_game_state=None):
        if start_player_index not in (0, 1):
            raise ValueError('Go player index must be 0 or 1')
        board = None
        if init_state is not None:
            board = np.array(init_state, dtype=np.int8, copy=True)
            if board.shape != (self._N, self._N) or not np.isin(board, (-1, 0, 1)).all():
                raise ValueError('initial Go board must match the configured size and contain valid stones')
        player = go.BLACK if start_player_index == 0 else go.WHITE
        self._position = go.Position(board=board, to_play=player, komi=float(self.cfg.komi))
        self._legal_mask = None
        self._done, self._winner = False, -1
        return self._observation()

    @with_board_size
    def _mask(self):
        if self._legal_mask is None:
            if self._done:
                self._legal_mask = np.zeros(self.pass_action + 1, dtype=np.int8)
            else:
                self._legal_mask = self._position.all_legal_moves().astype(np.int8, copy=False)
        return self._legal_mask

    @property
    def legal_actions(self):
        return np.flatnonzero(self._mask()).tolist()

    @property
    def current_player(self):
        return 1 if self._position.to_play == go.BLACK else 2

    def _observation(self):
        position = self._position
        boards = np.concatenate((
            position.board[None], position.board[None] - np.cumsum(position.board_deltas, axis=0),
        ))
        planes = np.zeros((17, self._N, self._N), dtype=np.float32)
        planes[:2 * len(boards):2] = boards == position.to_play
        planes[1:2 * len(boards):2] = boards == -position.to_play
        planes[-1].fill(self.current_player == 2)
        self_play = self.battle_mode == 'self_play_mode'
        return dict(
            observation=planes, action_mask=self._mask().copy(), board=position.board.copy(),
            current_player_index=self.current_player - 1, to_play=self.current_player if self_play else -1,
            timestep=np.int64(position.n if self_play else position.n // 2),
        )

    def action_to_string(self, action):
        if action == self.pass_action:
            return 'pass'
        row, col = divmod(action, self._N)
        return f'{_GTP_COLUMNS[col]}{self._N - row}'

    def board_matrix(self):
        return self._position.board[::-1]

    @with_board_size
    def bot_action(self):
        if self._done:
            raise ValueError('cannot choose a move after the game ends')
        return self._bot.choose_move(self._position, self.legal_actions, self._rng, self._N)

    def random_action(self):
        return int(self._rng.choice(self.legal_actions))

    def get_done_winner(self):
        return self._done, self._winner

    def _push(self, action):
        action = int(action)
        if not 0 <= action <= self.pass_action or not self._mask()[action]:
            raise ValueError(f'illegal Go action: {action}')
        move = None if action == self.pass_action else divmod(action, self._N)
        self._position.play_move(move, mutate=True)
        self._legal_mask = None
        self._done = self._position.is_game_over() or self._position.n >= self.max_episode_steps
        if self._done:
            result = self._position.result()
            self._winner = 1 if result > 0 else 2 if result < 0 else -1

    @with_board_size
    def step(self, action):
        player = self.current_player
        self._push(action)
        self_play = self.battle_mode == 'self_play_mode'
        if not self_play and not self._done:
            self._push(self.bot_action())
        reward = 0.0 if self._winner == -1 else 1.0 if self._winner == player else -1.0
        info = {}
        if self._done:
            info['eval_episode_return'] = reward if not self_play or player == 1 else -reward
        return BaseEnvTimestep(self._observation(), reward, self._done, info)

    @with_board_size
    def clone(self):
        env = copy.copy(self)
        env._position = copy.deepcopy(self._position)
        env._rng = copy.deepcopy(self._rng)
        return env

    def seed(self, seed, dynamic_seed=True):
        self._rng = np.random.default_rng(seed)

    @with_board_size
    def render(self):
        print(self._position.__str__(colors=False))

    @property
    def action_space(self):
        return self._action_space

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def reward_space(self):
        return self._reward_space

    @staticmethod
    def create_collector_env_cfg(cfg: dict) -> List[dict]:
        env_num = cfg.pop('collector_env_num')
        return [copy.deepcopy(cfg) for _ in range(env_num)]

    @staticmethod
    def create_evaluator_env_cfg(cfg: dict) -> List[dict]:
        env_num = cfg.pop('evaluator_env_num')
        cfg = EasyDict(copy.deepcopy(cfg))
        cfg.battle_mode = 'eval_mode'
        return [copy.deepcopy(cfg) for _ in range(env_num)]

    def close(self):
        pass

    def __repr__(self):
        return f'LightZero Go {self._N}×{self._N}'
