"""Standard chess for LightZero with the PettingZoo action encoding."""

import copy
from datetime import datetime
import logging
import os
from pathlib import Path
from typing import List

import chess
import numpy as np
from ding.envs.env.base_env import BaseEnvTimestep
from ding.utils.registry_factory import ENV_REGISTRY
from easydict import EasyDict
from gymnasium import spaces
from pettingzoo.classic.chess import chess_utils

from .bot import ChessBot
from .chess_env import ChessEnv

ACTION_SPACE_SIZE = 8 * 8 * 73
OBSERVATION_SHAPE = (20, 8, 8)


def _action_for_move(board: chess.Board, move: chess.Move) -> int:
    if board.turn == chess.BLACK:
        move = chess_utils.mirror_move(move)
    notation = move.uci()
    if notation not in chess_utils.moves_to_actions:
        chess_utils.make_move_mapping(notation)
    return chess_utils.moves_to_actions[notation]


@ENV_REGISTRY.register('chess_lightzero')
class ChessLightZeroEnv(ChessEnv):
    config = dict(
        battle_mode='self_play_mode',
        observation_layout='hwc',
        scale=True,
        bot_difficulty='easy',
        agent_vs_human=False,
        alphazero_mcts_ctree=False,
        prob_random_agent=0.0,
        prob_expert_agent=0.0,
        max_episode_steps=512,
        render_mode=None,
        replay_path=None,
    )

    @classmethod
    def default_config(cls):
        config = EasyDict(copy.deepcopy(cls.config))
        config.cfg_type = cls.__name__ + 'Dict'
        return config

    def __init__(self, cfg=None):
        self.cfg = self.default_config()
        if cfg is not None:
            self.cfg.update(cfg)
        self.board_size = 8
        self.players = [1, 2]
        self.battle_mode = self.cfg.battle_mode
        if self.battle_mode not in ('self_play_mode', 'play_with_bot_mode', 'eval_mode'):
            raise ValueError(f'unsupported chess battle mode: {self.battle_mode!r}')
        self.battle_mode_in_simulation_env = 'self_play_mode'
        self.agent_vs_human = self.cfg.agent_vs_human
        self.alphazero_mcts_ctree = self.cfg.alphazero_mcts_ctree
        self.scale = self.cfg.scale
        self.channel_last = self.cfg.get('channel_last', self.cfg.observation_layout == 'hwc')
        self.prob_random_agent = self.cfg.prob_random_agent
        self.prob_expert_agent = self.cfg.prob_expert_agent
        self.max_episode_steps = int(self.cfg.max_episode_steps)
        if self.max_episode_steps < 1:
            raise ValueError('max_episode_steps must be positive')
        if self.cfg.observation_layout not in ('hwc', 'chw'):
            raise ValueError("observation_layout must be 'hwc' or 'chw'")
        self._bot = ChessBot(self.cfg.bot_difficulty)
        self._rng = np.random.default_rng()
        self.render_mode = self.cfg.render_mode
        self.screen_width = self.screen_height = self.cfg.get('screen_size', 800)
        self._renderer = None
        self._replay_path = self.cfg.replay_path
        self._save_replay_count = 0
        self._frames = []
        self.board = chess.Board()
        self.start_player_index = 0
        self._observation_space = spaces.Dict(
            observation=spaces.Box(
                0, 1, shape=OBSERVATION_SHAPE if self.cfg.observation_layout == 'chw' else (8, 8, 20),
                dtype=np.float32 if self.scale else np.bool_,
            ),
            action_mask=spaces.Box(0, 1, shape=(ACTION_SPACE_SIZE,), dtype=np.int8),
        )
        self._action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self._reward_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def _legal_moves(self):
        return {_action_for_move(self.board, move): move for move in self.board.legal_moves}

    @property
    def legal_actions(self):
        return list(self._legal_moves())

    def get_action_index(self, move, board):
        return _action_for_move(board, move)

    def action_to_string(self, action):
        return chess_utils.action_to_move(self.board, action, self.current_player_index).uci()

    def observe(self, agent_index):
        board = self.board
        if board.halfmove_clock > 127:
            # The PettingZoo halfmove plane has 64 possible bits.
            board = board.copy(stack=False)
            board.halfmove_clock = 127
        observation = chess_utils.get_observation(board, agent_index)
        if agent_index or board is not self.board:
            # Mirroring creates a new board without the move stack.
            observation[..., 19] = self.board.is_repetition(2)
        observation = observation.astype(np.float32 if self.scale else np.bool_)
        if self.cfg.observation_layout == 'chw':
            observation = np.ascontiguousarray(observation.transpose(2, 0, 1))
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        mask[self.legal_actions] = 1
        return dict(observation=observation, action_mask=mask)

    def current_state(self):
        return None, self.observe(self.current_player_index)['observation']

    def _observation(self):
        index = self.current_player_index
        self_play = self.battle_mode == 'self_play_mode'
        plies = len(self.board.move_stack)
        return dict(
            **self.observe(index),
            board=self.board.fen(), current_player_index=index,
            to_play=self.current_player if self_play else -1,
            timestep=np.int64(plies if self_play else plies // 2),
        )

    def get_done_winner(self):
        outcome = self.board.outcome()
        if outcome is not None:
            winner = -1 if outcome.winner is None else 1 if outcome.winner == chess.WHITE else 2
            return True, winner
        return len(self.board.move_stack) >= self.max_episode_steps, -1

    def reset(self, start_player_index=0, init_state=None, katago_policy_init=False, katago_game_state=None):
        if isinstance(init_state, (bytes, bytearray)):
            init_state = init_state.decode('ascii')
        self.board = chess.Board(init_state) if init_state is not None else chess.Board()
        if init_state is None:
            self.current_player = start_player_index + 1
        self.start_player_index = self.current_player_index
        self._frames = []
        return self._observation()

    def _push(self, action):
        player = self.current_player
        legal = self._legal_moves()
        move = legal.get(int(action))
        if move is None:
            logging.warning('Illegal chess action %s. Selecting a seeded legal fallback.', action)
            move = legal[self.random_action()]
        self.board.push(move)
        done, winner = self.get_done_winner()
        reward = 0.0 if winner == -1 else 1.0 if winner == player else -1.0
        return reward, done, winner

    def _player_step(self, action):
        reward, done, winner = self._push(action)
        info = dict(eval_episode_return=0.0 if winner == -1 else 1.0 if winner == 1 else -1.0) if done else {}
        return BaseEnvTimestep(self._observation(), reward, done, info)

    def step(self, action):
        if self.battle_mode == 'self_play_mode':
            if self.prob_random_agent and self._rng.random() < self.prob_random_agent:
                action = self.random_action()
            elif self.prob_expert_agent and self._rng.random() < self.prob_expert_agent:
                action = self.bot_action()
            return self._player_step(action)

        reward, done, _ = self._push(action)
        record = self.battle_mode == 'eval_mode' and self._replay_path is not None
        if record:
            self._frames.append(self.render(mode='rgb_array'))
        if not done:
            reply = self.human_to_action() if self.battle_mode == 'eval_mode' and self.agent_vs_human else self.bot_action()
            opponent_reward, done, _ = self._push(reply)
            reward = -opponent_reward
            if record:
                self._frames.append(self.render(mode='rgb_array'))
        if record and done:
            directory = Path(self._replay_path)
            directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d%H%M%S')
            path = directory / f'chess_{os.getpid()}_{stamp}_{self._save_replay_count}.mp4'
            self.display_frames_as_mp4(self._frames, str(path))
            self._save_replay_count += 1
        return BaseEnvTimestep(self._observation(), reward, done, dict(eval_episode_return=reward) if done else {})

    @property
    def current_player(self):
        return self.current_player_index + 1

    @current_player.setter
    def current_player(self, value):
        if value not in (1, 2):
            raise ValueError('the chess player must be 1 or 2')
        self.board.turn = value == 1

    @property
    def current_player_index(self):
        return int(self.board.turn == chess.BLACK)

    @property
    def next_player(self):
        return 3 - self.current_player

    def to_play_str(self):
        return 'white' if self.board.turn == chess.WHITE else 'black'

    def random_action(self):
        return int(self._rng.choice(self.legal_actions))

    def bot_action(self):
        return _action_for_move(self.board, self._bot.choose_move(self.board, self._rng))

    def clone(self):
        env = copy.copy(self)
        env.board = self.board.copy()
        env._rng = copy.deepcopy(self._rng)
        env._renderer = None
        env._frames = []
        return env

    def simulate_action(self, action):
        if action not in self.legal_actions:
            raise ValueError(f'action {action} is illegal at {self.board.fen()}')
        env = self.clone()
        env._push(action)
        env.start_player_index = env.current_player_index
        return env

    def board_matrix(self):
        board = np.zeros((8, 8), dtype=np.int8)
        for square, piece in self.board.piece_map().items():
            board[chess.square_rank(square), chess.square_file(square)] = piece.piece_type * (1 if piece.color else -1)
        return board

    def render(self, mode='human'):
        if mode == 'rgb_array':
            if self._renderer is None:
                self._renderer = ChessEnv(dict(render_mode=mode, screen_size=self.screen_width))
            self._renderer.board = self.board
            return self._renderer.render(mode=mode)
        print(self.board)

    @staticmethod
    def display_frames_as_mp4(frames: list, path: str, fps=5) -> None:
        import imageio

        imageio.mimwrite(path, frames, fps=fps)

    def seed(self, seed: int, dynamic_seed: bool = True) -> None:
        self._rng = np.random.default_rng(seed)

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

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

    def __repr__(self):
        return 'LightZero Chess Env'
