import json
import sys
from functools import partial
from http import HTTPStatus

import pytest
from ding.config import compile_config
from ding.policy import create_policy

from zoo.board_games.entry import train_bot
from zoo.board_games.entry.play_web import GameError, Games, GameSpec
from zoo.board_games.entry.warm_start import _to_segment
from zoo.board_games.training import BOT_LEVELS, load_game_config, make_game_env


@pytest.mark.parametrize('game,shape,colors', [
    ('chinese_chess', (10, 9), ('red', 'black')),
    ('chess', (8, 8), ('white', 'black')),
    ('go9', (9, 9), ('black', 'white')),
    ('go19', (19, 19), ('black', 'white')),
])
def test_browser_ply_and_difficulty(game, shape, colors):
    games = Games(GameSpec(game, game, colors, partial(make_game_env, game), 0), {}, simulations=2, device='cpu')
    assert [bot['id'] for bot in games.options()['bots']] == list(BOT_LEVELS)
    for difficulty in BOT_LEVELS:
        first = games.create(dict(opponent=difficulty, side=colors[1], seed=4))
        assert first['player'] == colors[1]
        assert len(first['history']) == 1
        assert (len(first['board']), len(first['board'][0])) == shape
        move = next(move for move in first['legal_moves'] if move != 'pass')
        with pytest.raises(GameError) as stale:
            games.access(first['id'], dict(move=move, ply=0))
        assert stale.value.status == HTTPStatus.CONFLICT
        assert games.access(first['id']) == first
        reply = games.access(first['id'], dict(move=move, ply=1))
        assert reply['history'][:2] == [first['history'][0], move]
        assert len(reply['history']) == 3


def test_warm_start_validates_a_completed_game_and_keeps_the_teacher_policy():
    env = make_game_env('go9')
    config, create_config = load_game_config('go9', 'muzero')
    config = compile_config(config, auto=True, create_cfg=create_config, save_cfg=False).policy
    passes = [env.pass_action] * 2
    record = dict(actions=passes, teacher_color=-1, teacher_actions=[0], outcome=1)
    segment = _to_segment(env, record, config)
    assert list(segment.action_segment) == [env.pass_action]
    assert list(segment.reward_segment) == [1]
    assert segment.child_visit_segment[0][0] == 1
    with pytest.raises(ValueError, match='reported outcome'):
        _to_segment(env, dict(record, outcome=-1), config)
    with pytest.raises(ValueError, match='game ended'):
        _to_segment(env, dict(actions=passes + [0], teacher_color=1, outcome=-1), config)


def test_training_writes_metadata_before_the_learner_starts(tmp_path, monkeypatch):
    run = tmp_path / 'experiment'
    monkeypatch.setattr(sys, 'argv', [
        'train_bot', 'unizero', '--cpu', '--exp-name', str(run), '--unizero-history',
        '--retain-context-activations', '--mcts-leaf-batch-size', '4', '--td-steps', '361',
        '--num-simulations', '17', '--eval-simulations', '29', '--prioritized-replay',
    ])

    def train(configs, **kwargs):
        config, _ = configs
        spec = json.loads((run / 'board_game_model.json').read_text(encoding='utf-8'))
        assert config.renew_dir is False
        assert spec['game'] == 'go19'
        assert spec['algorithm'] == 'unizero'
        assert spec['model']['observation_shape'] == [17, 19, 19]
        assert spec['model']['world_model_cfg']['checkpoint_learner_context_heads'] is False
        assert spec['model']['world_model_cfg']['context_length'] == 2 * config.policy.num_unroll_steps
        assert config.policy.learner_transition_context is True
        assert config.policy.replay_boundary_targets is True
        assert config.policy.mcts_leaf_batch_size == 4
        assert config.policy.td_steps == 361
        assert config.policy.collect_num_simulations == 17
        assert config.policy.eval_num_simulations == 29
        assert config.policy.use_priority is True
        assert config.policy.use_max_priority_for_new_data is True

    monkeypatch.setattr(train_bot, '_trainer', lambda _: train)
    train_bot.main('go19')


@pytest.mark.parametrize('difficulty', ['easy', 'random'])
def test_xiangqi_alphazero_bot_difficulty(tmp_path, monkeypatch, difficulty):
    arguments = ['train_bot', 'alphazero', '--cpu', '--exp-name', str(tmp_path / 'run')]
    if difficulty == 'random':
        arguments.extend(['--bot-difficulty', difficulty])
    monkeypatch.setattr(sys, 'argv', arguments)

    def train(configs, **kwargs):
        assert configs[0].env.bot_difficulty == difficulty

    monkeypatch.setattr(train_bot, '_trainer', lambda _: train)
    train_bot.main('chinese_chess')


@pytest.mark.parametrize('option', ['--checkpoint', '--init-weights'])
def test_xiangqi_muzero_resume_mode(tmp_path, monkeypatch, option):
    checkpoint = tmp_path / 'iteration_100.pth.tar'
    checkpoint.touch()
    arguments = ['train_bot', 'muzero', '--cpu', '--exp-name', str(tmp_path / 'run'), option, str(checkpoint)]
    resuming = option == '--checkpoint'
    if resuming:
        arguments.extend(['--resume-buffer-min-transitions', '10000'])
    monkeypatch.setattr(sys, 'argv', arguments)

    def train(configs, **kwargs):
        policy = configs[0].policy
        assert kwargs['model_path'] == str(checkpoint)
        assert policy.get('resume_training_counters', False) == resuming
        assert policy.get('load_weights_only', False) != resuming
        assert policy.get('resume_buffer_min_transitions') == (10000 if resuming else None)

    monkeypatch.setattr(train_bot, '_trainer', lambda _: train)
    train_bot.main('chinese_chess')


def test_unizero_learner_enables_world_model_priorities():
    config, create_config = load_game_config('chinese_chess', 'unizero')
    config.policy.update(cuda=False, device='cpu', use_priority=True)
    config.policy.model.update(num_res_blocks=1, num_channels=16)
    config.policy.model.world_model_cfg.device = 'cpu'
    config = compile_config(config, auto=True, create_cfg=create_config, save_cfg=False)

    policy = create_policy(config.policy, enable_field=['learn'])

    assert policy._model.world_model.config.use_priority is True
