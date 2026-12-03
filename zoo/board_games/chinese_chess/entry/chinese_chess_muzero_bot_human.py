"""Let a human (Black) play a MuZero checkpoint (Red) in the terminal."""

import argparse
from pathlib import Path

from zoo.board_games.chinese_chess.entry.checkpoint_player import CheckpointPlayer
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='path to a MuZero .pth.tar checkpoint')
    parser.add_argument('--simulations', type=int, default=200, help='MCTS simulations per bot move')
    parser.add_argument('--num-res-blocks', type=int, default=None, help='override checkpoint model depth')
    parser.add_argument('--num-channels', type=int, default=None, help='override checkpoint model width')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    player = CheckpointPlayer(
        'muzero', Path(args.checkpoint), simulations=args.simulations, device=args.device,
        num_res_blocks=args.num_res_blocks, num_channels=args.num_channels,
    )
    env = ChineseChessEnv(dict(battle_mode='eval_mode', agent_vs_human=True, timestep_unit='decision'))
    player.reset(0)
    observation = env.reset()
    while True:
        action = player.actions({0: observation})[0]
        step = env.step(action)
        if step.done:
            if step.info.get('human_quit'):
                print('Game exited.')
            else:
                env.render()
                print(f'Return for MuZero: {step.reward:+.0f}')
            break
        observation = step.obs


if __name__ == '__main__':
    main()
