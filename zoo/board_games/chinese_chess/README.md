# Chinese Chess (Xiangqi)

[中文说明](README_zh.md)

LightZero implements Xiangqi rules, action encoding, and configurable opponents. The examples include AlphaZero, MuZero, and UniZero training, checkpoint evaluation, and browser play.

## Quick start

Run the examples from the LightZero repository root. The MuZero and UniZero presets train against the easy bot with CTree search. The AlphaZero preset uses the random bot.

```bash
# AlphaZero
python -m zoo.board_games.chinese_chess.config.chinese_chess_alphazero_bot_mode_config

# MuZero
python -m zoo.board_games.chinese_chess.config.chinese_chess_muzero_bot_mode_config

# UniZero
python -m zoo.board_games.chinese_chess.config.chinese_chess_unizero_bot_mode_config
```

Use the common entry point to set difficulty, seed, and the training budget.

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot muzero \
    --bot-difficulty easy --max-env-step 2000000 --eval-episodes 24
python -m zoo.board_games.chinese_chess.entry.train_bot unizero \
    --bot-difficulty easy --max-env-step 500000 --eval-interval-envsteps 20000 --eval-episodes 24
```

Use `--smoke-test` to check collection, a learner update, and checkpoint saving on CPU. Set `--eval-seed` for a separate evaluation seed. UniZero accepts `--checkpoint` to resume from a learner checkpoint with its stored step counters. Keep the training architecture options when resuming.

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot --help
```

### Opponent difficulty

Set `bot_difficulty` in the environment or use `--bot-difficulty` with the training CLI.

| Level | Move selection |
| --- | --- |
| `random` | Uniform sample from the legal moves |
| `easy` | 65% random moves, with a one-ply material and position search on the other turns |
| `medium` | Iterative-deepening alpha–beta, up to two plies and 600 nodes |
| `hard` | Iterative-deepening alpha–beta, up to three plies and 2,400 nodes |

The search returns the best move from the last completed depth. Seeds control random moves and tie-breaking. The presets use bounded search and move ordering informed by [Pikafish](https://github.com/official-pikafish/Pikafish), [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish), and [XiangQi Wizard Light](https://github.com/xqbase/xqwlight).

### Warm-start MuZero from bot games

Generate complete games from the standard opening, then train on the teacher's moves and recorded outcomes. Pass `--algorithm unizero` to the `train` subcommand to warm-start a UniZero model. [Warm-start and evaluation guide](../README.md)

```bash
python -m zoo.board_games.chinese_chess.entry.pretrain_from_bot generate data/chinese_chess/teacher.jsonl \
    --teacher medium --opponent easy --games 1200
python -m zoo.board_games.chinese_chess.entry.pretrain_from_bot train data/chinese_chess/teacher.jsonl \
    data/chinese_chess/warmup/muzero.pth.tar --device cuda
python -m zoo.board_games.chinese_chess.entry.train_bot muzero \
    --init-weights data/chinese_chess/warmup/muzero.pth.tar --bot-difficulty easy
```

## MDP definition

The environment is registered as `chinese_chess` and follows the DI-engine environment interface.

| Component | Definition and implementation |
| --- | --- |
| State `s` | `XiangqiState` stores the 10×9 board, side to move, no-capture halfmove clock, ply count, repetition data, and a stable position hash. The environment also keeps the latest four board frames. |
| Observation | `obs['observation']` is `(57, 10, 9)` `float32` by default: four frames × 14 binary piece planes (seven piece types for the side to move and seven for the opponent), plus one side-to-move plane. Black positions are rotated 180° so the network always sees the current player moving “forward”. With `channel_last=True`, the shape is `(10, 9, 57)`. |
| Action mask | `obs['action_mask']` is an `int8` vector of length 2,086. A one marks a legal action in the current position. Policies and search must apply this mask before selecting an action. |
| Action `a` | `Discrete(2086)`. The labels enumerate geometrically possible rook/cannon/king/pawn line moves, horse moves, and palace/river-restricted advisor/elephant moves. Position legality is checked by the rules core. `action_encoding.py` provides action↔move and action↔ICCS conversions. |
| Reward `r` | Zero before termination; `+1` for an agent win, `-1` for an agent loss, and `0` for a draw. Checkmate, stalemate, or a captured general is a loss; threefold repetition, 60 no-capture moves, and the step limit are draws. |
| Termination | A rules result or `max_episode_steps` ends the episode. The default limit is 500 physical plies. `info['eval_episode_return']` contains the final game return. |
| `to_play` | In `self_play_mode` it identifies the current player. In `play_with_bot_mode` it is always `-1`, because the transition is expressed from the single agent's perspective; `current_player_index` still records the rules engine's side to move. |

### Battle modes

- `self_play_mode`: one `env.step(action)` executes one physical move and then changes the side to move. This is used by AlphaZero self-play and simulation environments.
- `play_with_bot_mode`: the agent moves first; if the game is not over, the selected bot moves once. The returned observation follows both physical plies, and the reward is from the agent's perspective. With the default 500-ply limit, an agent episode has at most about 250 decisions. `env.seed(seed)` makes the opponent sequence reproducible. The UniZero preset sets `timestep_unit='decision'` for one temporal step per agent transition.
- `eval_mode`: uses the bot by default; with `agent_vs_human=True`, the second half-move is read from the terminal.

Wrapping the bot reply inside one transition is convenient for single-agent training, but it also makes the transition stochastic from the agent's `(state, action)` alone: MuZero does not observe the bot's intermediate move. Use `self_play_mode` or `simulate_action` when testing one-ply deterministic dynamics.

## Implementation map

- `envs/xiangqi.py`: standalone rules core covering piece movement, horse-leg and elephant-eye blocking, cannon screens, palaces, river restrictions, flying generals, self-check filtering, checkmate/stalemate, repetition, and the 60-move no-capture rule.
- `envs/action_encoding.py`: builds the fixed 2,086-label action space, conversion helpers, ICCS formatting, and the 180° mirrored action mapping used for the Black canonical view.
- `envs/chinese_chess_env.py`: handles history planes, canonical views, masks, bot/human turns, rewards, termination, and CTree state serialization. The serialized `int16` payload contains board history, turn/clock metadata, and recent position hashes.
- `envs/bot.py`: seeded opponent presets with bounded alpha–beta search.
- `config/*_bot_mode_config.py`: AlphaZero, MuZero, and UniZero presets.
- `entry/train_bot.py`: training CLI. `entry/evaluate_bot.py`: batched MuZero and UniZero checkpoint evaluation. `entry/play_web.py`: browser play.
- `entry/chinese_chess_random_bot_human.py`: minimal terminal example for a human (Red) versus the built-in random bot (Black).

## Current presets

The presets use eight collector environments, four evaluator environments, AdamW with learning rate `3e-4`, and a 500-ply game limit. MuZero uses a representation, dynamics, and prediction network with 50 search simulations. UniZero uses a rectangular-board encoder and Transformer world model with 25 simulations. Their reward and value ranges are `(-1, 2, 1)`, yielding support `{-1, 0, +1}`.

Choose an output directory with `--exp-name`. The training CLI saves `xiangqi_model.json` alongside `ckpt/` so the browser and evaluator can restore the model dimensions. Use a best or periodic checkpoint for play.

## Checkpoint evaluation

The evaluator reports mean return:

```text
mean_return = win_rate - loss_rate
```

The default early-stop threshold is mean return `0.9`. Use fixed seeds outside training to report wins, draws, losses, and mean return. `--side both` alternates colors from the standard opening.

```bash
python -m zoo.board_games.chinese_chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --episodes 100 --seeds 21000 21001 21002 --side both --simulations 25
```

The same command accepts `unizero`. For the random baseline, set `--bot-difficulty random`. The original `evaluate_random_bot` entry still supports AlphaZero and MuZero.

## Browser play

```bash
python -m zoo.board_games.chinese_chess.entry.play_web \
    --checkpoint muzero=/path/to/muzero/ckpt/checkpoint.pth.tar \
    --checkpoint unizero=/path/to/unizero/ckpt/checkpoint.pth.tar
```

Open `http://127.0.0.1:8765`. Select a built-in opponent or one of the registered checkpoints and choose a side. Supply `--checkpoint` once per model you want in the menu. Start the server without checkpoint arguments to play the built-in bots. Use `--device cuda` when you want GPU inference.

## Terminal play against a checkpoint

Both commands load the checkpoint as the Red bot; the human plays Black. The default bot search budget is 200 simulations per move:

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_alphazero_bot_human \
    /path/to/ckpt_best.pth.tar --simulations 200

python -m zoo.board_games.chinese_chess.entry.chinese_chess_muzero_bot_human \
    /path/to/ckpt_best.pth.tar --simulations 200
```

The terminal prints the board and accepts ICCS coordinates: files `a`–`i`, ranks `0`–`9`; for example, `h9g7` moves from h9 to g7. Enter `q`, `quit`, or `exit` to leave. Pieces are rendered as `K/k` king, `A/a` advisor, `E/e` elephant, `H/h` horse, `R/r` rook, `C/c` cannon, and `P/p` pawn. If training used non-default model dimensions, pass the same `--num-res-blocks` and `--num-channels` overrides.

## Terminal play against the built-in random bot

To learn the environment API without a checkpoint, run:

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_random_bot_human --seed 0
```

You play Red and enter ICCS moves in the terminal; after each human move,
`play_with_bot_mode` automatically applies one uniformly sampled legal Black
move. This is a random baseline, not an Xiangqi MCTS engine.

## Direct environment use

```python
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv

env = ChineseChessEnv({'battle_mode': 'play_with_bot_mode'})
obs = env.reset()
action = env.legal_actions[0]
timestep = env.step(action)
print(obs['observation'].shape, obs['action_mask'].sum())
```

For one physical move at a time:

```python
env = ChineseChessEnv({'battle_mode': 'self_play_mode'})
env.reset()
next_env = env.simulate_action(env.legal_actions[0])  # leaves env unchanged
```

## Rule boundaries

Threefold repetition is scored as a draw. Complex tournament adjudication of long-check and long-chase cases is outside the current scope. This keeps termination and reward semantics stable and reproducible, but is not a complete implementation of every competition rule.
