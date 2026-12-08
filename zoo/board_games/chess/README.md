# International Chess

[简体中文](README_zh.md) · [Board-game guide](../README.md)

## Background and references

This environment trains and evaluates policies from the standard opening against a fixed bot. It uses python-chess rules and the 4,672-action PettingZoo encoding. The bot uses shared node-limited alpha–beta search, informed by the search limits used by UCI engines. [python-chess](https://github.com/niklasf/python-chess) · [PettingZoo Chess](https://pettingzoo.farama.org/environments/classic/chess/) · [Stockfish](https://github.com/official-stockfish/Stockfish)

## LightZero environment

White is player 1 and Black is player 2. MuZero and UniZero use `(20, 8, 8)` observations and a legal action mask. The existing AlphaZero presets use channels-last observations. In bot mode White is the agent, and one step includes the agent move and bot reply. Games end on the rules result or draw at the default limit of 512 plies.

## Bot difficulty

| Difficulty | Move selection |
| --- | --- |
| `random` | Uniform legal move |
| `easy` | 65% random moves. Other turns use a one-ply material and position search. |
| `medium` | Iterative-deepening alpha–beta through two plies with a 600-node budget |
| `hard` | Iterative-deepening alpha–beta through three plies with a 2,400-node budget |

## Play against a bot

```bash
pip install -e '.[board_games]'
python -m zoo.board_games.chess.entry.play_web
```

Open `http://127.0.0.1:8766`, choose an opponent, and select a side. The page flips the board for Black and offers all four promotion choices. Pass `--checkpoint muzero=/path/to/checkpoint.pth.tar` or `--checkpoint unizero=/path/to/checkpoint.pth.tar` to add a model opponent.

## Bot-mode training and evaluation

Training defaults to the easy bot. Use `--smoke-test` for a CPU collection, learner, and checkpoint check.

```bash
python -m zoo.board_games.chess.entry.train_bot muzero
python -m zoo.board_games.chess.entry.train_bot unizero --max-env-step 500000
python -m zoo.board_games.chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --side white --episodes 24 --seeds 63100 63101 63102 63103 \
    --simulations 50 --device cuda
```

Use `--side white` to match training or `--side both` to alternate colors. Change the algorithm argument to `unizero` to evaluate a UniZero checkpoint. [Replay, resuming, and teacher games](../README.md) · [AlphaZero self-play preset](config/chess_alphazero_sp_mode_config.py)

## Initial results

After about 2M agent decisions, a teacher-warm-started MuZero checkpoint scored **0 wins, 3 draws, and 21 losses** against the easy bot as White. The evaluation used 12 games on each of two held-out seeds and eight simulations per move.
