# International Chess

The environment uses python-chess rules with the 4,672-action PettingZoo encoding. White is player 1, Black is player 2. MuZero and UniZero consume 20×8×8 observations. The existing AlphaZero presets use the channels-last layout.

Install the chess and Go dependencies from the repository root.

```bash
pip install -e '.[board_games]'
```

## Opponents

| Setting | Move selection |
| --- | --- |
| `random` | Uniform legal move |
| `easy` | One-ply material and position search with a 65% random-move rate |
| `medium` | Alpha–beta through two plies with a 600-node budget |
| `hard` | Alpha–beta through three plies with a 2,400-node budget |

The built-in search uses the same node-limited iterative deepening as Xiangqi, with chess-specific capture ordering and positional scores. The design follows the search limits exposed by UCI engines. [python-chess](https://github.com/niklasf/python-chess) · [Stockfish](https://github.com/official-stockfish/Stockfish)

## Training and evaluation

```bash
python -m zoo.board_games.chess.entry.train_bot muzero --bot-difficulty easy
python -m zoo.board_games.chess.entry.train_bot unizero \
    --bot-difficulty easy --max-env-step 500000 --eval-interval-envsteps 20000
python -m zoo.board_games.chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --seeds 21000 21001 21002 --episodes 100 --side both --device cuda
```

Use `--smoke-test` for a CPU collection and learner check. A bot-mode environment step includes the agent move and the bot reply. A game ends on the automatic rules result or draws at the default 512-ply limit. Evaluation reports wins, draws, losses, and mean return. Switch the algorithm argument to `unizero` to use a UniZero checkpoint.

Use the shared pretraining entry with `--game chess` to generate teacher games or load a JSONL dataset. [Warm-start and evaluation guide](../README.md)

## Browser play

```bash
python -m zoo.board_games.chess.entry.play_web \
    --checkpoint muzero=/path/to/muzero.pth.tar \
    --checkpoint unizero=/path/to/unizero.pth.tar
```

Open `http://127.0.0.1:8766`. Select a built-in difficulty or checkpoint and choose White or Black. The page flips the board for Black and offers all four promotion choices. Omit both checkpoint options to play against built-in bots.
