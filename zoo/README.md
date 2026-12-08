# LightZero Zoo

## Environment Versatility

Each visualization shows a representative render, game state, or text interaction. Each example links to a training configuration or a setup guide. The action column describes the space used by the environment. Some continuous tasks also have discrete training configurations through the [action discretization wrapper](../lzero/envs/wrappers/action_discretization_env_wrapper.py).

### Board games and puzzles

[Train, play, and evaluate the board-game opponents](board_games/README.md) · [棋类总览](board_games/README_zh.md)

| Environment | Visualization | Actions | Example |
| --- | :---: | --- | --- |
| [Tic-Tac-Toe](board_games/tictactoe/) | <img src="../assets/zoo/tic-tac-toe.webp" width="180" alt="A Tic-Tac-Toe board with X and O marks"> | Discrete | [MuZero against a bot](board_games/tictactoe/config/tictactoe_muzero_bot_mode_config.py) · [AlphaZero self-play](board_games/tictactoe/config/tictactoe_alphazero_sp_mode_config.py) |
| [Gomoku](board_games/gomoku/) | <img src="../assets/zoo/gomoku.webp" width="180" alt="Black and white stones on a Gomoku board"> | Discrete | [Gumbel AlphaZero](board_games/gomoku/config/gomoku_gumbel_alphazero_bot_mode_config.py) · [ReZero](board_games/gomoku/config/gomoku_rezero_mz_bot_mode_config.py) |
| [Connect Four](board_games/connect4/) | <img src="../assets/zoo/connect-four.webp" width="180" alt="Red and black tokens in a blue Connect Four grid"> | Discrete | [MuZero self-play](board_games/connect4/config/connect4_muzero_sp_mode_config.py) |
| [Chess](board_games/chess/) | <img src="../assets/zoo/chess.webp" width="180" alt="An opening position on a checkered chessboard"> | Discrete | [Training and web play](board_games/chess/README.md) · [中文说明](board_games/chess/README_zh.md) · [AlphaZero self-play](board_games/chess/config/chess_alphazero_sp_mode_config.py) |
| [Chinese Chess (Xiangqi)](board_games/chinese_chess/) | <img src="../assets/zoo/xiangqi.webp" width="180" alt="Red and black Xiangqi pieces on either side of the river"> | Discrete | [Training and web play](board_games/chinese_chess/README.md) · [中文说明](board_games/chinese_chess/README_zh.md) |
| [Go 9×9 and 19×19](board_games/go/) | <img src="../assets/zoo/go.webp" width="180" alt="Black and white stones on a nine-by-nine Go board"> | Discrete | [Training and web play](board_games/go/README.md) · [中文说明](board_games/go/README_zh.md) |
| [2048](game_2048/) | <img src="../assets/zoo/2048.webp" width="180" alt="Numbered tiles of different values on a 2048 board"> | Discrete | [MuZero](game_2048/config/muzero_2048_config.py) · [Stochastic MuZero](game_2048/config/stochastic_muzero_2048_config.py) |

### Arcade, exploration, and memory

| Environment | Visualization | Actions | Example |
| --- | :---: | --- | --- |
| [Atari](atari/) | <img src="../assets/zoo/atari.webp" width="180" alt="MsPacman maze on the left and Pong court on the right"> | Discrete | [UniZero on Pong and MsPacman](atari/config/atari_unizero_segment_config.py) · [Atari training and benchmarks (中文)](../docs/source/tutorials/algos/unizero_mspacman_10m_zh.md) |
| [MiniGrid](minigrid/) | <img src="../assets/zoo/minigrid.webp" width="180" alt="MiniGrid KeyCorridor with keys, doors and the agent"> | Discrete | [MuZero with RND on KeyCorridor](minigrid/config/minigrid_muzero_rnd_1m_optimized_config.py) |
| [Memory](memory/) | <img src="../assets/zoo/memory.webp" width="180" alt="Key-to-Door and Visual Match pixel observations"> | Discrete | [UniZero on Key-to-Door and Visual Match](memory/config/memory_unizero_config.py) |
| [bsuite](bsuite/) | <img src="../assets/zoo/bsuite.webp" width="180" alt="The memory-length task shows a cue, a delay and a recall action"> | Discrete | [MuZero on bsuite tasks](bsuite/config/bsuite_muzero_config.py) |

### Control and simulation

| Environment | Visualization | Actions | Example |
| --- | :---: | --- | --- |
| [CartPole](classic_control/cartpole/) | <img src="../assets/zoo/cartpole.webp" width="180" alt="A tilting pole balanced on a cart and horizontal track"> | Discrete | [MuZero](classic_control/cartpole/config/cartpole_muzero_config.py) · [UniZero + PPO](classic_control/cartpole/config/cartpole_unizero_ppo_config.py) |
| [MountainCar](classic_control/mountain_car/) | <img src="../assets/zoo/mountain-car.webp" width="180" alt="A car between two hills with a goal flag on the right"> | Discrete | [MuZero](classic_control/mountain_car/config/mountain_car_muzero_config.py) |
| [Pendulum](classic_control/pendulum/) | <img src="../assets/zoo/pendulum.webp" width="180" alt="A red pendulum swinging around its pivot"> | Continuous | [Sampled MuZero](classic_control/pendulum/config/pendulum_cont_sampled_muzero_config.py) · [UniZero with discretized actions](classic_control/pendulum/config/pendulum_cont_disc_unizero_config.py) |
| [LunarLander](box2d/lunarlander/) | <img src="../assets/zoo/lunar-lander.webp" width="180" alt="A lander descending toward two flags on the lunar surface"> | Discrete or continuous | [Discrete MuZero](box2d/lunarlander/config/lunarlander_disc_muzero_config.py) · [Continuous Sampled UniZero](box2d/lunarlander/config/lunarlander_cont_sampled_unizero_config.py) |
| [BipedalWalker](box2d/bipedalwalker/) | <img src="../assets/zoo/bipedal-walker.webp" width="180" alt="A two-legged walker on a grassy track"> | Continuous | [Sampled UniZero](box2d/bipedalwalker/config/bipedalwalker_cont_sampled_unizero_config.py) |
| [DeepMind Control](dmc2gym/) | <img src="../assets/zoo/deepmind-control.webp" width="180" alt="The cartpole swing-up task in DeepMind Control"> | Continuous | [Sampled UniZero with state observations](dmc2gym/config/dmc2gym_state_suz_config.py) · [With pixels](dmc2gym/config/dmc2gym_pixels_suz_segment_config.py) |
| [MuJoCo](mujoco/) | <img src="../assets/zoo/mujoco.webp" width="180" alt="MuJoCo Ant on a checkered floor"> | Continuous | [Sampled EfficientZero](mujoco/config/mujoco_sampled_efficientzero_config.py) · [Discretized variant](mujoco/config/mujoco_disc_sampled_efficientzero_config.py) |
| [MetaDrive](metadrive/) | <img src="../assets/zoo/metadrive.webp" width="180" alt="Third-person view of a red car on a simulated road"> | Continuous | [Driving simulator setup](metadrive/README.md) · [Sampled EfficientZero](metadrive/config/metadrive_sampled_efficientzero_config.py) |
| [Pooltool Sum to Three](pooltool/sum_to_three/) | <img src="../assets/zoo/pooltool.webp" width="180" alt="A blue billiards table and two balls in Pooltool"> | Continuous | [Billiards setup](pooltool/README.md) · [Sampled EfficientZero with vector observations](pooltool/sum_to_three/config/sum_to_three_vector_obs_sez_config.py) |

### Language-conditioned tasks

| Environment | Visualization | Actions | Example |
| --- | :---: | --- | --- |
| [BabyAI](babyai/) | <img src="../assets/zoo/babyai.webp" width="180" alt="A BabyAI grid and the mission Go to a red ball"> | Discrete actions or text commands | [MiniGrid BabyAI with UniZero](babyai/configs/babyai_unizero_segment_config.py) · [AgentGym with PriorZero](babyai/priorzero/README.md) |
| [Jericho](jericho/) | <img src="../assets/zoo/jericho.webp" width="180" alt="A Zork I text interaction showing the open mailbox command"> | Text commands | [UniZero](jericho/configs/jericho_unizero_segment_config.py) · [PriorZero](priorzero/configs/jericho_priorzero_ddp_config.py) |
| [TextCraft](textcraft/) | <img src="../assets/zoo/textcraft.webp" width="180" alt="TextCraft commands and output for crafting oak planks"> | Text commands | [Minecraft-style crafting with PriorZero and AgentGym](textcraft/priorzero/README.md) |

The [PriorZero guide](priorzero/README.md) covers language-model priors and the [vision-language LunarLander configuration](priorzero/configs/lunarlander_priorzero_vl_ddp_config.py).

Watch the original animated rollouts. [Connect Four](board_games/connect4/connect4.gif) · [Key-to-Door](memory/key_to_door.gif) · [Visual Match](memory/visual_match.gif)

The MetaDrive preview is a resized upstream capture, © 2020 MetaDrive Authors. [Source image](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/documentation/source/figs/main_camera_from_observation.png) · [Apache License 2.0](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/LICENSE.txt)
