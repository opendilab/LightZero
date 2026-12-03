# LightZero Zoo

## Environment Versatility

Each example links to a training configuration or a setup guide. The action column describes the space used by the environment. Some continuous tasks also have discrete training configurations through the [action discretization wrapper](../lzero/envs/wrappers/action_discretization_env_wrapper.py).

### Board games and puzzles

| Environment | Actions | Example |
| --- | --- | --- |
| [Tic-Tac-Toe](board_games/tictactoe/) | Discrete | [MuZero against a bot](board_games/tictactoe/config/tictactoe_muzero_bot_mode_config.py) · [AlphaZero self-play](board_games/tictactoe/config/tictactoe_alphazero_sp_mode_config.py) |
| [Gomoku](board_games/gomoku/) | Discrete | [Gumbel AlphaZero](board_games/gomoku/config/gomoku_gumbel_alphazero_bot_mode_config.py) · [ReZero](board_games/gomoku/config/gomoku_rezero_mz_bot_mode_config.py) |
| [Connect Four](board_games/connect4/) | Discrete | [MuZero self-play](board_games/connect4/config/connect4_muzero_sp_mode_config.py) |
| [Chess](board_games/chess/) | Discrete | [AlphaZero self-play](board_games/chess/config/chess_alphazero_sp_mode_config.py) |
| [Chinese Chess (Xiangqi)](board_games/chinese_chess/) | Discrete | [AlphaZero and MuZero examples](board_games/chinese_chess/README.md) · [中文说明](board_games/chinese_chess/README_zh.md) |
| [Go](board_games/go/) | Discrete | [AlphaZero self-play](board_games/go/config/go_alphazero_sp-mode_config.py) |
| [2048](game_2048/) | Discrete | [MuZero](game_2048/config/muzero_2048_config.py) · [Stochastic MuZero](game_2048/config/stochastic_muzero_2048_config.py) |

### Arcade, exploration, and memory

| Environment | Actions | Example |
| --- | --- | --- |
| [Atari](atari/) | Discrete | [UniZero on Pong and MsPacman](atari/config/atari_unizero_segment_config.py) · [Atari training and benchmarks (中文)](../docs/source/tutorials/algos/unizero_mspacman_10m_zh.md) |
| [MiniGrid](minigrid/) | Discrete | [MuZero with RND on KeyCorridor](minigrid/config/minigrid_muzero_rnd_1m_optimized_config.py) |
| [Memory](memory/) | Discrete | [UniZero on Key-to-Door and Visual Match](memory/config/memory_unizero_config.py) |
| [bsuite](bsuite/) | Discrete | [MuZero on bsuite tasks](bsuite/config/bsuite_muzero_config.py) |

### Control and simulation

| Environment | Actions | Example |
| --- | --- | --- |
| [CartPole](classic_control/cartpole/) | Discrete | [MuZero](classic_control/cartpole/config/cartpole_muzero_config.py) · [UniZero + PPO](classic_control/cartpole/config/cartpole_unizero_ppo_config.py) |
| [MountainCar](classic_control/mountain_car/) | Discrete | [MuZero](classic_control/mountain_car/config/mountain_car_muzero_config.py) |
| [Pendulum](classic_control/pendulum/) | Continuous | [Sampled MuZero](classic_control/pendulum/config/pendulum_cont_sampled_muzero_config.py) · [UniZero with discretized actions](classic_control/pendulum/config/pendulum_cont_disc_unizero_config.py) |
| [LunarLander](box2d/lunarlander/) | Discrete or continuous | [Discrete MuZero](box2d/lunarlander/config/lunarlander_disc_muzero_config.py) · [Continuous Sampled UniZero](box2d/lunarlander/config/lunarlander_cont_sampled_unizero_config.py) |
| [BipedalWalker](box2d/bipedalwalker/) | Continuous | [Sampled UniZero](box2d/bipedalwalker/config/bipedalwalker_cont_sampled_unizero_config.py) |
| [DeepMind Control](dmc2gym/) | Continuous | [Sampled UniZero with state observations](dmc2gym/config/dmc2gym_state_suz_config.py) · [With pixels](dmc2gym/config/dmc2gym_pixels_suz_segment_config.py) |
| [MuJoCo](mujoco/) | Continuous | [Sampled EfficientZero](mujoco/config/mujoco_sampled_efficientzero_config.py) · [Discretized variant](mujoco/config/mujoco_disc_sampled_efficientzero_config.py) |
| [MetaDrive](metadrive/) | Continuous | [Driving simulator setup](metadrive/README.md) · [Sampled EfficientZero](metadrive/config/metadrive_sampled_efficientzero_config.py) |
| [Pooltool Sum to Three](pooltool/sum_to_three/) | Continuous | [Billiards setup](pooltool/README.md) · [Sampled EfficientZero with vector observations](pooltool/sum_to_three/config/sum_to_three_vector_obs_sez_config.py) |

### Language-conditioned tasks

| Environment | Actions | Example |
| --- | --- | --- |
| [BabyAI](babyai/) | Discrete actions or text commands | [MiniGrid BabyAI with UniZero](babyai/configs/babyai_unizero_segment_config.py) · [AgentGym with PriorZero](babyai/priorzero/README.md) |
| [Jericho](jericho/) | Text commands | [UniZero](jericho/configs/jericho_unizero_segment_config.py) · [PriorZero](priorzero/configs/jericho_priorzero_ddp_config.py) |
| [TextCraft](textcraft/) | Text commands | [Minecraft-style crafting with PriorZero and AgentGym](textcraft/priorzero/README.md) |

The [PriorZero guide](priorzero/README.md) covers language-model priors and the [vision-language LunarLander configuration](priorzero/configs/lunarlander_priorzero_vl_ddp_config.py).

<details>
<summary>Example rollouts</summary>

| Connect Four | Key-to-Door | Visual Match |
| --- | --- | --- |
| <img src="board_games/connect4/connect4.gif" width="200" alt="Connect Four game"> | <img src="memory/key_to_door.gif" width="200" alt="Key-to-Door maze"> | <img src="memory/visual_match.gif" width="200" alt="Visual Match memory task"> |

</details>
