import copy
import time
from abc import ABC, abstractmethod
from typing import Any, List, Tuple, Optional, Union, TYPE_CHECKING

import numpy as np
from ding.torch_utils.data_helper import to_list
from ding.utils import BUFFER_REGISTRY
from easydict import EasyDict

if TYPE_CHECKING:
    from lzero.policy import MuZeroPolicy, EfficientZeroPolicy, SampledEfficientZeroPolicy, GumbelMuZeroPolicy


@BUFFER_REGISTRY.register('game_buffer')
class GameBuffer(ABC, object):
    """
    Overview:
        The base game buffer class for MuZeroPolicy, EfficientZeroPolicy, SampledEfficientZeroPolicy, GumbelMuZeroPolicy.
    """

    @classmethod
    def default_config(cls: type) -> EasyDict:
        cfg = EasyDict(copy.deepcopy(cls.config))
        cfg.cfg_type = cls.__name__ + 'Dict'
        return cfg

    # Default configuration for GameBuffer.
    config = dict(
        # (int) The size/capacity of the replay buffer in terms of transitions.
        replay_buffer_size=int(1e6),
        # (float) The ratio of experiences required for the reanalyzing part in a minibatch.
        reanalyze_ratio=0,
        # (bool) Whether to consider outdated experiences for reanalyzing. If True, we first sort the data in the minibatch by the time it was produced
        # and only reanalyze the oldest ``reanalyze_ratio`` fraction.
        reanalyze_outdated=True,
        # (bool) Whether to use the root value in the reanalyzing part. Please refer to EfficientZero paper for details.
        use_root_value=False,
        # (int) The number of samples required for mini inference.
        mini_infer_size=10240,
        # (str) The type of sampled data. The default is 'transition'. Options: 'transition', 'episode'.
        sample_type='transition',
    )

    def __init__(self, cfg: dict):
        super().__init__()
        """
        Overview:
            Use the default configuration mechanism. If a user passes in a cfg with a key that matches an existing key
            in the default configuration, the user-provided value will override the default configuration. Otherwise,
            the default configuration will be used.
        """
        default_config = self.default_config()
        default_config.update(cfg)
        self._cfg = default_config
        self._cfg = cfg
        assert self._cfg.env_type in ['not_board_games', 'board_games']
        assert self._cfg.action_type in ['fixed_action_space', 'varied_action_space']

        self.replay_buffer_size = self._cfg.replay_buffer_size
        self.batch_size = self._cfg.batch_size
        self._alpha = self._cfg.priority_prob_alpha
        self._beta = self._cfg.priority_prob_beta

        self.game_segment_buffer = []
        self.game_pos_priorities = []
        self.game_segment_game_pos_look_up = []

        self._latest_reanalysis_diagnostics = {
            'reanalyze/target_age_mean': 0.0,
            'reanalyze/roots_refreshed': 0.0,
        }

        self.keep_ratio = 1
        self.num_of_collected_episodes = 0
        self.base_idx = 0
        self.clear_time = 0

    @abstractmethod
    def sample(
            self, batch_size: int, policy: Union["MuZeroPolicy", "EfficientZeroPolicy", "SampledEfficientZeroPolicy", "GumbelMuZeroPolicy"]
    ) -> List[Any]:
        """
        Overview:
            sample data from ``GameBuffer`` and prepare the current and target batch for training.
        Arguments:
            - batch_size (:obj:`int`): batch size.
            - policy (:obj:`Union["MuZeroPolicy", "EfficientZeroPolicy", "SampledEfficientZeroPolicy", "GumbelMuZeroPolicy"]`): policy.
        Returns:
            - train_data (:obj:`List`): List of train data, including current_batch and target_batch.
        """

    @abstractmethod
    def _make_batch(self, orig_data: Any, reanalyze_ratio: float) -> Tuple[Any]:
        """
        Overview:
            prepare the context of a batch
            reward_value_context:        the context of reanalyzed value targets
            policy_re_context:           the context of reanalyzed policy targets
            policy_non_re_context:       the context of non-reanalyzed policy targets
            current_batch:                the inputs of batch
        Arguments:
            orig_data: Any batch context from replay buffer
            reanalyze_ratio: float ratio of reanalyzed policy (value is 100% reanalyzed)
        Returns:
            - context (:obj:`Tuple`): reward_value_context, policy_re_context, policy_non_re_context, current_batch
        """
        pass

    def _sample_orig_data(self, batch_size: int, print_priority_logs: bool = False) -> Tuple:
        """
        Overview:
            Sample original data which includes:
                - game_segment_list: A list of game segments.
                - pos_in_game_segment_list: Transition index in the game (relative index).
                - batch_index_list: The index of the start transition of the sampled mini-batch in the replay buffer.
                - weights_list: The weight concerning the priority.
                - make_time: The time the batch is made (for correctly updating the replay buffer when data is deleted).
        Arguments:
            - batch_size (:obj:`int`): The size of the batch.
            - print_priority_logs (:obj:`bool`): Whether to print logs related to priority statistics, defaults to False.
        """
        assert self._beta > 0, "Beta should be greater than 0"
        num_of_transitions = self.get_num_of_transitions()
        priorities = np.asarray(self.game_pos_priorities, dtype=np.float64)
        if priorities.shape != (num_of_transitions,):
            raise RuntimeError(
                'Replay priority/index arrays are not transition-aligned: '
                f'{priorities.shape} vs ({num_of_transitions},)'
            )
        if not np.all(np.isfinite(priorities)) or np.any(priorities < 0):
            raise RuntimeError('Replay priorities must be finite and non-negative')

        # Zero is a structural mask for roots lacking a complete unroll/TD target.  Adding an
        # epsilon to every entry resurrected those padded segment-tail roots and diluted every
        # useful batch.  Keep them exactly unsampleable in both PER and uniform replay.
        valid_priority_mask = priorities > 0
        sampleable_count = int(valid_priority_mask.sum())
        if sampleable_count < batch_size:
            raise RuntimeError(
                f'Replay has only {sampleable_count} sampleable transitions for batch_size={batch_size}; '
                f'total stored transitions={num_of_transitions}'
            )
        sampling_priorities = priorities if self._cfg.use_priority else valid_priority_mask.astype(np.float64)
        probs = np.zeros_like(sampling_priorities, dtype=np.float64)
        probs[valid_priority_mask] = sampling_priorities[valid_priority_mask] ** self._alpha
        probability_sum = float(probs.sum())
        if not np.isfinite(probability_sum) or probability_sum <= 0:
            raise RuntimeError('Replay sampling distribution has no finite positive mass')
        probs /= probability_sum

        # sample according to transition index
        batch_index_list = np.random.choice(num_of_transitions, batch_size, p=probs, replace=False)
        
        if self._cfg.reanalyze_outdated:
            # Sort the batch indices if reanalyze is enabled
            batch_index_list.sort()
        
        game_segment_list = []
        pos_in_game_segment_list = []
        # The position resampling inside the loop below may move a sample to a different transition
        # within the same game segment. Track the buffer flat index of the position actually used so
        # that the IS weights and the later update_priority() refer to the trained transition rather
        # than the originally drawn one. (look_up entries of one segment are contiguous flat indices
        # ``segment_base + step_pos``, so the adjusted index is ``idx - orig_pos + new_pos``.)
        adjusted_index_list = []

        for idx in batch_index_list:
            game_segment_idx, pos_in_game_segment = self.game_segment_game_pos_look_up[idx]
            orig_pos_in_game_segment = pos_in_game_segment
            game_segment_idx -= self.base_idx  # Adjust index based on base index
            game_segment = self.game_segment_buffer[game_segment_idx]

            game_segment_list.append(game_segment)
            
            if self._cfg.action_type == 'varied_action_space':
                # For varied action space environments (e.g., board games with short game length like TicTacToe)
                # We need to handle cases where game_segment_length might be smaller than num_unroll_steps + td_steps
                # Strategy: progressively relax sampling constraints to accommodate short games

                # Step 1: Calculate ideal sampling upper bound
                # Ideally, reserve space for both num_unroll_steps and td_steps to ensure complete trajectories
                ideal_bound = self._cfg.game_segment_length - self._cfg.num_unroll_steps - self._cfg.td_steps

                # Step 2: Handle different game length scenarios with graceful degradation
                if ideal_bound > 0:
                    # Case A: Normal/long games - enough space for full unroll + td steps
                    # This is the standard case for most Atari games
                    sampling_upper_bound = ideal_bound
                else:
                    # Case B: Short games - need to relax constraints
                    # Try to at least reserve space for unroll steps (most critical for training)
                    fallback_bound = self._cfg.game_segment_length - self._cfg.num_unroll_steps

                    if fallback_bound > 0:
                        # Can still accommodate unroll steps, though td_steps might need padding
                        sampling_upper_bound = fallback_bound
                    else:
                        # Case C: Very short games (e.g., TicTacToe with 5-9 moves)
                        # Allow sampling from entire segment length, padding will be applied during unrolling
                        # This allows sampling from position 0 (beginning of game) when necessary
                        sampling_upper_bound = self._cfg.game_segment_length

                        # Ensure at least 1 to avoid np.random.choice errors
                        if sampling_upper_bound <= 0:
                            sampling_upper_bound = 1

                # Step 3: Resample position if it exceeds calculated bound
                if pos_in_game_segment >= sampling_upper_bound:
                    pos_in_game_segment = np.random.choice(sampling_upper_bound, 1).item()

                # Step 4: Further adjust based on actual segment length (runtime check)
                segment_len = self._game_segment_transition_count(game_segment)
                if pos_in_game_segment >= segment_len - 1:
                    # Position exceeds actual segment, resample within valid range
                    if segment_len > 1:
                        # Sample from [0, segment_len-1] to allow at least 1 step forward
                        pos_in_game_segment = np.random.choice(segment_len - 1, 1).item()
                    else:
                        # Segment has 0 or 1 actions, can only use position 0
                        pos_in_game_segment = 0

            elif not hasattr(game_segment, 'sampleable_root_count'):
                # For environments with a fixed action space (e.g., Atari),
                # we can safely sample from the entire game segment range.
                if pos_in_game_segment >= self._cfg.game_segment_length:
                    pos_in_game_segment = np.random.choice(self._cfg.game_segment_length, 1).item()

                # Compatibility handling for both GameSegment objects and list data (for unittests)
                segment_len = self._game_segment_transition_count(game_segment)

                if pos_in_game_segment >= segment_len - 1:
                    # If the segment is very short (length 0 or 1), we can't randomly sample a position
                    # before the last one. The only safe position is 0.
                    if segment_len > 1:
                        # If the segment has at least 2 actions, we can safely sample from [0, len-2].
                        # The upper bound for np.random.choice is exclusive, so (segment_len - 1) is correct.
                        pos_in_game_segment = np.random.choice(segment_len - 1, 1).item()
                    else:
                        # If segment length is 0 or 1, the only valid/safe position is 0.
                        pos_in_game_segment = 0

            pos_in_game_segment_list.append(pos_in_game_segment)
            adjusted_index_list.append(idx - orig_pos_in_game_segment + pos_in_game_segment)

        adjusted_index_list = np.asarray(adjusted_index_list)

        # Calculate the IS weights from the probabilities of the transitions actually used (which may
        # differ from the originally sampled ones after the position resampling above).
        if np.any(probs[adjusted_index_list] <= 0):
            raise RuntimeError('Position resampling selected a structurally invalid replay root')
        weights_list = (sampleable_count * probs[adjusted_index_list]) ** (-self._beta)
        weights_list /= weights_list.max()  # Normalize weights

        # Record the actual sampling time: update_priority() only writes back priorities for samples
        # whose make_time is newer than the last buffer reset (clear_time). Using placeholder zeros
        # here would make that guard unconditionally False and silently drop ALL priority updates.
        make_time = [time.time() for _ in range(len(adjusted_index_list))]

        orig_data = (game_segment_list, pos_in_game_segment_list, adjusted_index_list, weights_list, make_time)

        if print_priority_logs:
            print(f"Sampled batch indices: {adjusted_index_list}")
            print(f"Sampled priorities: {self.game_pos_priorities[adjusted_index_list]}")
            print(f"Sampled weights: {weights_list}")

        return orig_data

    def _sample_orig_reanalyze_batch(self, batch_size: int) -> Tuple:
            """
            Overview:
                This function samples a batch of game segments for reanalysis from the replay buffer.
                It uses priority sampling based on the `reanalyze_time` of each game segment, with segments
                that have been reanalyzed more frequently receiving lower priority.

                The function returns a tuple containing information about the sampled game segments,
                including their positions within each segment and the time the batch was created.
            Arguments:
                - batch_size (:obj:`int`):
                    The number of samples to draw in this batch.

            Returns:
                - Tuple:
                    A tuple containing the following elements:
                    - game_segment_list: A list of the sampled game segments.
                    - pos_in_game_segment_list: A list of indices representing the position of each transition
                    within its corresponding game segment.
                    - batch_index_list: The indices of the sampled game segments in the replay buffer.
                    - make_time: A list of timestamps (set to `0` in this implementation) indicating when
                    the batch was created.

            Key Details:
                1. **Priority Sampling**:
                Game segments are sampled based on a probability distribution calculated using
                the `reanalyze_time` of each segment. Segments that have been reanalyzed more frequently
                are less likely to be selected.
                2. **Segment Slicing**:
                Each selected game segment is sampled at regular intervals determined by the
                `num_unroll_steps` parameter. Up to `samples_per_segment` transitions are sampled
                from each selected segment.
                3. **Handling Extra Samples**:
                If the `batch_size` is not perfectly divisible by the number of samples per segment,
                additional segments are sampled to make up the difference.
                4. **Reanalyze Time Update**:
                The `reanalyze_time` attribute of each sampled game segment is incremented to reflect
                that it has been selected for reanalysis again.
            Raises:
                - ValueError:
                    If the `game_segment_length` is too small to accommodate the `num_unroll_steps`.
            """
            train_sample_num = len(self.game_segment_buffer)
            if not 0 < self._cfg.reanalyze_partition <= 1:
                raise ValueError(
                    f'reanalyze_partition must be in (0, 1], got {self._cfg.reanalyze_partition}'
                )
            partition_segment_count = int(train_sample_num * self._cfg.reanalyze_partition)

            # Calculate the number of samples per segment
            samples_per_segment = self._cfg.game_segment_length // self._cfg.num_unroll_steps

            # Make sure that the batch size can be divided by the number of samples per segment
            if samples_per_segment == 0:
                raise ValueError("The game segment length is too small for num_unroll_steps.")

            segments_to_sample = int(np.ceil(batch_size / samples_per_segment))

            if partition_segment_count == 0:
                return ([], [], [], [], [])

            segment_lengths = [
                self._game_segment_transition_count(segment) for segment in self.game_segment_buffer
            ]
            segment_offsets = np.concatenate(([0], np.cumsum(segment_lengths, dtype=np.int64)))
            candidate_segment_indices = []
            candidate_valid_positions = {}
            priorities = np.asarray(self.game_pos_priorities)
            for segment_index in range(partition_segment_count):
                start, end = int(segment_offsets[segment_index]), int(segment_offsets[segment_index + 1])
                valid_positions = np.flatnonzero(
                    np.isfinite(priorities[start:end]) & (priorities[start:end] > 0)
                )
                if valid_positions.size:
                    candidate_segment_indices.append(segment_index)
                    candidate_valid_positions[segment_index] = valid_positions
            valid_sample_num = len(candidate_segment_indices)
            if valid_sample_num == 0:
                return ([], [], [], [], [])

            # We use the reanalyze_time in the game_segment_buffer to generate weights
            reanalyze_times = np.array([
                self.game_segment_buffer[index].reanalyze_time
                for index in candidate_segment_indices
            ])

            # Calculate weights: the larger the reanalyze_time, the smaller the weight (use exp(-reanalyze_time))
            base_decay_rate = 100
            # Add a small epsilon to avoid division by zero if valid_sample_num is 0
            decay_rate = base_decay_rate / (valid_sample_num + 1e-6)
            weights = np.exp(-decay_rate * reanalyze_times)

            # Normalize the weights to a probability distribution, handle case where sum is zero
            sum_weights = np.sum(weights)
            if sum_weights > 0:
                probabilities = weights / sum_weights
            else:
                # If all weights are zero, use a uniform distribution
                probabilities = np.ones(valid_sample_num) / valid_sample_num

            # Sample game segments according to the probabilities. Small buffers may contain fewer
            # eligible segments than requested; replacement is preferable to a scheduler-dependent
            # crash and still preserves the age-weighted distribution.
            selected_candidate_indices = np.random.choice(
                valid_sample_num,
                segments_to_sample,
                replace=segments_to_sample > valid_sample_num,
                p=probabilities,
            )
            selected_game_segments = np.asarray(candidate_segment_indices)[selected_candidate_indices]

            game_segment_list = []
            pos_in_game_segment_list = []
            batch_index_list = []
            sampled_target_ages = []
            current_train_iter = getattr(self, '_current_reanalyze_train_iter', None)
            remaining_roots = batch_size
            updated_segment_indices = set()
            for game_segment_idx in selected_game_segments:
                # =========================================================================
                # FIX: The line below is the source of the error and has been removed.
                # `game_segment_idx` is already a valid physical index for `game_segment_buffer`.
                # game_segment_idx -= self.base_idx 
                # =========================================================================
                game_segment = self.game_segment_buffer[game_segment_idx]

                if int(game_segment_idx) not in updated_segment_indices:
                    collection_train_iter = getattr(game_segment, 'collection_train_iter', None)
                    if current_train_iter is not None and collection_train_iter is not None:
                        sampled_target_ages.append(
                            max(0, int(current_train_iter) - int(collection_train_iter))
                        )
                    game_segment.reanalyze_time += 1
                    updated_segment_indices.add(int(game_segment_idx))

                # Refresh only roots admitted by the same validity mask used for learner sampling.
                # Evenly cover the segment rather than spending MCTS on zero-priority padding tails.
                valid_positions = candidate_valid_positions[int(game_segment_idx)]
                roots_from_segment = min(samples_per_segment, remaining_roots)
                selected_positions = valid_positions[
                    np.linspace(0, len(valid_positions) - 1, roots_from_segment, dtype=np.int64)
                ]
                for pos_in_game_segment in selected_positions:
                    game_segment_list.append(game_segment)
                    pos_in_game_segment_list.append(int(pos_in_game_segment))
                    # NOTE: We should append the physical index here, as it corresponds to the sampled segment.
                    batch_index_list.append(game_segment_idx)
                remaining_roots -= roots_from_segment

            if remaining_roots != 0 or len(batch_index_list) != batch_size:
                raise RuntimeError(
                    f'Reanalysis sampler produced {len(batch_index_list)} roots for requested batch {batch_size}'
                )

            # Set the make_time for each sample (set to 0 for now, but can be the actual time if needed).
            make_time = [0. for _ in range(len(batch_index_list))]

            orig_data = (game_segment_list, pos_in_game_segment_list, batch_index_list, [], make_time)
            self._latest_reanalysis_diagnostics = {
                'reanalyze/target_age_mean': (
                    float(np.mean(sampled_target_ages)) if sampled_target_ages else 0.0
                ),
                'reanalyze/roots_refreshed': float(len(batch_index_list)),
            }
            return orig_data

    def _sample_orig_reanalyze_data(self, batch_size: int) -> Tuple:
        """
        Overview:
            sample orig_data that contains:
                game_segment_list: a list of game segments
                pos_in_game_segment_list: transition index in game (relative index)
                batch_index_list: the index of start transition of sampled minibatch in replay buffer
                weights_list: the weight concerning the priority
                make_time: the time the batch is made (for correctly updating replay buffer when data is deleted)
        Arguments:
            - batch_size (:obj:`int`): batch size
            - beta: float the parameter in PER for calculating the priority
        """
        segment_length = (self.get_num_of_transitions()//2000)
        assert self._beta > 0
        num_of_transitions = self.get_num_of_transitions()
        sample_points = num_of_transitions // segment_length

        batch_index_list = np.random.choice(2000, batch_size, replace=False)

        if self._cfg.reanalyze_outdated is True:
            # NOTE: used in reanalyze part
            batch_index_list.sort()

        # TODO(xcy): use weighted sample
        game_segment_list = []
        pos_in_game_segment_list = []

        for idx in batch_index_list:
            game_segment_idx, pos_in_game_segment = self.game_segment_game_pos_look_up[idx*segment_length]
            game_segment_idx -= self.base_idx
            game_segment = self.game_segment_buffer[game_segment_idx]

            game_segment_list.append(game_segment)
            pos_in_game_segment_list.append(pos_in_game_segment)

        make_time = [time.time() for _ in range(len(batch_index_list))]

        orig_data = (game_segment_list, pos_in_game_segment_list, batch_index_list, [], make_time)
        return orig_data

    def _sample_orig_data_episode(self, batch_size: int) -> Tuple:
        """
        Overview:
            Sample original data for a training batch, which includes:
                - game_segment_list: A list of game segments.
                - pos_in_game_segment_list: Indices of transitions within the game segments.
                - batch_index_list: Indices of the start transitions of the sampled mini-batch in the replay buffer.
                - weights_list: Weights for each sampled transition, used for prioritization.
                - make_time: Timestamps indicating when the batch was created (useful for managing replay buffer updates).
        Arguments:
            - batch_size (:obj:`int`): The number of samples to draw for the batch.
            - beta (:obj:`float`): Parameter for Prioritized Experience Replay (PER) that adjusts the importance of samples.
        """
        assert self._beta > 0, "Beta must be greater than zero."

        num_of_transitions = self.get_num_of_transitions()

        if not self._cfg.use_priority:
            self.game_pos_priorities = np.ones_like(self.game_pos_priorities)

        # Add a small constant for numerical stability
        probs = self.game_pos_priorities ** self._alpha + 1e-6
        probs /= probs.sum()

        # Sample game segment indices
        num_of_game_segments = self.get_num_of_game_segments()
        batch_episode_index_list = np.random.choice(num_of_game_segments, batch_size, replace=False)

        if self._cfg.reanalyze_outdated:
            # Sort for consistency when reanalyzing
            batch_episode_index_list.sort()

        batch_index_list = batch_episode_index_list * self._cfg.game_segment_length

        # Calculate weights for the sampled transitions
        weights_list = (num_of_transitions * probs[batch_index_list]) ** (-self._beta)
        weights_list /= weights_list.max()

        game_segment_list = []
        pos_in_game_segment_list = []

        # Collect game segments and their initial positions
        for episode_index in batch_episode_index_list:
            game_segment = self.game_segment_buffer[episode_index]
            game_segment_list.append(game_segment)
            pos_in_game_segment_list.append(0)  # Starting position in game segments

        # Record the time when the batch is created
        make_time = [time.time() for _ in range(len(batch_episode_index_list))]

        orig_data = (game_segment_list, pos_in_game_segment_list, batch_index_list, weights_list, make_time)
        return orig_data

    def _preprocess_to_play_and_action_mask(
            self, game_segment_batch_size, to_play_segment, action_mask_segment, pos_in_game_segment_list, unroll_steps = None
    ):
        """
        Overview:
            prepare the to_play and action_mask for the target obs in ``value_obs_list``
                - to_play: {list: game_segment_batch_size * (num_unroll_steps+1)}
                - action_mask: {list: game_segment_batch_size * (num_unroll_steps+1)}
        """
        unroll_steps = unroll_steps if unroll_steps is not None else self._cfg.num_unroll_steps

        to_play = []
        for bs in range(game_segment_batch_size):
            to_play_tmp = list(
                to_play_segment[bs][pos_in_game_segment_list[bs]:pos_in_game_segment_list[bs] +
                                                                 unroll_steps + 1]
            )
            if len(to_play_tmp) < unroll_steps + 1:
                # NOTE: the effective to play index is {1,2}, for null padding data, we set to_play=-1
                to_play_tmp += [-1 for _ in range(unroll_steps + 1 - len(to_play_tmp))]
            to_play.append(to_play_tmp)
        to_play = sum(to_play, [])

        if self._cfg.model.continuous_action_space is True:
            # when the action space of the environment is continuous, action_mask[:] is None.
            return to_play, None

        action_mask = []
        for bs in range(game_segment_batch_size):
            action_mask_tmp = list(
                action_mask_segment[bs][pos_in_game_segment_list[bs]:pos_in_game_segment_list[bs] +
                                                                     unroll_steps + 1]
            )
            if len(action_mask_tmp) < unroll_steps + 1:
                action_mask_tmp += [
                    list(np.ones(self._cfg.model.action_space_size, dtype=np.int8))
                    for _ in range(unroll_steps + 1 - len(action_mask_tmp))
                ]
            action_mask.append(action_mask_tmp)
        action_mask = to_list(action_mask)
        action_mask = sum(action_mask, [])

        return to_play, action_mask

    @abstractmethod
    def _prepare_reward_value_context(
            self, batch_index_list: List[str], game_segment_list: List[Any], pos_in_game_segment_list: List[Any],
            total_transitions: int
    ) -> List[Any]:
        """
        Overview:
            prepare the context of rewards and values for calculating TD value target in reanalyzing part.
        Arguments:
            - batch_index_list (:obj:`list`): the index of start transition of sampled minibatch in replay buffer
            - game_segment_list (:obj:`list`): list of game segments
            - pos_in_game_segment_list (:obj:`list`): list of transition index in game_segment
            - total_transitions (:obj:`int`): number of collected transitions
        Returns:
            - reward_value_context (:obj:`list`): value_obs_lst, value_mask, state_index_lst, rewards_lst, game_segment_lens,
              td_steps_lst, action_mask_segment, to_play_segment
        """
        pass

    @abstractmethod
    def _prepare_policy_non_reanalyzed_context(
            self, batch_index_list: List[int], game_segment_list: List[Any], pos_in_game_segment_list: List[int]
    ) -> List[Any]:
        """
        Overview:
            prepare the context of policies for calculating policy target in non-reanalyzing part, just return the policy in self-play
        Arguments:
            - batch_index_list (:obj:`list`): the index of start transition of sampled minibatch in replay buffer
            - game_segment_list (:obj:`list`): list of game segments
            - pos_in_game_segment_list (:obj:`list`): list transition index in game
        Returns:
            - policy_non_re_context (:obj:`list`): state_index_lst, child_visits, game_segment_lens, action_mask_segment, to_play_segment
        """
        pass

    @abstractmethod
    def _prepare_policy_reanalyzed_context(
            self, batch_index_list: List[str], game_segment_list: List[Any], pos_in_game_segment_list: List[str]
    ) -> List[Any]:
        """
        Overview:
            prepare the context of policies for calculating policy target in reanalyzing part.
        Arguments:
            - batch_index_list (:obj:'list'): start transition index in the replay buffer
            - game_segment_list (:obj:'list'): list of game segments
            - pos_in_game_segment_list (:obj:'list'): position of transition index in one game history
        Returns:
            - policy_re_context (:obj:`list`): policy_obs_lst, policy_mask, state_index_lst, indices,
              child_visits, game_segment_lens, action_mask_segment, to_play_segment
        """
        pass

    @abstractmethod
    def _compute_target_reward_value(self, reward_value_context: List[Any], model: Any) -> List[np.ndarray]:
        """
        Overview:
            prepare reward and value targets from the context of rewards and values.
        Arguments:
            - reward_value_context (:obj:'list'): the reward value context
            - model (:obj:'torch.tensor'):model of the target model
        Returns:
            - batch_value_prefixs (:obj:'np.ndarray): batch of value prefix
            - batch_target_values (:obj:'np.ndarray): batch of value estimation
        """
        pass

    @abstractmethod
    def _compute_target_policy_reanalyzed(self, policy_re_context: List[Any], model: Any) -> np.ndarray:
        """
        Overview:
            prepare policy targets from the reanalyzed context of policies
        Arguments:
            - policy_re_context (:obj:`List`): List of policy context to reanalyzed
        Returns:
            - batch_target_policies_re
        """
        pass

    @abstractmethod
    def _compute_target_policy_non_reanalyzed(
            self, policy_non_re_context: List[Any], policy_shape: Optional[int]
    ) -> np.ndarray:
        """
        Overview:
            prepare policy targets from the non-reanalyzed context of policies
        Arguments:
            - policy_non_re_context (:obj:`List`): List containing:
                - pos_in_game_segment_list
                - child_visits
                - game_segment_lens
                - action_mask_segment
                - to_play_segment
        Returns:
            - batch_target_policies_non_re
        """
        pass

    @abstractmethod
    def update_priority(
            self, train_data: Optional[List[Optional[np.ndarray]]], batch_priorities: Optional[Any]
    ) -> None:
        """
        Overview:
            Update the priority of training data.
        Arguments:
            - train_data (:obj:`Optional[List[Optional[np.ndarray]]]`): training data to be updated priority.
            - batch_priorities (:obj:`batch_priorities`): priorities to update to.
        """
        pass

    def push_game_segments(self, data_and_meta: Any) -> None:
        """
        Overview:
            Push game_segments data and it's meta information into buffer.
            Save a game segment
        Arguments:
            - data_and_meta
                - data (:obj:`Any`): The data (game segments) which will be pushed into buffer.
                - meta (:obj:`dict`): Meta information, e.g. priority, count, staleness.
        """
        data, meta = data_and_meta
        for (data_game, meta_game) in zip(data, meta):
            self._push_game_segment(data_game, meta_game)

    def _game_segment_transition_count(self, data: Any) -> int:
        """Return real transitions, excluding bootstrap padding."""
        valid_transition_count = int(getattr(data, 'valid_transition_count', 0))
        if valid_transition_count <= 0:
            try:
                valid_transition_count = len(data.action_segment)
            except (AttributeError, TypeError):
                valid_transition_count = len(data)
        return min(valid_transition_count, self._cfg.game_segment_length)

    def _td_bootstrap_state_count(self, segment):
        """Exclusive upper bound on usable bootstrap state indices."""
        if (not getattr(self._cfg, 'replay_boundary_targets', False)
                or getattr(self._cfg, 'action_type', None) != 'fixed_action_space'
                or not hasattr(segment, 'replay_tail_terminal')
                or segment.replay_tail_terminal or getattr(self._cfg, 'use_root_value', False)):
            return len(segment)
        # N observed transitions can provide N+1 network inputs. The last
        # one has no outgoing search statistics, but can supply V at a cut.
        return min(len(segment.action_segment) + 1, len(segment.reward_segment) + 1,
                   max(0, len(segment.obs_segment) - segment.frame_stack_num + 1))

    def _push_game_segment(self, data: Any, meta: Optional[dict] = None) -> None:
        """
        Overview:
            Push data and it's meta information in buffer.
            Save a game segment.
        Arguments:
            - data (:obj:`Any`): The data (a game segment) which will be pushed into buffer.
            - meta (:obj:`dict`): Meta information, e.g. priority, count, staleness.
                - done (:obj:`bool`): whether the game is finished.
                - unroll_plus_td_steps (:obj:`int`): if the game is not finished, we only save the transitions that can be computed
                - priorities (:obj:`list`): the priorities corresponding to the transitions in the game history
        Returns:
            - buffered_data (:obj:`BufferedData`): The pushed data.
        """
        data_length = self._game_segment_transition_count(data)

        if meta['done']:
            self.num_of_collected_episodes += 1
        if (self._cfg.get('replay_boundary_targets', False) and self._cfg.action_type == 'fixed_action_space'
                and hasattr(data, 'replay_tail_terminal')):
            # A target at t needs the stored state at t+td, unless the actual
            # episode ends first. Lookahead transitions are never replay roots.
            valid_len = data_length if data.replay_tail_terminal else min(
                data_length, max(0, self._td_bootstrap_state_count(data) - self._cfg.td_steps)
            )
            data.sampleable_root_count = valid_len
        elif meta['done']:
            valid_len = data_length
        else:
            valid_len = max(0, data_length - meta['unroll_plus_td_steps'])
            # print(f'valid_len is {valid_len}')

        if meta['priorities'] is None:
            max_prio = self.game_pos_priorities.max() if len(self.game_pos_priorities) else 1
            if max_prio <= 0:
                max_prio = 1
            
            # if no 'priorities' provided, set the valid part of the new-added game history the max_prio
            self.game_pos_priorities = np.concatenate((self.game_pos_priorities, [max_prio for _ in range(valid_len)] + [0. for _ in range(valid_len, data_length)]))
        else:
            assert data_length == len(meta['priorities']), (
                'priorities must match real game transitions: '
                f'data_length={data_length}, priorities_length={len(meta["priorities"])}, '
                f'action_length={len(data.action_segment)}, '
                f'valid_transition_count={getattr(data, "valid_transition_count", None)}'
            )
            priorities = meta['priorities'].copy().reshape(-1)
            priorities[valid_len:data_length] = 0.
            self.game_pos_priorities = np.concatenate((self.game_pos_priorities, priorities))

        self.game_segment_buffer.append(data)
        self.game_segment_game_pos_look_up += [
            (self.base_idx + len(self.game_segment_buffer) - 1, step_pos) for step_pos in range(data_length)
        ]
        # print(f'potioritys is {self.game_pos_priorities}')
        # print(f'num of transitions is {len(self.game_segment_game_pos_look_up)}')

    def remove_oldest_data_to_fit(self) -> None:
        """
        Overview:
            remove some oldest data if the replay buffer is full.
        """
        if isinstance(self._cfg.batch_size, int):
            assert self.replay_buffer_size > self._cfg.batch_size, "replay buffer size should be larger than batch size"
        nums_of_game_segments = self.get_num_of_game_segments()
        total_transition = self.get_num_of_transitions()
        if total_transition > self.replay_buffer_size:
            index = 0
            for i in range(nums_of_game_segments):
                length_data = self._game_segment_transition_count(self.game_segment_buffer[i])
                total_transition -= length_data
                if total_transition <= self.replay_buffer_size * self.keep_ratio:
                    # find the max game_segment index to keep in the buffer
                    index = i
                    break
            if isinstance(self._cfg.batch_size, int):
                if total_transition >= self._cfg.batch_size:
                    self._remove(index + 1)
            else:
                try:
                    if total_transition >= self._cfg.batch_size[0]:
                        self._remove(index + 1)
                except Exception as e:
                    print(e)

    def _remove(self, excess_game_segment_index: List[int]) -> None:
        """
        Overview:
            delete game segments in index [0: excess_game_segment_index]
        Arguments:
            - excess_game_segment_index (:obj:`List[str]`): Index of data.
        """
        excess_game_positions = sum(
            self._game_segment_transition_count(game_segment)
            for game_segment in self.game_segment_buffer[:excess_game_segment_index]
        )
        del self.game_segment_buffer[:excess_game_segment_index]
        self.game_pos_priorities = self.game_pos_priorities[excess_game_positions:]
        del self.game_segment_game_pos_look_up[:excess_game_positions]
        self.base_idx += excess_game_segment_index
        self.clear_time = time.time()

    def get_num_of_episodes(self) -> int:
        # number of collected episodes
        return self.num_of_collected_episodes

    def get_num_of_game_segments(self) -> int:
        # num of game segments
        return len(self.game_segment_buffer)

    def get_num_of_transitions(self) -> int:
        # total number of transitions
        return len(self.game_segment_game_pos_look_up)

    def get_num_of_sampleable_transitions(self) -> int:
        """Return roots with complete targets; zero priority is reserved as the validity mask."""
        priorities = np.asarray(self.game_pos_priorities)
        return int(np.count_nonzero(np.isfinite(priorities) & (priorities > 0)))

    def get_replay_diagnostics(self) -> dict:
        priorities = np.asarray(self.game_pos_priorities, dtype=np.float64)
        if priorities.size == 0:
            return {
                'priority/mean': 0.0,
                'priority/max': 0.0,
                'priority/valid_ratio': 0.0,
            }
        valid = np.isfinite(priorities) & (priorities > 0)
        valid_priorities = priorities[valid]
        segment_lengths = [
            self._game_segment_transition_count(segment) for segment in self.game_segment_buffer
        ]
        return {
            'priority/mean': float(valid_priorities.mean()) if valid_priorities.size else 0.0,
            'priority/max': float(valid_priorities.max()) if valid_priorities.size else 0.0,
            'priority/valid_ratio': float(valid.mean()),
            'segment/length_actual': float(np.mean(segment_lengths)) if segment_lengths else 0.0,
            'segment/valid_ratio': float(valid.mean()),
            'segment/bootstrap_context_len': float(
                getattr(self, '_latest_bootstrap_context_len', 0.0)
            ),
        }

    def __repr__(self):
        return f'current buffer statistics is: num_of_all_collected_episodes: {self.num_of_collected_episodes}, num of game segments: {len(self.game_segment_buffer)}, number of transitions: {len(self.game_segment_game_pos_look_up)}'
