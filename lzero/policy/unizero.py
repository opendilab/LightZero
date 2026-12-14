import copy
import logging
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from ding.model import model_wrap
from ding.utils import POLICY_REGISTRY
from lzero.mcts import UniZeroMCTSCtree as MCTSCtree
from lzero.model import ImageTransforms
from lzero.policy import (DiscreteSupport, InverseScalarTransform,
                          mz_network_output_unpack, phi_transform, prepare_obs,
                          prepare_obs_stack_for_unizero, scalar_transform,
                          select_action, to_torch_float_tensor)
from lzero.policy.head_clip_manager import (HeadClipConfig, HeadClipManager,
                                            create_head_clip_manager_from_dict)
from lzero.policy.muzero import MuZeroPolicy
from lzero.policy.target_smoothing import scalar_smoothing_eps
from lzero.policy.utils import initialize_pad_batch
from torch.nn.utils.convert_parameters import (parameters_to_vector,
                                               vector_to_parameters)

from .utils import configure_optimizers_nanogpt


DEFAULT_TB_METRIC_FILTER = {
    metric_name: True for metric_name in (
        'loss/total', 'loss/policy', 'loss/value', 'loss/reward',
        'priority/mean', 'priority/max', 'priority/valid_ratio',
        'reanalyze/count', 'reanalyze/freq_actual', 'reanalyze/target_age_mean',
        'simulation/depth_mean', 'simulation/value_mean', 'simulation/policy_entropy',
        'segment/length_actual', 'segment/valid_ratio', 'segment/bootstrap_context_len',
        'grad_norm', 'lr', 'param_norm', 'weight_decay',
        'grad/clip_encoder_scale', 'grad/clip_non_encoder_scale',
        'grad/encoder_pre_clip_norm', 'grad/non_encoder_pre_clip_norm',
        'eval/mean_return', 'eval/max_return', 'eval/episode_length',
    )
}


def representation_health_metrics(x: torch.Tensor, near_constant_threshold: float = 1e-3) -> Dict[str, float]:
    """Measure representation diversity across samples/tokens, per feature.

    The standard deviation of token L2 norms is not a collapse metric after
    LayerNorm: every token is expected to have norm close to ``sqrt(embed_dim)``.
    Collapse instead means that individual feature coordinates stop varying
    across the batch/time population.
    """
    if x.ndim < 2 or x.shape[-1] == 0:
        raise ValueError(f"Expected [..., feature_dim] tensor, got shape {tuple(x.shape)}")
    flattened = x.detach().float().reshape(-1, x.shape[-1])
    feature_std = flattened.std(dim=0, unbiased=False)
    return {
        'activation/x_token/feature_std_mean': feature_std.mean().item(),
        'activation/x_token/feature_std_min': feature_std.min().item(),
        'activation/x_token/near_constant_fraction': (feature_std < near_constant_threshold).float().mean().item(),
    }


def should_run_periodic_monitor(train_iter: int, frequency: int, last_check_iter: int) -> bool:
    """Run once after policy construction/resume, then at configured iteration boundaries."""
    return frequency > 0 and (last_check_iter < 0 or train_iter % frequency == 0)


def replay_distribution_metrics(weights: torch.Tensor, value_priority: torch.Tensor) -> Dict[str, float]:
    """Summarize PER importance weights and TD-error priorities without changing training.

    The normalized effective sample size (ESS) distinguishes a genuinely diverse, well-corrected
    prioritized batch from one whose gradient is dominated by a small number of samples.  Uniform
    replay should produce unit weights and ``ess_fraction=1``.
    """
    weights_flat = weights.detach().float().reshape(-1)
    priority_flat = value_priority.detach().float().reshape(-1)
    if weights_flat.numel() == 0 or priority_flat.numel() == 0:
        raise ValueError('Replay diagnostics require non-empty weights and value priorities')
    weight_square_sum = weights_flat.square().sum().clamp_min(torch.finfo(weights_flat.dtype).tiny)
    ess_fraction = weights_flat.sum().square() / (weights_flat.numel() * weight_square_sum)
    return {
        'replay/is_weight_mean': weights_flat.mean().item(),
        'replay/is_weight_std': weights_flat.std(unbiased=False).item(),
        'replay/is_weight_min': weights_flat.min().item(),
        'replay/is_weight_max': weights_flat.max().item(),
        'replay/is_weight_ess_fraction': ess_fraction.item(),
        'replay/value_priority_mean': priority_flat.mean().item(),
        'replay/value_priority_std': priority_flat.std(unbiased=False).item(),
        'replay/value_priority_min': priority_flat.min().item(),
        'replay/value_priority_max': priority_flat.max().item(),
    }


def replay_sample_age_metrics(
        indices: np.ndarray, num_transitions: int, capacity: int
) -> Dict[str, float]:
    """Describe where a sampled minibatch lies in the oldest-to-newest replay order."""
    num_transitions, capacity = int(num_transitions), int(capacity)
    if num_transitions <= 0 or capacity <= 0:
        raise ValueError('num_transitions and capacity must be positive')
    positions = np.asarray(indices, dtype=np.float64).reshape(-1)
    if positions.size == 0:
        raise ValueError('indices must not be empty')
    denominator = max(num_transitions - 1, 1)
    relative_position = np.clip(positions / denominator, 0., 1.)
    age_fraction = 1. - relative_position
    return {
        'replay/buffer_fill_fraction': float(min(num_transitions / capacity, 1.)),
        'replay/sample_age_fraction_mean': float(age_fraction.mean()),
        'replay/sample_age_fraction_std': float(age_fraction.std()),
        'replay/sample_oldest_quarter_fraction': float((relative_position < 0.25).mean()),
        'replay/sample_newest_quarter_fraction': float((relative_position >= 0.75).mean()),
    }


def value_calibration_metrics(
        predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> Dict[str, float]:
    """Return detached value-target calibration statistics over valid replay steps."""
    valid = mask.bool()
    predicted = predictions.detach().float()[valid]
    target = targets.detach().float()[valid]
    if predicted.numel() == 0:
        return {
            key: 0.0 for key in (
                'value_calibration/pred_mean', 'value_calibration/pred_std',
                'value_calibration/target_mean', 'value_calibration/target_std',
                'value_calibration/bias', 'value_calibration/mae',
                'value_calibration/rmse', 'value_calibration/correlation',
            )
        }
    error = predicted - target
    pred_centered = predicted - predicted.mean()
    target_centered = target - target.mean()
    denominator = pred_centered.square().sum().sqrt() * target_centered.square().sum().sqrt()
    correlation = (
        (pred_centered * target_centered).sum() / denominator
        if denominator > 0 else predicted.new_tensor(0.)
    )
    return {
        'value_calibration/pred_mean': predicted.mean().item(),
        'value_calibration/pred_std': predicted.std(unbiased=False).item(),
        'value_calibration/target_mean': target.mean().item(),
        'value_calibration/target_std': target.std(unbiased=False).item(),
        'value_calibration/bias': error.mean().item(),
        'value_calibration/mae': error.abs().mean().item(),
        'value_calibration/rmse': error.square().mean().sqrt().item(),
        'value_calibration/correlation': correlation.item(),
    }


def gradient_clip_metrics(total_norm: float, max_norm: float) -> Dict[str, float]:
    """Mirror ``clip_grad_norm_`` scaling as float-only learner diagnostics."""
    total_norm, max_norm = float(total_norm), float(max_norm)
    if max_norm <= 0:
        raise ValueError('max_norm must be positive')
    scale = min(1., max_norm / (total_norm + 1e-6))
    return {
        'grad/clip_threshold': max_norm,
        'grad/clip_applied': float(total_norm > max_norm),
        'grad/clip_scale': float(scale),
        'grad/world_model_post_clip_norm': float(total_norm * scale),
    }


def clip_unizero_gradients(
        world_model: torch.nn.Module,
        max_norm: float,
        mode: str = 'global',
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Clip gradients without letting an augmentation-heavy encoder starve planning heads."""
    if max_norm <= 0:
        raise ValueError(f'max_norm must be positive, got {max_norm}')
    if mode not in {'global', 'separate_encoder'}:
        raise ValueError(f"Unsupported grad_clip_mode {mode!r}")

    all_parameters = [
        parameter for parameter in world_model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if mode == 'global':
        total_norm = torch.nn.utils.clip_grad_norm_(all_parameters, max_norm)
        return total_norm, {}

    encoder_ids = {
        id(parameter) for parameter in world_model.tokenizer.encoder.parameters()
        if parameter.requires_grad
    }
    encoder_parameters = [parameter for parameter in all_parameters if id(parameter) in encoder_ids]
    remaining_parameters = [parameter for parameter in all_parameters if id(parameter) not in encoder_ids]
    reference = all_parameters[0] if all_parameters else next(world_model.parameters())

    def clip_group(parameters):
        if not parameters:
            return reference.new_tensor(0.)
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    encoder_norm = clip_group(encoder_parameters)
    remaining_norm = clip_group(remaining_parameters)
    total_norm = torch.sqrt(encoder_norm.float().square() + remaining_norm.float().square())
    post_clip_norm = torch.sqrt(
        encoder_norm.float().clamp_max(max_norm).square()
        + remaining_norm.float().clamp_max(max_norm).square()
    )
    details = {
        'grad/clip_scale': min(1., float(post_clip_norm) / (float(total_norm) + 1e-6)),
        'grad/world_model_post_clip_norm': float(post_clip_norm),
        'grad/clip_encoder_scale': min(1., max_norm / (float(encoder_norm) + 1e-6)),
        'grad/clip_non_encoder_scale': min(1., max_norm / (float(remaining_norm) + 1e-6)),
        'grad/encoder_pre_clip_norm': float(encoder_norm),
        'grad/non_encoder_pre_clip_norm': float(remaining_norm),
    }
    return total_norm, details


def search_exploration_metrics(
        policy_logits: np.ndarray, visit_counts: np.ndarray, temperature: float
) -> Dict[str, float]:
    """Separate network-prior, raw-search, and action-sampling exploration."""
    logits = np.asarray(policy_logits, dtype=np.float64).reshape(-1)
    counts = np.asarray(visit_counts, dtype=np.float64).reshape(-1)
    if logits.size == 0 or logits.shape != counts.shape:
        raise ValueError('policy_logits and visit_counts must be non-empty with equal shape')
    if temperature <= 0:
        raise ValueError('temperature must be positive')

    logits = logits - logits.max()
    prior = np.exp(logits)
    prior /= prior.sum()
    raw_visit = counts / counts.sum() if counts.sum() > 0 else np.full_like(counts, 1. / counts.size)
    tempered = np.power(np.maximum(counts, 0.), 1. / temperature)
    tempered = tempered / tempered.sum() if tempered.sum() > 0 else np.full_like(counts, 1. / counts.size)

    def summarize(prefix: str, probabilities: np.ndarray) -> Dict[str, float]:
        entropy_nats = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)))
        return {
            f'exploration/{prefix}_entropy_nats': float(entropy_nats),
            f'exploration/{prefix}_effective_actions': float(np.exp(entropy_nats)),
            f'exploration/{prefix}_top1_probability': float(probabilities.max()),
        }

    metrics = {}
    metrics.update(summarize('prior', prior))
    metrics.update(summarize('raw_visit', raw_visit))
    metrics.update(summarize('sample', tempered))
    midpoint = 0.5 * (prior + raw_visit)
    js_divergence = 0.5 * np.sum(prior * np.log(np.maximum(prior / midpoint, 1e-12)))
    js_divergence += 0.5 * np.sum(raw_visit * np.log(np.maximum(raw_visit / midpoint, 1e-12)))
    metrics['exploration/prior_visit_js_divergence'] = float(js_divergence)
    return metrics


def component_gradient_norms(
        components: Dict[str, torch.Tensor], module_groups: Dict[str, torch.nn.Module]
) -> Dict[str, float]:
    """Measure loss-component gradient norms without mutating accumulated ``.grad`` tensors."""
    group_parameters = {
        name: [parameter for parameter in module.parameters() if parameter.requires_grad]
        for name, module in module_groups.items()
    }
    parameters, parameter_owner = [], []
    seen = set()
    for group_name, group_params in group_parameters.items():
        for parameter in group_params:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                parameters.append(parameter)
                parameter_owner.append(group_name)

    metrics = {}
    for component_name, component in components.items():
        if not component.requires_grad or not parameters:
            for group_name in group_parameters:
                metrics[f'grad_component/{component_name}/{group_name}'] = 0.
            metrics[f'grad_component/{component_name}/_tracked_total_norm'] = 0.
            continue
        gradients = torch.autograd.grad(
            component, parameters, retain_graph=True, allow_unused=True
        )
        squared_by_group = {name: 0. for name in group_parameters}
        for group_name, gradient in zip(parameter_owner, gradients):
            if gradient is not None:
                squared_by_group[group_name] += gradient.detach().float().square().sum().item()
        for group_name, squared_norm in squared_by_group.items():
            metrics[f'grad_component/{component_name}/{group_name}'] = float(np.sqrt(squared_norm))
        metrics[f'grad_component/{component_name}/_tracked_total_norm'] = float(
            np.sqrt(sum(squared_by_group.values()))
        )
    return metrics


def encoder_clip_metrics(
        threshold: float,
        applied: bool,
        apply_count: int,
        scale_factor: float,
        max_latent_norm: float,
) -> Dict[str, float]:
    """Return encoder-clip diagnostics using DI-engine's float scalar contract."""
    return {
        'encoder_clip/enabled': float(threshold > 0),
        'encoder_clip/applied': float(applied),
        'encoder_clip/apply_count': float(apply_count),
        'encoder_clip/scale_factor': float(scale_factor),
        'encoder_clip/max_latent_norm': float(max_latent_norm),
        'encoder_clip/threshold': float(threshold),
    }


def scale_module_weights_vectorized(module: torch.nn.Module, scale_factor: float):
    """
    Efficiently scale all weights of a module using vectorized operations.
    """
    if not (0.0 < scale_factor < 1.0):
        return  # Do nothing if the scaling factor is invalid
    
    trainable_params = [p for p in module.parameters() if p.requires_grad]
    if not trainable_params:
        return

    # 1. Flatten all parameters of the module into a single vector
    params_vec = parameters_to_vector(trainable_params)

    # 2. Perform multiplication operation on this vector
    params_vec.data.mul_(scale_factor)

    # 3. Copy the scaled vector back to the individual parameters of the module
    vector_to_parameters(params_vec, trainable_params)


def scale_encoder_final_norm(encoder: torch.nn.Module, scale_factor: float) -> bool:
    """
    Scale only the affine parameters of the encoder's final norm layer.

    The UniZero encoder ends with a LayerNorm (``final_norm``), so scaling *all* encoder weights is
    mostly a no-op for the output scale: any scaling applied to the conv/linear stack upstream of the
    final LayerNorm is normalized away, and only the LayerNorm's own affine parameters actually change
    the output norm. Scaling just those parameters achieves the intended latent-norm clip directly and
    leaves the rest of the encoder untouched.

    Returns:
        - bool: True if the final-norm affine parameters were scaled, False if the encoder has no
          trainable final-norm parameters (caller should fall back to full-module scaling).
    """
    if not (0.0 < scale_factor < 1.0):
        return True  # Treat an invalid scaling factor as "nothing to do" and skip the fallback.
    final_norm = getattr(encoder, 'final_norm', None)
    if final_norm is None:
        return False
    norm_params = [p for p in final_norm.parameters() if p.requires_grad]
    if not norm_params:
        return False
    with torch.no_grad():
        for p in norm_params:
            p.mul_(scale_factor)
    return True


def apply_per_sample_is_weights(weights, losses, per_sample_policy_loss, scalar_total_loss):
    """
    Compute the importance-sampling-weighted total loss.

    When the world model returns per-sample loss components ([B] tensors in
    ``losses.intermediate_losses``, discrete action space only), rebuild the total loss per sample so
    that the per-sample IS weights from the replay buffer are actually applied. Otherwise fall back to
    the legacy scalar path ``(weights * scalar_total_loss).mean()``.

    Arguments:
        - weights (:obj:`torch.Tensor`): [B] per-sample IS weights from the replay buffer.
        - losses (:obj:`LossWithIntermediateLosses`): loss container returned by the world model.
        - per_sample_policy_loss (:obj:`Optional[torch.Tensor]`): [B] per-sample policy loss to use
          (allows the caller to substitute the adaptive-entropy-weight variant); None forces fallback.
        - scalar_total_loss (:obj:`torch.Tensor`): batch-level scalar total loss for the fallback path.
    """
    per_sample_loss_obs = losses.intermediate_losses.get('per_sample_loss_obs', None)
    if per_sample_loss_obs is None or per_sample_policy_loss is None:
        return (weights * scalar_total_loss).mean()
    per_sample_total_loss = (
        losses.obs_loss_weight * per_sample_loss_obs
        + losses.reward_loss_weight * losses.intermediate_losses['per_sample_loss_rewards']
        + losses.value_loss_weight * losses.intermediate_losses['per_sample_loss_value']
        + losses.policy_loss_weight * per_sample_policy_loss
    )
    # Auxiliary regularizers are not part of the prioritized signal; add them unweighted.
    auxiliary_loss = (
        losses.latent_recon_loss_weight * losses.intermediate_losses['latent_recon_loss']
        + losses.perceptual_loss_weight * losses.intermediate_losses['perceptual_loss']
        + getattr(losses, 'open_loop_consistency_loss_weight', 0.)
        * losses.intermediate_losses.get('open_loop_consistency_loss', 0.)
        + getattr(losses, 'open_loop_recurrent_loss_weight', 0.)
        * losses.intermediate_losses.get('open_loop_recurrent_loss', 0.)
    )
    return (weights.reshape(-1) * per_sample_total_loss).mean() + auxiliary_loss


def augment_unizero_observation_sequence(image_transforms, obs_batch, obs_target_batch):
    """Apply one coherent image augmentation to the complete replay sequence.

    ``prepare_obs_stack_for_unizero`` separates the root observation from the
    following H target observations along the channel dimension. Applying the
    random crop/intensity transform to those tensors independently creates an
    artificial discontinuity on the first model transition. Concatenating
    before augmentation makes the root and every target frame share the same
    sampled transform while preserving the original tensor layout.
    """
    if obs_target_batch is None:
        return image_transforms.transform(obs_batch), None
    if obs_batch.ndim != obs_target_batch.ndim or obs_batch.shape[0] != obs_target_batch.shape[0]:
        raise ValueError(
            'UniZero augmentation requires root and target observations with '
            f'matching batch/rank, got {tuple(obs_batch.shape)} and {tuple(obs_target_batch.shape)}.'
        )
    root_channels = obs_batch.shape[1]
    augmented = image_transforms.transform(torch.cat((obs_batch, obs_target_batch), dim=1))
    return augmented[:, :root_channels], augmented[:, root_channels:]


def _augment_contextual_replay(image_transforms, obs_batch, obs_target_batch, prefix):
    """Apply the sampled rollout transform to the observed prefix of each item."""
    frames, actions, lengths = prefix
    width = int(lengths.max())
    rows, columns = np.nonzero(np.arange(width)[None, :] < lengths[:, None])
    rows = torch.as_tensor(rows, device=obs_batch.device)
    columns = torch.as_tensor(columns, device=obs_batch.device)
    padded = obs_batch.new_zeros((obs_batch.shape[0], width, *frames.shape[1:]))
    padded[rows, columns] = torch.as_tensor(frames, dtype=obs_batch.dtype, device=obs_batch.device)
    packed_root = torch.cat((obs_batch, padded.flatten(1, 2)), dim=1)
    roots_and_history, targets = augment_unizero_observation_sequence(image_transforms, packed_root, obs_target_batch)
    root_channels = obs_batch.shape[1]
    history = roots_and_history[:, root_channels:].unflatten(1, (width, frames.shape[1]))
    return roots_and_history[:, :root_channels], targets, (history[rows, columns], actions, lengths)


def resolve_eval_cache_env_offset(
        world_model_env_num: int,
        collector_env_num: int,
        evaluator_env_num: int,
        isolate_eval_cache: bool,
) -> int:
    """Validate cache capacity and return the evaluator namespace offset."""
    if not isolate_eval_cache:
        return 0
    required_env_num = int(collector_env_num) + int(evaluator_env_num)
    if int(world_model_env_num) < required_env_num:
        raise ValueError(
            'isolate_eval_cache=True requires world_model.env_num >= '
            f'collector_env_num + evaluator_env_num ({required_env_num}), '
            f'got {world_model_env_num}.'
        )
    return int(collector_env_num)


def apply_open_loop_recurrent_entropy_weight(
        recurrent_loss, fixed_policy_loss, policy_ce, policy_entropy, entropy_weight
):
    """Replace only the policy-entropy term inside an open-loop recurrent loss."""
    return recurrent_loss - fixed_policy_loss + policy_ce - entropy_weight * policy_entropy


def configure_optimizer_unizero(model, learning_rate, weight_decay, device_type, betas):
    """
    Configure optimizer with differentiated learning rates and weight decay for encoder/backbone/head of UniZero model.
    """
    # 1. Define parameters that need special handling
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

    # 2. Divide parameters into three groups: Transformer backbone, Tokenizer, and Heads
    transformer_params = {pn: p for pn, p in param_dict.items() if 'transformer' in pn}
    tokenizer_params = {pn: p for pn, p in param_dict.items() if 'tokenizer' in pn}

    # Head parameters are those that belong to neither transformer nor tokenizer
    head_params = {
        pn: p for pn, p in param_dict.items()
        if 'transformer' not in pn and 'tokenizer' not in pn
    }

    # 3. Set different optimizer parameters for each group (especially learning rate)
    #    We still use AdamW here, but with more reasonable learning rate settings
    optim_groups = [
        {
            'params': list(tokenizer_params.values()),
            'lr': learning_rate,  # Tokenizer uses base learning rate, e.g., 1e-4
            'weight_decay': weight_decay
        },
        {
            'params': list(transformer_params.values()),
            'lr': learning_rate,  # Tokenizer uses base learning rate, e.g., 1e-4
            'weight_decay': weight_decay
        },
        {
            'params': list(head_params.values()),
            'lr': learning_rate,  # Heads also use base learning rate, e.g., 1e-4
            'weight_decay': weight_decay

        }
    ]

    logging.info("--- Optimizer Groups ---")
    logging.info(f"Transformer LR: {learning_rate}")
    logging.info(f"Tokenizer/Heads LR: {learning_rate}")

    optimizer = torch.optim.AdamW(optim_groups, betas=betas)
    return optimizer

@POLICY_REGISTRY.register('unizero')
class UniZeroPolicy(MuZeroPolicy):
    """
    Overview:
        The policy class for UniZero, official implementation for paper UniZero: Generalized and Efficient Planning
        with Scalable LatentWorld Models. UniZero aims to enhance the planning capabilities of reinforcement learning agents
        by addressing the limitations found in MuZero-style algorithms, particularly in environments requiring the
        capture of long-term dependencies. More details can be found in https://arxiv.org/abs/2406.10667.
    """

    # The default_config for UniZero policy.
    config = dict(
        type='unizero',
        model=dict(
            # (str) The model type. For 1-dimensional vector obs, we use mlp model. For the image obs, we use conv model.
            model_type='conv',  # options={'mlp', 'conv'}
            # (bool) If True, the action space of the environment is continuous, otherwise discrete.
            continuous_action_space=False,
            # (tuple) The obs shape.
            observation_shape=(3, 64, 64),
            # (bool) Whether to use the self-supervised learning loss.
            self_supervised_learning_loss=True,
            # (bool) Whether to use discrete support to represent categorical distribution for value/reward/value_prefix.
            categorical_distribution=True,
            # (int) The image channel in image observation.
            image_channel=3,
            # (int) The number of frames to stack together.
            frame_stack_num=1,
            # (int) The number of res blocks in MuZero model.
            num_res_blocks=1,
            # (int) The number of channels of hidden states in MuZero model.
            num_channels=64,
            # (tuple) The range of supports used in categorical distribution.
            # These variables are only effective when ``model.categorical_distribution=True``.
            reward_support_range=(-50., 51., 1.),
            value_support_range=(-50., 51., 1.),
            # (bool) whether to learn bias in the last linear layer in value and policy head.
            bias=True,
            # (bool) whether to use res connection in dynamics.
            res_connection_in_dynamics=True,
            # (str) The type of normalization in MuZero model. Options are ['BN', 'LN']. Default to 'BN'.
            norm_type='BN',
            # (bool) Whether to analyze simulation normalization.
            analysis_sim_norm=False,
            # (int) The save interval of the model.
            learn=dict(learner=dict(hook=dict(save_ckpt_after_iter=10000, ), ), ),
            world_model_cfg=dict(
                # (str) The encoder type, e.g., 'resnet' or 'vit'.
                encoder_type='resnet',
                # (bool) If True, the action space of the environment is continuous, otherwise discrete.
                continuous_action_space=False,
                # (int) The number of tokens per block.
                tokens_per_block=2,
                # (int) The maximum number of blocks.
                max_blocks=10,
                # (int) The maximum number of tokens, calculated as tokens per block multiplied by max blocks.
                max_tokens=2 * 10,
                # (int) Online inference context length in tokens.  The default retains four
                # observation/action blocks; longer contexts (for example ctx5=10 tokens) are
                # experimental and must be enabled explicitly by an environment config.
                context_length=2 * 4,
                # (bool) Whether to use GRU gating mechanism.
                gru_gating=False,
                # (str) The device to be used for computation, e.g., 'cpu' or 'cuda'.
                device='cpu',
                # (bool) Whether to analyze simulation normalization.
                analysis_sim_norm=False,
                # (bool) Whether to analyze dormant ratio, average_weight_magnitude of net, effective_rank of latent.
                analysis_dormant_ratio_weight_rank=False,
                # (int) The shape of the action space.
                action_space_size=6,
                # (int) The size of the group, related to simulation normalization.
                group_size=8,  # NOTE: sim_norm
                # (str) The type of attention mechanism used. Options could be ['causal'].
                attention='causal',
                # (int) The number of layers in the model.
                num_layers=2,
                # (int) The number of attention heads.
                num_heads=8,
                # (int) The dimension of the embedding.
                embed_dim=768,
                # (float) The dropout probability for the embedding layer.
                embed_pdrop=0.1,
                # (float) The dropout probability for the residual connections.
                resid_pdrop=0.1,
                # (float) The dropout probability for the attention mechanism.
                attn_pdrop=0.1,
                # (int) The size of the support set for value and reward heads.
                support_size=101,
                # (int) The maximum size of the cache.
                max_cache_size=5000,
                # Decimal precision used for root-cache keys.  Zero keeps
                # exact-byte hashing; positive values absorb harmless
                # float32 re-encoding noise across variable-width batches.
                root_cache_key_round_decimals=0,
                # (bool) Whether to use the structured KVCacheManager instead of legacy dict pools.
                use_new_cache_manager=False,
                # (bool) Exact absolute-position cache repair modes. Both are opt-in because
                # they replay the retained token window when it rolls over.
                exact_kv_window_reset=False,
                rebuild_kv_window_from_tokens=False,
                # Search node identity includes its trajectory even when latents coincide.
                mcts_cache_by_node=False,
                replay_context_use_prediction_window=False,
                checkpoint_learner_context_heads=True,
                # (int) The number of environments.
                env_num=8,
                # (float) The weight of the latent reconstruction loss.
                latent_recon_loss_weight=0.,
                # (float) The weight of the perceptual loss.
                perceptual_loss_weight=0.,
                # (float) Optional differentiable open-loop consistency objective.  Keep all
                # open-loop training objectives disabled by default; experiments opt in by
                # supplying a positive weight.
                open_loop_consistency_loss_weight=0.,
                open_loop_recurrent_loss_weight=0.,
                # (int) Number of real replay transitions prepended before an optional open-loop
                # rollout.  Zero is the non-experimental single-root behavior.
                open_loop_prefix_transitions=0,
                # (float) The weight of the policy entropy loss.
                policy_entropy_weight=5e-3,
                # (str) The normalization type for the final layer in both the head and the encoder.
                # This option must be the same for both 'final_norm_option_in_head' and 'final_norm_option_in_encoder'.
                # Valid options are 'LayerNorm' and 'SimNorm'.
                # When set to 'LayerNorm', the 'predict_latent_loss_type' should be 'mse'.
                # When set to 'SimNorm', the 'predict_latent_loss_type' should be 'group_kl'.
                final_norm_option_in_head="LayerNorm",
                final_norm_option_in_encoder="LayerNorm",
                # (str) The type of loss function for predicting latent variables.
                # Options are 'mse' (Mean Squared Error) or 'group_kl' (Group Kullback-Leibler divergence).
                # This choice is dependent on the normalization method selected above.
                predict_latent_loss_type='mse',
                # (str) The type of observation. Options are ['image', 'vector'].
                obs_type='image',
                # (float) The discount factor for future rewards.
                gamma=1,
                # (float) The threshold for a dormant neuron.
                dormant_threshold=0.025,
                # (bool) Whether to use Rotary Position Embedding (RoPE) for relative position encoding.
                # If False, nn.Embedding is used for absolute position encoding.
                # For more details on RoPE, refer to the author's blog: https://spaces.ac.cn/archives/8265/
                # TODO: If you want to use rotary_emb in an environment, you need to include the timestep as a return key from the environment.
                rotary_emb=False,
                # (int) The base value for calculating RoPE angles. Commonly set to 10000.
                rope_theta=10000,
                # (int) The maximum sequence length for position encoding.
                max_seq_len=8192,
                # (int) The rank parameter for LoRA (Low-Rank Adaptation). Set to 0 to disable LoRA.
                lora_r=0,
                # (float) The alpha parameter for LoRA scaling.
                lora_alpha=1,
                # (float) The dropout probability for LoRA layers.
                lora_dropout=0.0,
                # Controls where to compute reconstruction loss: 'after_backbone', 'before_backbone', or None.
                #   - after_backbone: The reconstruction loss is computed after the encoded representation passes through the backbone.
	            #   - before_backbone: The reconstruction loss is computed directly on the encoded representation, without the backbone.
                decode_loss_mode=None,
                # (str/None) Task embedding option. Set to None to disable task-specific embeddings. Options are ['concat_task_embed', 'add_task_embed', 'register_task_embed'].
                # Please note that "register_task_embed" has not yet been fully tested.
                task_embed_option=None,
                # (bool) Whether to use task embeddings.
                use_task_embed=False,
                # TODO: optimize the following configs.
                # (bool) Whether to use normal head (standard prediction heads).
                use_normal_head=True,
                # (bool) Whether to use Soft Mixture-of-Experts (MoE) head.
                use_softmoe_head=False,
                # (bool) Whether to use Mixture-of-Experts (MoE) head.
                use_moe_head=False,
                # (bool) Whether to initialize selected output heads' last linear layer to zero.
                last_linear_layer_init_zero=True,
                # (list/None) Output heads to zero-init. None preserves the legacy behavior of zero-initializing all heads.
                zero_init_head_names=None,
                # (int) Number of experts in the MoE head.
                num_experts_in_moe_head=4,
                # (bool) Whether to use MoE in the transformer layers.
                moe_in_transformer=False,
                # (bool) Whether to use multiplicative MoE in the transformer layers.
                multiplication_moe_in_transformer=False,
                # (int) Number of shared experts in MoE.
                n_shared_experts=1,
                # (int) Number of experts to use per token in MoE.
                num_experts_per_tok=1,
                # (int) Total number of experts in the transformer MoE.
                num_experts_of_moe_in_transformer=8,
                # ****** Priority ******
                # (bool) Whether to use priority when sampling training data from the buffer.
                use_priority=False,
            ),
        ),
        # ****** common ******
        # (bool) Whether to use torch.compile for UniZero models.
        # It can be faster for static graphs, but UniZero training uses dynamic dictionaries and cache state,
        # so leaving it off avoids expensive compile/recompile overhead in online RL runs.
        torch_compile=False,
        # (bool) Whether to enable adaptive policy entropy weight (alpha)
        use_adaptive_entropy_weight=False,
        # (float) Learning rate for adaptive alpha optimizer
        adaptive_entropy_alpha_lr=1e-3,
        # (float or None) Explicit alpha for legacy checkpoints that did not persist log_alpha.
        # Ignored whenever the checkpoint contains an exact log_alpha value.
        legacy_resume_adaptive_alpha=None,
        # (float) Lower/upper bounds for adaptive entropy alpha. The lower bound must stay well below
        # typical Atari entropy weights so alpha can keep decaying when the target entropy anneals.
        adaptive_entropy_alpha_min=1e-4,
        adaptive_entropy_alpha_max=10.0,
        # (float) Target entropy ratio at the start of training (higher = more exploration)
        target_entropy_start_ratio=0.98,
        # (float) Target entropy ratio at the end of training (lower = more exploitation)
        target_entropy_end_ratio=0.05,
        # (int) Number of training steps to decay target entropy from start to end ratio
        target_entropy_decay_steps=500000,

        # ==================== START: Encoder-Clip Annealing Config ====================
        # Encoder latent-norm projection is experimental and disabled by default.  Enabling
        # annealing or setting a positive fixed threshold must be an explicit experiment choice.
        use_encoder_clip_annealing=False,
        # (str) Annealing type. Options: 'linear' or 'cosine'.
        encoder_clip_anneal_type='cosine',
        # (float) Starting clip value for annealing (looser in early training).
        encoder_clip_start_value=30.0,
        # (float) Ending clip value for annealing (stricter in later training).
        encoder_clip_end_value=10.0,
        # (int) Training iteration steps required to complete annealing from start to end value.
        encoder_clip_anneal_steps=100000,  # e.g., reach final value after 100k iterations
        # (float) Fixed latent norm clip threshold (used when encoder_clip_annealing is disabled).
        # A non-positive value disables the projection.
        latent_norm_clip_threshold=0.0,
        # ===================== END: Encoder-Clip Annealing Config =====================

        # ==================== START: Head-Clip Annealing Config ====================
        # NOTE: The usage and implementation of Head-Clip may need to be optimized
        # (bool) Whether to enable head-clip (dynamically clip head output range)
        use_head_clip=False,  # Disabled by default
        # Detailed Head-Clip configuration
        head_clip_config=dict(
            enabled=False,
            # Specify heads that need clipping (optional, defaults to empty list)
            enabled_heads=[],  # Example: ['policy', 'value', 'rewards']
            # Detailed configuration for each head (optional)
            head_configs={
                # 'policy': {
                #     'use_annealing': True,
                #     'anneal_type': 'cosine',  # 'cosine' or 'linear'
                #     'start_value': 30.0,      # Loose in early phase
                #     'end_value': 10.0,        # Strict in later phase
                #     'anneal_steps': 500000,
                # },
                # 'value': {
                #     'clip_threshold': 20.0,
                #     'use_annealing': False,
                # },
            },
            # Monitoring configuration
            monitor_freq=1,   # Check every iteration
            log_freq=1000,    # Print log every 1000 iterations
        ),
        # ===================== END: Head-Clip Annealing Config =====================

        # ==================== START: Policy Label Smoothing Config ====================
        # (float) Starting epsilon value for policy label smoothing (higher = more smoothing)
        policy_ls_eps_start=0.0,
        # (float) Ending epsilon value for policy label smoothing (lower = less smoothing)
        policy_ls_eps_end=0.0,
        # (int) Number of training steps to decay label smoothing epsilon from start to end
        policy_ls_eps_decay_steps=50000,
        
        # Legacy shared scalar-head setting. Uniform smoothing changes the decoded
        # scalar expectation, but removing it can destabilize value learning.
        label_smoothing_eps=0.1,
        scalar_label_smoothing_mode='uniform',
        reward_label_smoothing_eps=None,
        value_label_smoothing_eps=None,

        # (bool) Whether to use continuous (fixed) label smoothing throughout training
        use_continuous_label_smoothing=False,
        # (float) Fixed epsilon value for continuous label smoothing (only used when use_continuous_label_smoothing=True)
        continuous_ls_eps=0.05,
        # ===================== END: Policy Label Smoothing Config =====================

        # ==================== START: Learning Rate Scheduler Config ====================
        # (int) Total training iterations for cosine annealing LR scheduler (only used when cos_lr_scheduler=True)
        total_iterations=500000,
        # (float) Final learning rate for cosine annealing LR scheduler (only used when cos_lr_scheduler=True)
        final_learning_rate=4e-5,
        # ===================== END: Learning Rate Scheduler Config =====================

        # ==================== START: Monitoring Config ====================
        log_metric=False,
        tb_log_all=False,
        tb_metric_filter=DEFAULT_TB_METRIC_FILTER,
        # (int) Frequency of monitoring model parameter and gradient norms (in training iterations). Set to 0 to disable.
        monitor_norm_freq=5000,
        # (int) Frequency of loss-component x module gradient attribution. Zero disables it.
        gradient_diagnostic_freq=0,
        # (bool) Whether to enable enhanced policy monitoring (logits statistics, target policy entropy, etc.)
        use_enhanced_policy_monitoring=False,
        # ===================== END: Monitoring Config =====================

        # (bool) whether to use rnd model.
        use_rnd_model=False,
        # (bool) Whether to use multi-gpu training.
        multi_gpu=False,
        # (bool) Whether to enable the sampled-based algorithm (e.g. Sampled EfficientZero)
        # this variable is used in ``collector``.
        sampled_algo=False,
        # (bool) Whether to enable the gumbel-based algorithm (e.g. Gumbel Muzero)
        gumbel_algo=False,
        # (bool) Whether to use C++ MCTS in policy. If False, use Python implementation.
        mcts_ctree=True,
        # (bool) Whether to use cuda for network.
        cuda=True,
        # (int) The number of environments used in collecting data.
        collector_env_num=8,
        # (int) The number of environments used in evaluating policy.
        evaluator_env_num=3,
        # Keep collector/evaluator root-cache pools disjoint while sharing
        # model weights. This prevents a long eval episode from evicting an
        # in-flight collector root.
        isolate_eval_cache=False,
        # (str) The type of environment. Options are ['not_board_games', 'board_games'].
        env_type='not_board_games',
        # (str) The type of action space. Options are ['fixed_action_space', 'varied_action_space'].
        action_type='fixed_action_space',
        # (str) The type of battle mode. Options are ['play_with_bot_mode', 'self_play_mode'].
        battle_mode='play_with_bot_mode',
        # (bool) Whether to monitor extra statistics in tensorboard.
        monitor_extra_statistics=True,
        learner_replay_context=False,
        learner_transition_context=False,
        restore_collect_history=False,
        # (bool) Whether replay-policy reanalysis should seed each MCTS root from the same
        # short observation/action context used online. Opt-in to preserve legacy targets.
        contextual_reanalysis=False,
        # (bool) Whether TD bootstrap values should be evaluated from the exact rolling replay
        # history.  This changes target semantics and is therefore opt-in.
        bootstrap_value_context=False,
        # (bool) Whether to call torch.cuda.empty_cache() when resetting inference caches after each train epoch.
        empty_cuda_cache_on_cache_reset=True,
        # (int) The transition number of one ``GameSegment``.
        game_segment_length=400,
        # (bool) Whether to analyze simulation normalization.
        analysis_sim_norm=False,
        # (bool) Whether to use the pure policy to collect data.
        collect_with_pure_policy=False,
        # (int) The evaluation frequency.
        eval_freq=int(5e3),
        # (str) The sample type. Options are ['episode', 'transition'].
        sample_type='transition',
        # ****** observation ******
        # (bool) Whether to transform image to string to save memory.
        transform2string=False,
        # (bool) Whether to use gray scale image.
        gray_scale=False,
        # (bool) Whether to use data augmentation.
        use_augmentation=False,
        # (list) The style of augmentation.
        augmentation=['shift', 'intensity'],

        # ******* learn ******
        # (bool) Whether to ignore the done flag in the training data. Typically, this value is set to False.
        # However, for some environments with a fixed episode length, to ensure the accuracy of Q-value calculations,
        # we should set it to True to avoid the influence of the done flag.
        ignore_done=False,
        # Train fixed-action segment roots with observed TD lookahead or a known terminal boundary.
        replay_boundary_targets=False,
        # (int) How many updates(iterations) to train after collector's one collection.
        # Bigger "update_per_collect" means bigger off-policy.
        # collect data -> update policy-> collect data -> ...
        # For different env, we have different episode_length,
        # we usually set update_per_collect = collector_env_num * episode_length / batch_size * reuse_factor.
        # If we set update_per_collect=None, we will set update_per_collect = collected_transitions_num * cfg.policy.replay_ratio automatically.
        update_per_collect=None,
        # (float) The ratio of the collected data used for training. Only effective when ``update_per_collect`` is not None.
        replay_ratio=0.25,
        # (int) Minibatch size for one gradient descent.
        batch_size=256,
        # (str) Optimizer for training policy network.
        optim_type='AdamW',
        # (float) Learning rate for training policy network. Initial lr for manually decay schedule.
        learning_rate=0.0001,
        # (int) Frequency of hard target network update.
        target_update_freq=100,
        # (int) Frequency of soft target network update.
        target_update_theta=0.05,
        # (int) Frequency of target network update.
        target_update_freq_for_intrinsic_reward=1000,
        # (float) Weight decay for training policy network.
        weight_decay=1e-4,
        # (float) One-order Momentum in optimizer, which stabilizes the training process (gradient direction).
        momentum=0.9,
        # (float) The maximum constraint value of gradient norm clipping.
        grad_clip_value=20,
        # (str) Separate encoder clipping prevents augmentation-driven latent
        # gradients from shrinking Transformer and prediction-head updates.
        grad_clip_mode='global',
        # (int) The number of episodes in each collecting stage when use muzero_collector.
        n_episode=8,
        # (int) The number of num_segments in each collecting stage when use muzero_segment_collector.
        num_segments=8,
        # (int) the number of simulations in MCTS for renalyze.
        num_simulations=50,
        # Predict up to this many legal siblings together. One preserves the serial backend.
        mcts_sibling_batch_size=1,
        # Select up to this many distinct leaves per root before inference and backup.
        mcts_leaf_batch_size=1,
        # (int) The number of simulations in MCTS for the collect phase.
        collect_num_simulations=25,
        # (int) The number of simulations in MCTS for the eval phase.
        eval_num_simulations=50,
        # (bool) Preserve historical deterministic tree ties by default.
        # False uses MuZero's stochastic tree ties; the final action remains
        # greedy and evaluation still has no root Dirichlet noise.
        eval_mcts_deterministic=True,
        # (float) Discount factor (gamma) for returns.
        discount_factor=0.997,
        # (int) The number of steps for calculating target q_value.
        td_steps=5,
        # (int) The number of unroll steps in dynamics network.
        num_unroll_steps=10,
        # (float) The weight of observation/reconstruction loss.  This used
        # to be hard-coded inside LossWithIntermediateLosses.
        obs_loss_weight=10,
        # (float) The weight of reward loss.
        reward_loss_weight=1,
        # (float) The weight of value loss.
        value_loss_weight=0.25,
        # (float) The weight of policy loss.
        policy_loss_weight=1,
        # (float) The weight of ssl (self-supervised learning) loss.
        ssl_loss_weight=0,
        # (bool) Whether to use the cosine learning rate decay.
        cos_lr_scheduler=False,
        # (bool) Whether to use piecewise constant learning rate decay.
        # i.e. lr: 0.2 -> 0.02 -> 0.002
        piecewise_decay_lr_scheduler=False,
        # (int) The number of final training iterations to control lr decay, which is only used for manually decay.
        threshold_training_steps_for_final_lr=int(5e4),
        # (bool) Whether to use manually decayed temperature.
        manual_temperature_decay=False,
        # (int) The number of final training iterations to control temperature, which is only used for manually decay.
        threshold_training_steps_for_final_temperature=int(5e4),
        # (float) The fixed temperature value for MCTS action selection, which is used to control the exploration.
        # The larger the value, the more exploration. This value is only used when manual_temperature_decay=False.
        fixed_temperature_value=0.25,
        # (bool) Whether to use the true chance in MCTS in some environments with stochastic dynamics, such as 2048.
        use_ture_chance_label_in_chance_encoder=False,
        # (int) The number of steps to accumulate gradients before performing an optimization step.
        accumulation_steps=1,

        # ****** Priority ******
        # (bool) Whether to use priority when sampling training data from the buffer.
        use_priority=False,
        # (float) The degree of prioritization to use. A value of 0 means no prioritization,
        # while a value of 1 means full prioritization.
        priority_prob_alpha=0.6,
        # (float) The degree of correction to use. A value of 0 means no correction,
        # while a value of 1 means full correction.
        priority_prob_beta=0.4,
        # (int) The initial Env Steps for training.
        train_start_after_envsteps=int(0),
        # (bool) Whether to use task_exploitation_weight.
        use_task_exploitation_weight=False,

        # ****** UCB ******
        # (float) The alpha value used in the Dirichlet distribution for exploration at the root node of search tree.
        root_dirichlet_alpha=0.3,
        # (float) The noise weight at the root node of the search tree.
        root_noise_weight=0.25,

        # ****** Explore by random collect ******
        # (int) The number of episodes to collect data randomly before training.
        random_collect_episode_num=0,
        # (int) Learner checkpoints do not persist the in-memory replay buffer. On resume, collect
        # this many on-policy transitions before applying gradients to avoid a one-batch distribution shock.
        # Zero preserves the historical one-batch threshold; large-buffer tasks can opt in explicitly.
        resume_buffer_min_transitions=0,

        # ****** Explore by eps greedy ******
        eps=dict(
            # (bool) Whether to use eps greedy exploration in collecting data.
            eps_greedy_exploration_in_collect=False,
            # (str) The type of decaying epsilon. Options are 'linear', 'exp'.
            type='linear',
            # (float) The start value of eps.
            start=1.,
            # (float) The end value of eps.
            end=0.05,
            # (int) The decay steps from start to end eps.
            decay=int(1e5),
        ),
    )

    def default_model(self) -> Tuple[str, List[str]]:
        """
        Overview:
            Return this algorithm default model setting for demonstration.
        Returns:
            - model_info (:obj:`Tuple[str, List[str]]`): model name and model import_names.
                - model_type (:obj:`str`): The model type used in this algorithm, which is registered in ModelRegistry.
                - import_names (:obj:`List[str]`): The model class path list used in this algorithm.
        .. note::
            The user can define and use customized network model but must obey the same interface definition indicated \
            by import_names path. For MuZero, ``lzero.model.unizero_model.MuZeroModel``
        """
        return 'UniZeroModel', ['lzero.model.unizero_model']

    def set_replay_diagnostics(
            self, indices: np.ndarray, num_transitions: int, capacity: int
    ) -> None:
        """Attach detached replay-age diagnostics to the next learner log record."""
        self._latest_replay_diagnostic_metrics = replay_sample_age_metrics(
            indices, num_transitions, capacity
        )

    def set_training_pipeline_diagnostics(self, metrics: Dict[str, float]) -> None:
        """Attach finite, detached replay/segment/reanalysis signals to the next learner record."""
        detached_metrics = {name: float(value) for name, value in metrics.items()}
        for name, value in detached_metrics.items():
            if not np.isfinite(value):
                raise ValueError(f'Training diagnostic {name} must be finite, got {value}')
        self._latest_training_pipeline_metrics = detached_metrics


    # ==================== Model Norm Monitoring Function ====================
    def _monitor_model_norms(self) -> Dict[str, float]:
        """
        Overview:
            Calculate and return parameter matrix norms for key model components (Encoder, Transformer, Heads).
            This function should be called within a torch.no_grad() context for efficiency.
        Returns:
            - norm_metrics (:obj:`Dict[str, float]`): Dictionary containing all norm metrics for logging.
        """
        world_model = self._learn_model.world_model
        norm_metrics = {}

        # Define module groups to monitor
        module_groups = {
            'encoder': world_model.tokenizer.encoder,
            'transformer': world_model.transformer,
            'head_value': world_model.head_value,
            'head_reward': world_model.head_rewards,
            'head_policy': world_model.head_policy,
        }

        for group_name, group_module in module_groups.items():
            total_norm_sq = 0.0
            for param_name, param in group_module.named_parameters():
                if param.requires_grad:
                    # Calculate L2 norm for single layer parameters
                    param_norm = param.data.norm(2).item()
                    # Replace dots to display correctly as hierarchy in TensorBoard
                    log_name = f'norm/{group_name}/{param_name.replace(".", "/")}'
                    norm_metrics[log_name] = param_norm
                    total_norm_sq += param_norm ** 2

            # Calculate total norm for entire module
            total_group_norm = np.sqrt(total_norm_sq)
            norm_metrics[f'norm/{group_name}/_total_norm'] = total_group_norm

        return norm_metrics

    def _monitor_gradient_norms(self) -> Dict[str, float]:
        """
        Overview:
            Calculate and return gradient norms for key model components.
            This function should be called after gradient computation and before parameter updates.
        Returns:
            - grad_metrics (:obj:`Dict[str, float]`): Dictionary containing all gradient norm metrics for logging.
        """
        grad_metrics = {}

        module_groups = self._gradient_diagnostic_module_groups()

        for group_name, group_module in module_groups.items():
            total_grad_norm_sq = 0.0
            num_params_with_grad = 0

            for param_name, param in group_module.named_parameters():
                if param.requires_grad and param.grad is not None:
                    # Calculate L2 norm for single layer parameter gradients
                    grad_norm = param.grad.data.norm(2).item()
                    # Replace dots to display correctly as hierarchy in TensorBoard
                    log_name = f'grad/{group_name}/{param_name.replace(".", "/")}'
                    grad_metrics[log_name] = grad_norm
                    total_grad_norm_sq += grad_norm ** 2
                    num_params_with_grad += 1

            # Calculate total gradient norm for entire module
            if num_params_with_grad > 0:
                total_group_grad_norm = np.sqrt(total_grad_norm_sq)
                grad_metrics[f'grad/{group_name}/_total_norm'] = total_group_grad_norm
            else:
                grad_metrics[f'grad/{group_name}/_total_norm'] = 0.0

        return grad_metrics

    def _gradient_diagnostic_module_groups(self) -> Dict[str, torch.nn.Module]:
        """Return disjoint world-model modules used by periodic gradient attribution."""
        world_model = self._learn_model.world_model
        return {
            'encoder': world_model.tokenizer.encoder,
            'transformer': world_model.transformer,
            'action_embedding': world_model.act_embedding_table,
            'head_observation': world_model.head_observations,
            'head_reward': world_model.head_rewards,
            'head_value': world_model.head_value,
            'head_policy': world_model.head_policy,
        }
    # =================================================================

    def _init_learn(self) -> None:
        """
        Overview:
            Learn mode init method. Called by ``self.__init__``. Initialize the learn model, optimizer and MCTS utils.
        """
        self._reward_label_smoothing_eps = scalar_smoothing_eps(self._cfg, 'reward')
        self._value_label_smoothing_eps = scalar_smoothing_eps(self._cfg, 'value')
        self._scalar_label_smoothing_mode = self._cfg.get('scalar_label_smoothing_mode', 'uniform')
        if self._cfg.use_priority:
            self._model.world_model.config.use_priority = True
        if self._cfg.optim_type == 'SGD':
            # Configure SGD optimizer
            self._optimizer_world_model = torch.optim.SGD(
                self._model.world_model.parameters(),
                lr=self._cfg.learning_rate,
                momentum=self._cfg.momentum,
                weight_decay=self._cfg.weight_decay
            )
        elif self._cfg.optim_type == 'AdamW':
            # NOTE: nanoGPT optimizer
            self._optimizer_world_model = configure_optimizers_nanogpt(
                model=self._model.world_model,
                learning_rate=self._cfg.learning_rate,
                weight_decay=self._cfg.weight_decay,
                device_type=self._cfg.device,
                betas=(0.9, 0.95),
            )
        elif self._cfg.optim_type == 'AdamW_mix_lr_wdecay':
            self._optimizer_world_model = configure_optimizer_unizero(
                model=self._model.world_model,
                learning_rate=self._cfg.learning_rate,
                weight_decay=self._cfg.weight_decay,
                device_type=self._cfg.device,
                betas=(0.9, 0.95),
            )

        if self._cfg.cos_lr_scheduler:
            from torch.optim.lr_scheduler import CosineAnnealingLR
            total_iters = self._cfg.total_iterations
            final_lr = self._cfg.final_learning_rate

            self.lr_scheduler = CosineAnnealingLR(
                self._optimizer_world_model,
                T_max=total_iters,
                eta_min=final_lr
            )
            logging.info(f"CosineAnnealingLR enabled: T_max={total_iters}, eta_min={final_lr}")


        if self._cfg.piecewise_decay_lr_scheduler:
            from torch.optim.lr_scheduler import LambdaLR
            max_step = self._cfg.threshold_training_steps_for_final_lr
            # NOTE: the 1, 0.1, 0.01 is the decay rate, not the lr.
            lr_lambda = lambda step: 1 if step < max_step * 0.5 else (0.1 if step < max_step else 0.01)  # noqa
            self.lr_scheduler = LambdaLR(self._optimizer_world_model, lr_lambda=lr_lambda)

        # use model_wrapper for specialized demands of different modes
        self._target_model = copy.deepcopy(self._model)
        if self._cfg.torch_compile:
            # Ensure that the installed torch version is greater than or equal to 2.0
            assert int(''.join(filter(str.isdigit, torch.__version__))) >= 200, "We need torch version >= 2.0"
            self._model = torch.compile(self._model)
            self._target_model = torch.compile(self._target_model)
        # NOTE: soft target
        self._target_model = model_wrap(
            self._target_model,
            wrapper_name='target',
            update_type='momentum',
            update_kwargs={'theta': self._cfg.target_update_theta}
        )
        # Target predictions are labels, not trainable activations. Keeping
        # dropout active here injects fresh noise into every TD/observation
        # target batch.
        self._target_model.eval()
        self._learn_model = self._model

        if self._cfg.use_augmentation:
            self.image_transforms = ImageTransforms(
                self._cfg.augmentation,
                image_shape=(self._cfg.model.observation_shape[1], self._cfg.model.observation_shape[2])
            )
        self.value_support = DiscreteSupport(*self._cfg.model.value_support_range, self._cfg.device)
        self.reward_support = DiscreteSupport(*self._cfg.model.reward_support_range, self._cfg.device)
        self.value_inverse_scalar_transform_handle = InverseScalarTransform(
            self.value_support, self._cfg.model.categorical_distribution)
        self.reward_inverse_scalar_transform_handle = InverseScalarTransform(
            self.reward_support, self._cfg.model.categorical_distribution)

        self.intermediate_losses = defaultdict(float)
        self.l2_norm_before = 0.
        self.l2_norm_after = 0.
        self.grad_norm_before = 0.
        self.grad_norm_after = 0.
        # Sparse stability checks must not appear as zero in every intervening learner log.
        # Cache the last real observation, and force a check on the first batch after resume.
        self._latest_norm_log_dict = {}
        self._last_norm_monitor_iter = -1
        self._latest_replay_diagnostic_metrics = {}
        self._latest_training_pipeline_metrics = {}
        self._last_gradient_diagnostic_iter = -1

        self.pad_token_id = self._observation_pad_token_id()

        if self._cfg.use_wandb:
            # TODO: add the model to wandb
            wandb.watch(self._learn_model.representation_network, log="all")

        self.accumulation_steps = self._cfg.accumulation_steps

        # ==================== START: Target Entropy Regularization Initialization ====================
        # Read whether to enable adaptive alpha from config, and provide a default value
        self.use_adaptive_entropy_weight = self._cfg.use_adaptive_entropy_weight

        # Add configuration in _init_learn
        self.target_entropy_start_ratio = self._cfg.target_entropy_start_ratio
        self.target_entropy_end_ratio = self._cfg.target_entropy_end_ratio
        self.target_entropy_decay_steps = self._cfg.target_entropy_decay_steps  # e.g., complete annealing within 200k steps (2M envsteps)
        self.adaptive_entropy_alpha_min = float(getattr(self._cfg, 'adaptive_entropy_alpha_min', 1e-4))
        self.adaptive_entropy_alpha_max = float(getattr(self._cfg, 'adaptive_entropy_alpha_max', 10.0))
        if self.adaptive_entropy_alpha_min <= 0 or self.adaptive_entropy_alpha_max <= 0:
            raise ValueError("adaptive entropy alpha bounds must be positive")
        if self.adaptive_entropy_alpha_min > self.adaptive_entropy_alpha_max:
            raise ValueError("adaptive_entropy_alpha_min must be <= adaptive_entropy_alpha_max")

        if self.use_adaptive_entropy_weight:
            # 1. Set target entropy. For discrete action spaces, a common heuristic is the negative logarithm
            #    of action space dimension multiplied by a coefficient.
            #    This coefficient (e.g., 0.98) can be used as a hyperparameter.
            action_space_size = self._cfg.model.action_space_size
            self.target_entropy = -np.log(1.0 / action_space_size) * 0.98

            # 2. Initialize a learnable log_alpha parameter.
            #    Initialized to 0, meaning initial alpha = exp(0) = 1.0.
            self.log_alpha = torch.nn.Parameter(torch.zeros(1, device=self._cfg.device), requires_grad=True)

            # 3. Create a dedicated optimizer for log_alpha.
            #    Using a smaller learning rate (e.g., 1e-4) different from the main optimizer is usually more stable.
            alpha_lr = self._cfg.adaptive_entropy_alpha_lr
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

            logging.info("="*20)
            logging.info(">>> Target Entropy Regularization (Adaptive Alpha) Enabled <<<")
            logging.info(f"    Target Entropy: {self.target_entropy:.4f}")
            logging.info(f"    Alpha Optimizer Learning Rate: {alpha_lr:.2e}")
            logging.info(
                f"    Alpha Bounds: [{self.adaptive_entropy_alpha_min:.2e}, "
                f"{self.adaptive_entropy_alpha_max:.2e}]"
            )
            logging.info("="*20)
        # ===================== END: Target Entropy Regularization Initialization =====================

        # ==================== START: Initialize Encoder-Clip Annealing Parameters ====================
        self.use_encoder_clip_annealing = self._cfg.use_encoder_clip_annealing
        self._encoder_clip_apply_count = 0
        self.latent_norm_clip_threshold = self._cfg.latent_norm_clip_threshold  # TODO
        if self.use_encoder_clip_annealing:
            self.encoder_clip_anneal_type = self._cfg.encoder_clip_anneal_type
            self.encoder_clip_start = self._cfg.encoder_clip_start_value
            self.encoder_clip_end = self._cfg.encoder_clip_end_value
            self.encoder_clip_anneal_steps = self._cfg.encoder_clip_anneal_steps

            logging.info("="*20)
            logging.info(">>> Encoder-Clip Annealing Enabled <<<")
            logging.info(f"    Type: {self.encoder_clip_anneal_type}")
            logging.info(f"    Range: {self.encoder_clip_start} -> {self.encoder_clip_end}")
            logging.info(f"    Steps: {self.encoder_clip_anneal_steps}")
            logging.info("="*20)
        else:
            # If annealing is not enabled, use a fixed clip threshold
            self.latent_norm_clip_threshold = self._cfg.latent_norm_clip_threshold
        # ===================== END: Initialize Encoder-Clip Annealing Parameters =====================

        # ==================== START: Initialize Head-Clip Manager ====================
        self.use_head_clip = self._cfg.use_head_clip

        if self.use_head_clip:
            head_clip_config_dict = self._cfg.head_clip_config
            # Ensure enabled is consistent with top-level configuration
            head_clip_config_dict['enabled'] = self.use_head_clip

            # Create HeadClipManager
            self.head_clip_manager = create_head_clip_manager_from_dict(head_clip_config_dict)

            logging.info("=" * 60)
            logging.info(">>> Head-Clip Manager Initialized <<<")
            logging.info(f"    Enabled heads: {self.head_clip_manager.enabled_heads}")
            for head_name in self.head_clip_manager.enabled_heads:
                config = self.head_clip_manager.get_head_config(head_name)
                if config.use_annealing:
                    logging.info(
                        f"    {head_name}: annealing {config.start_value:.1f} → {config.end_value:.1f} "
                        f"over {config.anneal_steps} steps ({config.anneal_type})"
                    )
                else:
                    logging.info(f"    {head_name}: fixed threshold = {config.clip_threshold:.1f}")
            logging.info("=" * 60)
        else:
            self.head_clip_manager = None
        # ===================== END: Initialize Head-Clip Manager =====================

        # Policy Label Smoothing Parameters
        self.policy_ls_eps_start = self._cfg.policy_ls_eps_start
        self.policy_ls_eps_end = self._cfg.policy_ls_eps_end
        self.policy_ls_eps_decay_steps = self._cfg.policy_ls_eps_decay_steps
        logging.info(f"self.policy_ls_eps_start: {self.policy_ls_eps_start}")

    def _forward_learn(self, data: Tuple[torch.Tensor]) -> Dict[str, Union[float, int]]:
        """
        Overview:
            The forward function for learning policy in learn mode, which is the core of the learning process.
            The data is sampled from replay buffer.
            The loss is calculated by the loss function and the loss is backpropagated to update the model.
        Arguments:
            - data (:obj:`Tuple[torch.Tensor]`): The data sampled from replay buffer, which is a tuple of tensors.
                The first tensor is the current_batch, the second tensor is the target_batch.
        Returns:
            - info_dict (:obj:`Dict[str, Union[float, int]]`): The information dict to be logged, which contains \
                current learning loss and learning statistics.
        """
        self._learn_model.train()
        # Keep the target network deterministic; it supplies bootstrap and
        # teacher targets and must not enable dropout per learner batch.
        self._target_model.eval()

        current_batch, target_batch, train_iter = data
        obs_batch_ori, action_batch, target_action_batch, mask_batch, indices, weights, make_time, timestep_batch = current_batch[:8]
        target_reward, target_value, target_policy = target_batch
        decision_prefix = current_batch[8] if self._cfg.get('learner_replay_context', False) else None

        # Calculate current epsilon for policy label smoothing
        # ==================== Continuous Label Smoothing ====================
        use_continuous_label_smoothing = self._cfg.use_continuous_label_smoothing
        if use_continuous_label_smoothing:
            # Use fixed high epsilon throughout training
            current_policy_label_eps = self._cfg.continuous_ls_eps
        else:
            # Use original decay schedule
            if self.policy_ls_eps_start > 0:
                progress = min(1.0, train_iter / self.policy_ls_eps_decay_steps)
                current_policy_label_eps = self.policy_ls_eps_start * (1 - progress) + self.policy_ls_eps_end * progress
            else:
                current_policy_label_eps = 0.0
        # ================================================================================

        # Prepare observations based on frame stack number
        if self._cfg.model.frame_stack_num > 1:
            obs_batch, obs_target_batch = prepare_obs_stack_for_unizero(obs_batch_ori, self._cfg)
        else:
            obs_batch, obs_target_batch = prepare_obs(obs_batch_ori, self._cfg)

        # Apply augmentations if needed
        if self._cfg.use_augmentation:
            if decision_prefix is not None and decision_prefix[0] is not None:
                obs_batch, obs_target_batch, decision_prefix = _augment_contextual_replay(
                    self.image_transforms, obs_batch, obs_target_batch, decision_prefix
                )
            else:
                obs_batch, obs_target_batch = augment_unizero_observation_sequence(
                    self.image_transforms, obs_batch, obs_target_batch
                )

        # Prepare action batch and convert to torch tensor
        action_batch = torch.from_numpy(action_batch).to(self._cfg.device).unsqueeze(
            -1).long()  # For discrete action space
        timestep_batch = torch.from_numpy(timestep_batch).to(self._cfg.device).unsqueeze(
            -1).long()
        data_list = [mask_batch, target_reward, target_value, target_policy, weights]
        mask_batch, target_reward, target_value, target_policy, weights = to_torch_float_tensor(data_list,
                                                                                                self._cfg.device)
        target_reward = target_reward.view(self._cfg.batch_size, -1)
        target_value = target_value.view(self._cfg.batch_size, -1)

        # Transform rewards and values to their scaled forms
        transformed_target_reward = scalar_transform(target_reward)
        transformed_target_value = scalar_transform(target_value)

        # Convert to categorical distributions
        target_reward_categorical = phi_transform(
            self.reward_support, transformed_target_reward,
            label_smoothing_eps=self._reward_label_smoothing_eps,
            smoothing_mode=self._scalar_label_smoothing_mode,
        )
        target_value_categorical = phi_transform(
            self.value_support, transformed_target_value,
            label_smoothing_eps=self._value_label_smoothing_eps,
            smoothing_mode=self._scalar_label_smoothing_mode,
        )

        # Prepare batch for GPT model
        batch_for_gpt = {}
        if decision_prefix is not None:
            batch_for_gpt['decision_prefix'] = decision_prefix
        if isinstance(self._cfg.model.observation_shape, int) or len(self._cfg.model.observation_shape) == 1:
            batch_for_gpt['observations'] = torch.cat((obs_batch, obs_target_batch), dim=1).reshape(
                self._cfg.batch_size, -1, self._cfg.model.observation_shape)
        elif len(self._cfg.model.observation_shape) == 3:
            batch_for_gpt['observations'] = torch.cat((obs_batch, obs_target_batch), dim=1).reshape(
                self._cfg.batch_size, -1, *self._cfg.model.observation_shape)

        batch_for_gpt['actions'] = action_batch.squeeze(-1)
        batch_for_gpt['timestep'] = timestep_batch.squeeze(-1)

        batch_for_gpt['rewards'] = target_reward_categorical[:, :-1]
        batch_for_gpt['mask_padding'] = mask_batch == 1.0  # 0 means invalid padding data
        batch_for_gpt['mask_padding'] = batch_for_gpt['mask_padding'][:, :-1]
        if self._cfg.get('learner_transition_context', False):
            batch_for_gpt['transition_mask'] = torch.as_tensor(current_batch[9], device=self._cfg.device, dtype=torch.bool)
            batch_for_gpt['final_observation'] = batch_for_gpt['observations'][:, -1]
        batch_for_gpt['observations'] = batch_for_gpt['observations'][:, :-1]
        batch_for_gpt['ends'] = torch.zeros(batch_for_gpt['mask_padding'].shape, dtype=torch.long,
                                            device=self._cfg.device)
        batch_for_gpt['target_value'] = target_value_categorical[:, :-1]

        # ==================== Apply Policy Label Smoothing ====================
        # This was previously computed but never applied. Now we actually smooth the target_policy.
        smoothed_target_policy = target_policy[:, :-1]
        if current_policy_label_eps > 0:
            num_actions = smoothed_target_policy.shape[-1]
            uniform_dist = torch.ones_like(smoothed_target_policy) / num_actions
            smoothed_target_policy = (1.0 - current_policy_label_eps) * smoothed_target_policy + \
                                    current_policy_label_eps * uniform_dist
        batch_for_gpt['target_policy'] = smoothed_target_policy
        # ===================================================================================

        batch_for_gpt['scalar_target_value'] = target_value

        # Extract valid target policy data and compute entropy
        valid_target_policy = batch_for_gpt['target_policy'][batch_for_gpt['mask_padding']]
        if valid_target_policy.numel() == 0:
            average_target_policy_entropy = batch_for_gpt['target_policy'].new_tensor(0.)
        else:
            target_policy_entropy = -torch.sum(valid_target_policy * torch.log(valid_target_policy + 1e-9), dim=-1)
            average_target_policy_entropy = target_policy_entropy.mean()

        # Update world model
        losses = self._learn_model.world_model.compute_loss(
            batch_for_gpt, self._target_model.world_model.tokenizer, self.value_inverse_scalar_transform_handle, global_step=train_iter, current_policy_label_eps=current_policy_label_eps,
        )
        if hasattr(losses, 'set_loss_weights'):
            losses.set_loss_weights(
                obs_loss_weight=getattr(self._cfg, 'obs_loss_weight', None),
                reward_loss_weight=getattr(self._cfg, 'reward_loss_weight', None),
                value_loss_weight=getattr(self._cfg, 'value_loss_weight', None),
                policy_loss_weight=getattr(self._cfg, 'policy_loss_weight', None),
            )

        # ==================== Integrate norm monitoring logic ====================
        norm_log_dict = {}
        should_monitor_norms = should_run_periodic_monitor(
            train_iter, self._cfg.monitor_norm_freq, self._last_norm_monitor_iter
        )
        # Check if monitoring frequency is reached
        if should_monitor_norms:
            with torch.no_grad():
                # 1. Monitor model parameter norms
                param_norm_metrics = self._monitor_model_norms()
                norm_log_dict.update(param_norm_metrics)

                # 2. Monitor intermediate tensor x (Transformer output)
                intermediate_x = losses.intermediate_losses.get('intermediate_tensor_x')
                if intermediate_x is not None:
                    # x shape is (B, T, E)
                    # Calculate L2 norm for each token
                    token_norms = intermediate_x.norm(p=2, dim=-1)

                    # Record statistics of these norms
                    norm_log_dict['norm/x_token/mean'] = token_norms.mean().item()
                    norm_log_dict['norm/x_token/std'] = token_norms.std().item()
                    norm_log_dict['norm/x_token/max'] = token_norms.max().item()
                    norm_log_dict['norm/x_token/min'] = token_norms.min().item()
                    norm_log_dict.update(representation_health_metrics(intermediate_x))

                # 3. Monitor detailed statistics of logits (Value, Policy, Reward)
                logits_value = losses.intermediate_losses.get('logits_value')
                if logits_value is not None:
                    norm_log_dict['logits/value/mean'] = logits_value.mean().item()
                    norm_log_dict['logits/value/std'] = logits_value.std().item()
                    norm_log_dict['logits/value/max'] = logits_value.max().item()
                    norm_log_dict['logits/value/min'] = logits_value.min().item()
                    norm_log_dict['logits/value/abs_max'] = logits_value.abs().max().item()

                logits_policy = losses.intermediate_losses.get('logits_policy')
                if logits_policy is not None:
                    norm_log_dict['logits/policy/mean'] = logits_policy.mean().item()
                    norm_log_dict['logits/policy/std'] = logits_policy.std().item()
                    norm_log_dict['logits/policy/max'] = logits_policy.max().item()
                    norm_log_dict['logits/policy/min'] = logits_policy.min().item()
                    norm_log_dict['logits/policy/abs_max'] = logits_policy.abs().max().item()

                logits_reward = losses.intermediate_losses.get('logits_reward')
                if logits_reward is not None:
                    norm_log_dict['logits/reward/mean'] = logits_reward.mean().item()
                    norm_log_dict['logits/reward/std'] = logits_reward.std().item()
                    norm_log_dict['logits/reward/max'] = logits_reward.max().item()
                    norm_log_dict['logits/reward/min'] = logits_reward.min().item()
                    norm_log_dict['logits/reward/abs_max'] = logits_reward.abs().max().item()

                # 4. Monitor obs_embeddings (Encoder output) statistics
                obs_embeddings = losses.intermediate_losses.get('obs_embeddings')
                if obs_embeddings is not None:
                    # Calculate L2 norm for each embedding
                    emb_norms = obs_embeddings.norm(p=2, dim=-1)
                    norm_log_dict['embeddings/obs/norm_mean'] = emb_norms.mean().item()
                    norm_log_dict['embeddings/obs/norm_std'] = emb_norms.std().item()
                    norm_log_dict['embeddings/obs/norm_max'] = emb_norms.max().item()
                    norm_log_dict['embeddings/obs/norm_min'] = emb_norms.min().item()

                # ==================== Early Warning System ====================
                # Detect potential training instability and issue warnings
                warnings_issued = []

                # Check 1: Policy logits explosion (should be caught by clip, but warn anyway)
                if 'logits/policy/abs_max' in norm_log_dict:
                    policy_abs_max = norm_log_dict['logits/policy/abs_max']
                    if policy_abs_max > 8.0:
                        warnings_issued.append(f"⚠️ CRITICAL: Policy logits explosion detected! abs_max={policy_abs_max:.2f} (threshold: 8.0)")
                    elif policy_abs_max > 5.0:
                        warnings_issued.append(f"⚠️ WARNING: Policy logits getting large! abs_max={policy_abs_max:.2f} (threshold: 5.0)")

                # Check 2: Embedding norm explosion
                if 'embeddings/obs/norm_std' in norm_log_dict:
                    emb_norm_std = norm_log_dict['embeddings/obs/norm_std']
                    if emb_norm_std > 10.0:
                        warnings_issued.append(f"⚠️ CRITICAL: Embedding norm std explosion! std={emb_norm_std:.2f} (threshold: 10.0)")
                    elif emb_norm_std > 5.0:
                        warnings_issued.append(f"⚠️ WARNING: Embedding norm std increasing! std={emb_norm_std:.2f} (threshold: 5.0)")

                # Check 3: representation collapse. Token-norm std is not used:
                # LayerNorm intentionally makes all token L2 norms nearly equal.
                if 'activation/x_token/feature_std_mean' in norm_log_dict:
                    feature_std_mean = norm_log_dict['activation/x_token/feature_std_mean']
                    near_constant_fraction = norm_log_dict['activation/x_token/near_constant_fraction']
                    if feature_std_mean < 1e-3 or near_constant_fraction > 0.99:
                        warnings_issued.append(
                            "⚠️ CRITICAL: X token representation collapse! "
                            f"feature_std_mean={feature_std_mean:.4g}, "
                            f"near_constant_fraction={near_constant_fraction:.2%}"
                        )
                    elif feature_std_mean < 1e-2 or near_constant_fraction > 0.9:
                        warnings_issued.append(
                            "⚠️ WARNING: X token feature diversity is low! "
                            f"feature_std_mean={feature_std_mean:.4g}, "
                            f"near_constant_fraction={near_constant_fraction:.2%}"
                        )

                # Log warnings if any
                if warnings_issued:
                    logging.warning(f"\n{'='*80}\n[TRAINING STABILITY] Iteration {train_iter}:\n" + "\n".join(warnings_issued) + f"\n{'='*80}")
                    norm_log_dict['stability/warning_count'] = float(len(warnings_issued))
                else:
                    norm_log_dict['stability/warning_count'] = 0.0
                # ====================================================================
        # =================================================================

        # Extract the calculated value_priority from the returned losses.
        value_priority_tensor = losses.intermediate_losses['value_priority']
        # Convert to numpy array for the replay buffer, adding a small epsilon.
        value_priority_np = value_priority_tensor.detach().cpu().numpy() + 1e-6
        replay_log_dict = replay_distribution_metrics(weights, value_priority_tensor)
        logits_value = losses.intermediate_losses.get('logits_value')
        if logits_value is None:
            value_calibration_log_dict = {}
        else:
            value_steps = logits_value.shape[1]
            predicted_values = self.value_inverse_scalar_transform_handle(
                logits_value.reshape(-1, logits_value.shape[-1])
            ).reshape(logits_value.shape[0], value_steps)
            value_calibration_log_dict = value_calibration_metrics(
                predicted_values,
                target_value[:, :value_steps],
                batch_for_gpt['mask_padding'][:, :value_steps],
            )

        # ==================== START: PER importance-sampling weighting ====================
        # NOTE: losses.loss_total is a batch-level scalar, so ``(weights * losses.loss_total).mean()``
        # collapses to ``losses.loss_total * weights.mean()`` and the per-sample IS weights from the
        # replay buffer would have no effect. When the world model returns per-sample loss components
        # ([B] tensors, discrete action space only), rebuild the total loss per sample so that the
        # weights are actually applied.
        weighted_total_loss = apply_per_sample_is_weights(
            weights, losses, losses.intermediate_losses.get('per_sample_loss_policy', None), losses.loss_total
        )
        # ==================== END: PER importance-sampling weighting ====================

        for loss_name, loss_value in losses.intermediate_losses.items():
            self.intermediate_losses[f"{loss_name}"] = loss_value

        # Extract losses from intermediate_losses dictionary
        obs_loss = self.intermediate_losses['loss_obs']
        reward_loss = self.intermediate_losses['loss_rewards']
        policy_loss = self.intermediate_losses['loss_policy']
        value_loss = self.intermediate_losses['loss_value']
        latent_recon_loss = self.intermediate_losses['latent_recon_loss']
        perceptual_loss = self.intermediate_losses['perceptual_loss']
        open_loop_consistency_loss = self.intermediate_losses['open_loop_consistency_loss']
        open_loop_recurrent_loss = self.intermediate_losses['open_loop_recurrent_loss']
        open_loop_recurrent_latent_loss = self.intermediate_losses['open_loop_recurrent_latent_loss']
        open_loop_recurrent_reward_loss = self.intermediate_losses['open_loop_recurrent_reward_loss']
        open_loop_recurrent_value_loss = self.intermediate_losses['open_loop_recurrent_value_loss']
        open_loop_recurrent_policy_loss = self.intermediate_losses['open_loop_recurrent_policy_loss']
        open_loop_recurrent_policy_ce = self.intermediate_losses['open_loop_recurrent_policy_ce']
        open_loop_recurrent_policy_entropy = self.intermediate_losses['open_loop_recurrent_policy_entropy']
        orig_policy_loss = self.intermediate_losses['orig_policy_loss']
        policy_entropy = self.intermediate_losses['policy_entropy']
        first_step_losses = self.intermediate_losses['first_step_losses']
        middle_step_losses = self.intermediate_losses['middle_step_losses']
        last_step_losses = self.intermediate_losses['last_step_losses']
        dormant_ratio_encoder = self.intermediate_losses['dormant_ratio_encoder']
        dormant_ratio_transformer = self.intermediate_losses['dormant_ratio_transformer']
        dormant_ratio_head = self.intermediate_losses['dormant_ratio_head']
        avg_weight_mag_encoder = self.intermediate_losses['avg_weight_mag_encoder']
        avg_weight_mag_transformer = self.intermediate_losses['avg_weight_mag_transformer']
        avg_weight_mag_head = self.intermediate_losses['avg_weight_mag_head']
        e_rank_last_linear = self.intermediate_losses['e_rank_last_linear']
        e_rank_sim_norm = self.intermediate_losses['e_rank_sim_norm']
        latent_state_l2_norms = self.intermediate_losses['latent_state_l2_norms']
        latent_action_l2_norms = self.intermediate_losses['latent_action_l2_norms']

        temperature_value=self.intermediate_losses['temperature_value']
        temperature_reward=self.intermediate_losses['temperature_reward']
        temperature_policy=self.intermediate_losses['temperature_policy']

        assert not torch.isnan(losses.loss_total).any(), "Loss contains NaN values"
        assert not torch.isinf(losses.loss_total).any(), "Loss contains Inf values"

        # Core learning model update step
        # Reset gradients at the start of each accumulation cycle
        if (train_iter % self.accumulation_steps) == 0:
            self._optimizer_world_model.zero_grad()


        # ==================== START: Target Entropy Regularization Update Logic ====================
        alpha_loss = None
        per_sample_weighted_policy_loss = None
        current_alpha = self._cfg.model.world_model_cfg.policy_entropy_weight  # Default to fixed value
        if self.use_adaptive_entropy_weight:
            # Dynamically calculate target entropy (this logic is correct and preserved)
            progress = min(1.0, train_iter / self.target_entropy_decay_steps)
            current_ratio = self.target_entropy_start_ratio * (1 - progress) + self.target_entropy_end_ratio * progress
            action_space_size = self._cfg.model.action_space_size
            # Note: We define target_entropy as a positive number, which is more intuitive
            current_target_entropy = -np.log(1.0 / action_space_size) * current_ratio

            # Calculate alpha_loss (corrected sign)
            # This is the core correction: removed the negative sign at the front
            # detach() is still critical to ensure alpha_loss gradient only flows to log_alpha
            alpha_loss = (self.log_alpha * (policy_entropy.detach() - current_target_entropy)).mean()

            # Update log_alpha
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            # Keep alpha numerically bounded without preventing late-stage entropy annealing.
            with torch.no_grad():
                self.log_alpha.clamp_(
                    np.log(self.adaptive_entropy_alpha_min),
                    np.log(self.adaptive_entropy_alpha_max)
                )

            # Use current updated alpha (with gradient flow truncated)
            current_alpha = self.log_alpha.exp().detach()

            # Keep the optional recurrent policy objective on the same entropy coefficient as
            # the main policy objective. The world model initially computes it with the fixed
            # coefficient so non-adaptive training remains unchanged.
            open_loop_recurrent_loss = apply_open_loop_recurrent_entropy_weight(
                open_loop_recurrent_loss,
                open_loop_recurrent_policy_loss,
                open_loop_recurrent_policy_ce,
                open_loop_recurrent_policy_entropy,
                current_alpha,
            )
            open_loop_recurrent_policy_loss = (
                open_loop_recurrent_policy_ce
                - current_alpha * open_loop_recurrent_policy_entropy
            )
            # ``apply_per_sample_is_weights`` reads auxiliary losses from this container.
            losses.intermediate_losses['open_loop_recurrent_loss'] = open_loop_recurrent_loss
            losses.intermediate_losses['open_loop_recurrent_policy_loss'] = (
                open_loop_recurrent_policy_loss
            )
            self.intermediate_losses['open_loop_recurrent_loss'] = open_loop_recurrent_loss
            self.intermediate_losses['open_loop_recurrent_policy_loss'] = (
                open_loop_recurrent_policy_loss
            )

            # Recalculate weighted policy loss and total loss
            # Note: policy_entropy here is already an average value of a batch
            weighted_policy_loss = orig_policy_loss - current_alpha * policy_entropy
            # Rebuild total loss with the same weights used by LossWithIntermediateLosses.
            total_loss = (
                losses.reward_loss_weight * reward_loss +
                losses.value_loss_weight * value_loss +
                losses.policy_loss_weight * weighted_policy_loss +
                losses.obs_loss_weight * obs_loss +
                losses.latent_recon_loss_weight * latent_recon_loss +
                losses.perceptual_loss_weight * perceptual_loss +
                losses.open_loop_consistency_loss_weight * open_loop_consistency_loss +
                losses.open_loop_recurrent_loss_weight * open_loop_recurrent_loss
            )
            # Per-sample counterpart of ``weighted_policy_loss`` for correct IS weighting.
            per_sample_orig_policy_loss = losses.intermediate_losses.get('per_sample_loss_orig_policy', None)
            if per_sample_orig_policy_loss is not None:
                per_sample_weighted_policy_loss = per_sample_orig_policy_loss \
                    - current_alpha * losses.intermediate_losses['per_sample_loss_policy_entropy']
            else:
                per_sample_weighted_policy_loss = None
            weighted_total_loss = apply_per_sample_is_weights(weights, losses, per_sample_weighted_policy_loss, total_loss)
        # ===================== END: Target Entropy Regularization Update Logic =====================

        gradient_component_log_dict = {}
        should_diagnose_gradients = should_run_periodic_monitor(
            train_iter,
            int(self._cfg.gradient_diagnostic_freq),
            self._last_gradient_diagnostic_iter,
        )
        if should_diagnose_gradients:
            per_sample_policy = (
                per_sample_weighted_policy_loss
                if per_sample_weighted_policy_loss is not None
                else losses.intermediate_losses.get('per_sample_loss_policy')
            )
            per_sample_components = {
                'obs': losses.intermediate_losses.get('per_sample_loss_obs'),
                'reward': losses.intermediate_losses.get('per_sample_loss_rewards'),
                'value': losses.intermediate_losses.get('per_sample_loss_value'),
                'policy': per_sample_policy,
            }
            component_weights = {
                'obs': losses.obs_loss_weight,
                'reward': losses.reward_loss_weight,
                'value': losses.value_loss_weight,
                'policy': losses.policy_loss_weight,
            }
            loss_components = {
                name: component_weights[name] * (weights.reshape(-1) * component).mean()
                for name, component in per_sample_components.items()
                if component is not None
            }
            gradient_component_log_dict = component_gradient_norms(
                loss_components, self._gradient_diagnostic_module_groups()
            )
            gradient_component_log_dict['grad_component/last_check_iter'] = float(train_iter)
            self._last_gradient_diagnostic_iter = train_iter

        # Scale the loss by the number of accumulation steps
        weighted_total_loss = weighted_total_loss / self.accumulation_steps
        weighted_total_loss.backward()

        # Still executed within torch.no_grad() context
        # =================================================================
        with torch.no_grad():
            # 1. Encoder-Clip
            # ==================== START: Dynamically calculate current Clip threshold ====================
            current_clip_value = self.latent_norm_clip_threshold  # Default to fixed value
            if self.use_encoder_clip_annealing:
                progress = min(1.0, train_iter / self.encoder_clip_anneal_steps)

                if self.encoder_clip_anneal_type == 'cosine':
                    # Cosine schedule: smoothly transition from 1 to 0
                    cosine_progress = 0.5 * (1.0 + np.cos(np.pi * progress))
                    current_clip_value = self.encoder_clip_end + \
                                         (self.encoder_clip_start - self.encoder_clip_end) * cosine_progress
                else:  # Default to linear schedule
                    current_clip_value = self.encoder_clip_start * (1 - progress) + \
                                         self.encoder_clip_end * progress
            # ===================== END: Dynamically calculate current Clip threshold =====================

            # 1. Encoder-Clip (using dynamically calculated current_clip_value)
            # Bug-fix: previously this block was guarded by `self.use_encoder_clip_annealing`,
            # which made `latent_norm_clip_threshold` a dead config when annealing was disabled.
            # Now the clip fires whenever current_clip_value > 0, regardless of annealing mode.
            encoder_clip_applied = False
            encoder_clip_scale_factor = 1.0
            encoder_clip_max_latent_norm = 0.0
            if 'obs_embeddings' in losses.intermediate_losses:
                obs_embeddings = losses.intermediate_losses['obs_embeddings']
                if obs_embeddings is not None:
                    max_latent_norm = obs_embeddings.norm(p=2, dim=-1).max()
                    encoder_clip_max_latent_norm = max_latent_norm.item()
                    if current_clip_value > 0 and max_latent_norm > current_clip_value:
                        scale_factor = current_clip_value / max_latent_norm.item()
                        encoder_clip_applied = True
                        encoder_clip_scale_factor = scale_factor
                        self._encoder_clip_apply_count += 1
                        if train_iter % 1000 == 0:
                            clip_mode = "Annealing" if self.use_encoder_clip_annealing else "Fixed"
                            logging.info(f"[Encoder-Clip {clip_mode}] Iter {train_iter}: Max latent norm {max_latent_norm.item():.2f} > {current_clip_value:.2f}. Scaling by {scale_factor:.4f}.")
                        # The encoder ends with a LayerNorm, so scaling all of its weights only
                        # changes the output through the final norm's affine parameters; scale those
                        # directly and fall back to full-module scaling when the encoder has no
                        # trainable final-norm parameters (e.g. LayerNormNoAffine/SimNorm).
                        if not scale_encoder_final_norm(self._model.world_model.tokenizer.encoder, scale_factor):
                            scale_module_weights_vectorized(self._model.world_model.tokenizer.encoder, scale_factor)

            if self.use_head_clip and self.head_clip_manager is not None:
                head_clip_results = self.head_clip_manager.apply_head_clip(
                    self._learn_model.world_model,
                    losses,
                    train_iter
                )


        # Check if the current iteration completes an accumulation cycle
        if (train_iter + 1) % self.accumulation_steps == 0:
            # ==================== [NEW] Monitor gradient norms ====================
            # Monitor gradient norms before gradient clipping to diagnose gradient explosion/vanishing issues
            if should_monitor_norms:
                grad_norm_metrics = self._monitor_gradient_norms()
                norm_log_dict.update(grad_norm_metrics)
            # =================================================================

            # Analyze gradient norms if simulation normalization analysis is enabled
            if self._cfg.analysis_sim_norm:
                # Clear previous analysis results to prevent memory overflow
                del self.l2_norm_before, self.l2_norm_after, self.grad_norm_before, self.grad_norm_after
                self.l2_norm_before, self.l2_norm_after, self.grad_norm_before, self.grad_norm_after = self._learn_model.encoder_hook.analyze()
                self._target_model.encoder_hook.clear_data()

            # Clip gradients to prevent exploding gradients
            total_grad_norm_before_clip_wm, grad_clip_detail_dict = clip_unizero_gradients(
                self._learn_model.world_model,
                self._cfg.grad_clip_value,
                getattr(self._cfg, 'grad_clip_mode', 'global'),
            )

            # Synchronize gradients across multiple GPUs if enabled
            if self._cfg.multi_gpu:
                self.sync_gradients(self._learn_model)

            # Update model parameters
            self._optimizer_world_model.step()

            # Clear CUDA cache if using gradient accumulation
            if self.accumulation_steps > 1:
                torch.cuda.empty_cache()
        else:
            total_grad_norm_before_clip_wm = torch.tensor(0.)
            grad_clip_detail_dict = {}

        grad_clip_log_dict = gradient_clip_metrics(
            total_grad_norm_before_clip_wm.item(), self._cfg.grad_clip_value
        )
        grad_clip_log_dict.update(grad_clip_detail_dict)
        if should_monitor_norms and total_grad_norm_before_clip_wm.item() > 0:
            total_norm = total_grad_norm_before_clip_wm.item()
            for group_name in self._gradient_diagnostic_module_groups():
                group_norm = norm_log_dict.get(f'grad/{group_name}/_total_norm')
                if group_norm is not None:
                    norm_log_dict[f'grad/{group_name}/global_norm_fraction'] = float(
                        group_norm / total_norm
                    )

        # Update learning rate scheduler if applicable
        if self._cfg.cos_lr_scheduler or self._cfg.piecewise_decay_lr_scheduler:
            self.lr_scheduler.step()

        # Update the target model with the current model's parameters
        self._target_model.update(self._learn_model.state_dict())

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            current_memory_allocated = torch.cuda.memory_allocated()
            max_memory_allocated = torch.cuda.max_memory_allocated()
            current_memory_allocated_gb = current_memory_allocated / (1024 ** 3)
            max_memory_allocated_gb = max_memory_allocated / (1024 ** 3)
        else:
            current_memory_allocated_gb = 0.
            max_memory_allocated_gb = 0.

        collect_temperature = getattr(self, '_collect_mcts_temperature', 0.0)
        collect_epsilon = getattr(self, '_collect_epsilon', 0.0)
        return_log_dict = {
            'analysis/first_step_loss_value': first_step_losses['loss_value'].item(),
            'analysis/first_step_loss_policy': first_step_losses['loss_policy'].item(),
            'analysis/first_step_loss_rewards': first_step_losses['loss_rewards'].item(),
            'analysis/first_step_loss_obs': first_step_losses['loss_obs'].item(),

            'analysis/middle_step_loss_value': middle_step_losses['loss_value'].item(),
            'analysis/middle_step_loss_policy': middle_step_losses['loss_policy'].item(),
            'analysis/middle_step_loss_rewards': middle_step_losses['loss_rewards'].item(),
            'analysis/middle_step_loss_obs': middle_step_losses['loss_obs'].item(),

            'analysis/last_step_loss_value': last_step_losses['loss_value'].item(),
            'analysis/last_step_loss_policy': last_step_losses['loss_policy'].item(),
            'analysis/last_step_loss_rewards': last_step_losses['loss_rewards'].item(),
            'analysis/last_step_loss_obs': last_step_losses['loss_obs'].item(),

            'Current_GPU': current_memory_allocated_gb,
            'Max_GPU': max_memory_allocated_gb,
            'collect_mcts_temperature': collect_temperature,
            'collect_epsilon': collect_epsilon,
            'cur_lr_world_model': self._optimizer_world_model.param_groups[0]['lr'],
            'weighted_total_loss': weighted_total_loss.item(),
            'obs_loss': obs_loss.item(),
            'latent_recon_loss': latent_recon_loss.item(),
            'perceptual_loss': perceptual_loss.item(),
            'open_loop_consistency_loss': open_loop_consistency_loss.item(),
            'open_loop_recurrent_loss': open_loop_recurrent_loss.item(),
            'open_loop_recurrent_latent_loss': open_loop_recurrent_latent_loss.item(),
            'open_loop_recurrent_reward_loss': open_loop_recurrent_reward_loss.item(),
            'open_loop_recurrent_value_loss': open_loop_recurrent_value_loss.item(),
            'open_loop_recurrent_policy_loss': open_loop_recurrent_policy_loss.item(),
            'policy_loss': policy_loss.item(),
            'orig_policy_loss': orig_policy_loss.item(),
            'policy_entropy': policy_entropy.item(),
            'target_policy_entropy': average_target_policy_entropy.item(),
            'reward_loss': reward_loss.item(),
            'value_loss': value_loss.item(),
            # Add value_priority to the log dictionary.
            'value_priority': value_priority_np.mean().item(),
            'value_priority_orig': value_priority_np,
            'target_reward': target_reward.mean().item(),
            'target_value': target_value.mean().item(),
            'transformed_target_reward': transformed_target_reward.mean().item(),
            'transformed_target_value': transformed_target_value.mean().item(),
            'total_grad_norm_before_clip_wm': total_grad_norm_before_clip_wm.item(),
            'analysis/dormant_ratio_encoder': float(dormant_ratio_encoder),
            'analysis/dormant_ratio_transformer': float(dormant_ratio_transformer),
            'analysis/dormant_ratio_head': float(dormant_ratio_head),

            'analysis/avg_weight_mag_encoder': float(avg_weight_mag_encoder),
            'analysis/avg_weight_mag_transformer': float(avg_weight_mag_transformer),
            'analysis/avg_weight_mag_head': float(avg_weight_mag_head),
            'analysis/e_rank_last_linear': float(e_rank_last_linear),
            'analysis/e_rank_sim_norm': float(e_rank_sim_norm),

            'analysis/latent_state_l2_norms': latent_state_l2_norms.item(),
            'analysis/latent_action_l2_norms': latent_action_l2_norms,
            'analysis/l2_norm_before': self.l2_norm_before,
            'analysis/l2_norm_after': self.l2_norm_after,
            'analysis/grad_norm_before': self.grad_norm_before,
            'analysis/grad_norm_after': self.grad_norm_after,

            "temperature_value":temperature_value,
            "temperature_reward":temperature_reward,
            "temperature_policy":temperature_policy,

            "current_policy_label_eps":current_policy_label_eps,
        }
        for metric_name in (
            'open_loop_latent_mse_mean',
            'open_loop_latent_mse_first',
            'open_loop_latent_mse_middle',
            'open_loop_latent_mse_last',
            'rolling_teacher_latent_mse_mean',
            'rolling_teacher_latent_mse_first',
            'rolling_teacher_latent_mse_middle',
            'rolling_teacher_latent_mse_last',
            'teacher_forced_latent_mse_mean',
            'teacher_forced_latent_mse_first',
            'rolling_context_ratio',
            'open_loop_exposure_ratio',
            'open_loop_total_ratio',
        ):
            metric_value = losses.intermediate_losses.get(metric_name)
            if metric_value is not None:
                return_log_dict[f'analysis/{metric_name}'] = (
                    metric_value.item() if isinstance(metric_value, torch.Tensor)
                    else float(metric_value)
                )
        return_log_dict.update({
            'loss/total': weighted_total_loss.item(),
            'loss/weighted_total': weighted_total_loss.item(),
            'loss/obs': obs_loss.item(),
            'loss/reward': reward_loss.item(),
            'loss/value': value_loss.item(),
            'loss/policy': policy_loss.item(),
            'loss/policy_orig': orig_policy_loss.item(),
            'loss/policy_entropy': policy_entropy.item(),
            'loss/latent_recon': latent_recon_loss.item(),
            'loss/perceptual': perceptual_loss.item(),
            'target/reward': target_reward.mean().item(),
            'target/value': target_value.mean().item(),
            'target/policy_entropy': average_target_policy_entropy.item(),
            'target/transformed_reward': transformed_target_reward.mean().item(),
            'target/transformed_value': transformed_target_value.mean().item(),
            'priority/value': value_priority_np.mean().item(),
            'priority/mean': float(np.mean(value_priority_np)),
            'priority/max': float(np.max(value_priority_np)),
            'priority/valid_ratio': float(
                np.mean(np.isfinite(value_priority_np) & (value_priority_np > 0))
            ),
            'lr/world_model': self._optimizer_world_model.param_groups[0]['lr'],
            'lr': self._optimizer_world_model.param_groups[0]['lr'],
            'grad/world_model_total_norm': total_grad_norm_before_clip_wm.item(),
            'grad_norm': total_grad_norm_before_clip_wm.item(),
            'weight_decay': max(
                float(group.get('weight_decay', 0.0))
                for group in self._optimizer_world_model.param_groups
            ),
            'memory/current_gpu_gb': current_memory_allocated_gb,
            'memory/max_gpu_gb': max_memory_allocated_gb,
            'collect/epsilon': collect_epsilon,
            'collect/mcts_temperature': collect_temperature,
            'schedule/policy_label_eps': current_policy_label_eps,
            'schedule/reward_label_eps': self._reward_label_smoothing_eps,
            'schedule/value_label_eps': self._value_label_smoothing_eps,
        })
        return_log_dict.update(replay_log_dict)
        return_log_dict.update(self._latest_replay_diagnostic_metrics)
        return_log_dict.update(value_calibration_log_dict)
        return_log_dict.update(grad_clip_log_dict)
        return_log_dict.update(gradient_component_log_dict)

        if should_monitor_norms:
            norm_log_dict['stability/last_check_iter'] = float(train_iter)
            self._latest_norm_log_dict = norm_log_dict.copy()
            self._last_norm_monitor_iter = train_iter
        if self._latest_norm_log_dict:
            return_log_dict.update(self._latest_norm_log_dict)
        parameter_group_norms = [
            float(value) for name, value in self._latest_norm_log_dict.items()
            if name.startswith('norm/') and name.endswith('/_total_norm')
        ]
        if parameter_group_norms:
            return_log_dict['param_norm'] = float(np.sqrt(np.square(parameter_group_norms).sum()))
        return_log_dict.update(self._latest_training_pipeline_metrics)

        use_enhanced_policy_monitoring = self._cfg.use_enhanced_policy_monitoring
        if use_enhanced_policy_monitoring:
            # Monitor policy logits statistics
            with torch.no_grad():
                logits_policy = losses.intermediate_losses.get('logits_policy')
                if logits_policy is not None:
                    return_log_dict['policy_logits/norm'] = logits_policy.norm(dim=-1).mean().item()
                    return_log_dict['policy_logits/max'] = logits_policy.max().item()
                    return_log_dict['policy_logits/min'] = logits_policy.min().item()
                    return_log_dict['policy_logits/std'] = logits_policy.std().item()

                # [NEW] Also monitor Value and Reward logits
                logits_value = losses.intermediate_losses.get('logits_value')
                if logits_value is not None:
                    return_log_dict['value_logits/abs_max'] = logits_value.abs().max().item()
                    return_log_dict['value_logits/norm'] = logits_value.norm(dim=-1).mean().item()

                logits_reward = losses.intermediate_losses.get('logits_reward')
                if logits_reward is not None:
                    return_log_dict['reward_logits/abs_max'] = logits_reward.abs().max().item()
                    return_log_dict['reward_logits/norm'] = logits_reward.norm(dim=-1).mean().item()

                # Monitor target_policy entropy statistics (minimum entropy indicates extreme distributions)
                valid_target_policy = batch_for_gpt['target_policy'][batch_for_gpt['mask_padding']]
                if valid_target_policy.numel() == 0:
                    return_log_dict['target_policy_entropy/mean'] = 0.0
                    return_log_dict['target_policy_entropy/min'] = 0.0
                    return_log_dict['target_policy_entropy/max'] = 0.0
                    return_log_dict['target_policy_entropy/std'] = 0.0
                else:
                    target_policy_entropies = -torch.sum(
                        valid_target_policy * torch.log(valid_target_policy + 1e-9), dim=-1
                    )
                    return_log_dict['target_policy_entropy/mean'] = target_policy_entropies.mean().item()
                    return_log_dict['target_policy_entropy/min'] = target_policy_entropies.min().item()
                    return_log_dict['target_policy_entropy/max'] = target_policy_entropies.max().item()
                    return_log_dict['target_policy_entropy/std'] = target_policy_entropies.std(unbiased=False).item()
        # ================================================================================

        if self.use_adaptive_entropy_weight:
            return_log_dict['adaptive_alpha'] = current_alpha.item()
            return_log_dict['adaptive_target_entropy_ratio'] = current_ratio
            return_log_dict['alpha_loss'] = alpha_loss.item()
            return_log_dict['entropy/adaptive_alpha'] = current_alpha.item()
            return_log_dict['entropy/target_ratio'] = current_ratio
            return_log_dict['entropy/alpha_loss'] = alpha_loss.item()

        if self.use_encoder_clip_annealing:
            return_log_dict['current_encoder_clip_value'] = current_clip_value
            return_log_dict['stability/current_encoder_clip_value'] = current_clip_value
        return_log_dict.update(encoder_clip_metrics(
            threshold=current_clip_value,
            applied=encoder_clip_applied,
            apply_count=self._encoder_clip_apply_count,
            scale_factor=encoder_clip_scale_factor,
            max_latent_norm=encoder_clip_max_latent_norm,
        ))

        if self.use_head_clip and self.head_clip_manager is not None:
            # Add head clip results to log (if any)
            if head_clip_results:
                for head_name, info in head_clip_results.items():
                    return_log_dict[f'head_clip/{head_name}/max_logits'] = info['max_logits']
                    return_log_dict[f'head_clip/{head_name}/threshold'] = info['threshold']
                    if info['scaled']:
                        return_log_dict[f'head_clip/{head_name}/scale_factor'] = info['scale_factor']

        if self._cfg.use_wandb:
            wandb.log({'learner_step/' + k: v for k, v in return_log_dict.items()}, step=self.env_step)
            wandb.log({"learner_iter_vs_env_step": self.train_iter}, step=self.env_step)

        # DI-engine returns a numerical zero for declared monitor variables that
        # have no observations. Keep the declaration for monitor construction,
        # but report only metrics actually produced by this learner update.
        self._observed_learn_metric_names = set(return_log_dict)
        return return_log_dict

    def monitor_weights_and_grads(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                logging.info(f"Layer: {name} | "
                      f"Weight mean: {param.data.mean():.4f} | "
                      f"Weight std: {param.data.std():.4f} | "
                      f"Grad mean: {param.grad.mean():.4f} | "
                      f"Grad std: {param.grad.std():.4f}")

    def _observation_pad_token_id(self) -> int:
        if self._cfg.model.model_type == 'conv':
            return -1
        tokenizer = getattr(self._model.tokenizer.encoder, 'tokenizer', None)
        return tokenizer.pad_token_id if tokenizer is not None else 0

    def _init_collect(self) -> None:
        """
        Overview:
            Collect mode init method. Called by ``self.__init__``. Initialize the collect model and MCTS utils.
        """
        self._collect_model = self._model
        self.pad_token_id = self._observation_pad_token_id()
        # Create a configuration copy for collect MCTS and set specific simulation count
        mcts_collect_cfg = copy.deepcopy(self._cfg)
        mcts_collect_cfg.num_simulations = self._cfg.collect_num_simulations
        if self._cfg.mcts_ctree:
            self._mcts_collect = MCTSCtree(mcts_collect_cfg)
        else:
            # NOTE: a python-tree MCTS variant for UniZero is not implemented in this fork.
            raise NotImplementedError('UniZero policy only supports mcts_ctree=True (C++ tree MCTS).')
        self._collect_mcts_temperature = 1.
        self._collect_epsilon = 0.0
        self.collector_env_num = self._cfg.collector_env_num
        if getattr(self._cfg, 'restore_collect_history', False):
            length = (self._collect_model.world_model.context_length - 2) // 2
            self._collect_history = [deque(maxlen=length) for _ in range(self.collector_env_num)]
            self._collect_history_dirty = set()
        if self._cfg.model.model_type == 'conv':
            self.last_batch_obs_collect = torch.zeros(
                (self.collector_env_num, *self._cfg.model.observation_shape), device=self._cfg.device
            )
            self.last_batch_action_collect = [-1 for i in range(self.collector_env_num)]
        elif self._cfg.model.model_type == 'mlp':
            self.last_batch_obs_collect = torch.full(
                [self.collector_env_num, self._cfg.model.observation_shape], fill_value=self.pad_token_id,
            ).to(self._cfg.device)
            self.last_batch_action_collect = [-1 for i in range(self.collector_env_num)]

    @staticmethod
    def _normalize_ready_env_id(ready_env_id, active_env_num: int) -> List[int]:
        if ready_env_id is None:
            return list(range(active_env_num))
        if isinstance(ready_env_id, set):
            return sorted(int(env_id) for env_id in ready_env_id)
        return [int(env_id) for env_id in list(ready_env_id)]

    def _select_last_infer_inputs(self, last_obs: torch.Tensor, last_actions: List, ready_env_id: List[int],
                                  total_env_num: int) -> Tuple[torch.Tensor, List]:
        """Select previous observations/actions by true env id for root KV-cache lookup."""
        if last_obs.shape[0] == total_env_num:
            last_obs_batch = last_obs[ready_env_id]
        else:
            last_obs_batch = last_obs

        if len(last_actions) == total_env_num:
            last_action_batch = [last_actions[env_id] for env_id in ready_env_id]
        else:
            last_action_batch = list(last_actions)
        return last_obs_batch, last_action_batch

    def _update_last_infer_inputs(self, obs_attr: str, action_attr: str, data: torch.Tensor,
                                  batch_action: List, ready_env_id: List[int], total_env_num: int) -> None:
        """Write current observations/actions back to per-env slots without shrinking the buffers."""
        last_obs = getattr(self, obs_attr)
        last_actions = getattr(self, action_attr)
        if last_obs.shape[0] != total_env_num or len(last_actions) != total_env_num:
            last_obs = initialize_pad_batch(
                self._cfg.model.observation_shape,
                total_env_num,
                self._cfg.device,
                pad_token_id=self.pad_token_id
            )
            last_actions = [-1 for _ in range(total_env_num)]

        if last_obs.dtype != data.dtype:
            last_obs = last_obs.to(dtype=data.dtype)
        for batch_idx, env_id in enumerate(ready_env_id):
            last_obs[env_id].copy_(data[batch_idx])
            last_actions[env_id] = batch_action[batch_idx]

        setattr(self, obs_attr, last_obs)
        setattr(self, action_attr, last_actions)

    def _forward_collect(
            self,
            data: torch.Tensor,
            action_mask: List = None,
            temperature: float = 1,
            to_play: List = [-1],
            epsilon: float = 0.25,
            ready_env_id: np.array = None,
            timestep: List = [0],
            task_id: int = None,
    ) -> Dict:
        """
        Overview:
            The forward function for collecting data in collect mode. Use model to execute MCTS search.
            Choosing the action through sampling during the collect mode.
        Arguments:
            - data (:obj:`torch.Tensor`): The input data, i.e. the observation.
            - action_mask (:obj:`list`): The action mask, i.e. the action that cannot be selected.
            - temperature (:obj:`float`): The temperature of the policy.
            - to_play (:obj:`int`): The player to play.
            - ready_env_id (:obj:`list`): The id of the env that is ready to collect.
            - timestep (:obj:`list`): The step index of the env in one episode.
            - task_id (:obj:`int`): The task id. Default is None, which means UniZero is in the single-task mode.
        Shape:
            - data (:obj:`torch.Tensor`):
                - For Atari, :math:`(N, C*S, H, W)`, where N is the number of collect_env, C is the number of channels, \
                    S is the number of stacked frames, H is the height of the image, W is the width of the image.
                - For lunarlander, :math:`(N, O)`, where N is the number of collect_env, O is the observation space size.
            - action_mask: :math:`(N, action_space_size)`, where N is the number of collect_env.
            - temperature: :math:`(1, )`.
            - to_play: :math:`(N, 1)`, where N is the number of collect_env.
            - ready_env_id: None
            - timestep: :math:`(N, 1)`, where N is the number of collect_env.
        Returns:
            - output (:obj:`Dict[int, Any]`): Dict type data, the keys including ``action``, ``distributions``, \
                ``visit_count_distribution_entropy``, ``value``, ``pred_value``, ``policy_logits``.
        """
        self._collect_model.eval()

        self._collect_mcts_temperature = temperature
        self._collect_epsilon = epsilon
        active_collect_env_num = data.shape[0]
        ready_env_id = self._normalize_ready_env_id(ready_env_id, active_collect_env_num)
        output = {i: None for i in ready_env_id}

        with torch.no_grad():
            last_obs_batch, last_action_batch = self._select_last_infer_inputs(
                self.last_batch_obs_collect, self.last_batch_action_collect, ready_env_id, self.collector_env_num
            )
            pending = getattr(self, '_collect_history_dirty', set()).intersection(ready_env_id)
            if pending:
                wm = self._collect_model.world_model
                # Root keys depend on exact encoder bytes, including batch-dependent
                # roundoff. Use the same input batch as the immediately following lookup.
                last_latents = wm.tokenizer.encode_to_obs_embeddings(last_obs_batch)
                for slot, eid in enumerate(ready_env_id):
                    if eid in pending:
                        history = self._collect_history[eid]
                        if history:
                            wm.restore_observed_root_cache(eid, history, last_latents[slot:slot + 1])
                        self._collect_history_dirty.discard(eid)
            network_output = self._collect_model.initial_inference(
                last_obs_batch, last_action_batch, data, timestep, ready_env_id=ready_env_id
            )
            latent_state_roots, reward_roots, pred_values, policy_logits = mz_network_output_unpack(network_output)

            pred_values = self._mcts_collect.value_inverse_scalar_transform_handle(pred_values).detach().cpu().numpy()
            latent_state_roots = latent_state_roots.detach().cpu().numpy()
            policy_logits = policy_logits.detach().cpu().numpy().tolist()

            legal_actions = [np.nonzero(action_mask[j])[0].tolist() for j in range(active_collect_env_num)]
            # the only difference between collect and eval is the dirichlet noise
            noises = [
                np.random.dirichlet([self._cfg.root_dirichlet_alpha] * int(sum(action_mask[j]))
                                    ).astype(np.float32).tolist() for j in range(active_collect_env_num)
            ]
            roots = MCTSCtree.roots(active_collect_env_num, legal_actions)

            roots.prepare(self._cfg.root_noise_weight, noises, reward_roots, policy_logits, to_play)

            next_latent_state_with_env = self._mcts_collect.search(roots, self._collect_model, latent_state_roots, to_play, timestep)

            # list of list, shape: ``{list: batch_size} -> {list: action_space_size}``
            roots_visit_count_distributions = roots.get_distributions()
            roots_values = roots.get_values()  # shape: {list: batch_size}


            batch_action = []
            for i, env_id in enumerate(ready_env_id):
                distributions, value = roots_visit_count_distributions[i], roots_values[i]

                if self._cfg.eps.eps_greedy_exploration_in_collect:
                    # eps greedy collect
                    action_index_in_legal_action_set, visit_count_distribution_entropy = select_action(
                        distributions, temperature=self._collect_mcts_temperature, deterministic=True
                    )
                    action = np.where(action_mask[i] == 1.0)[0][action_index_in_legal_action_set]

                    if np.random.rand() < self._collect_epsilon:
                        action = np.random.choice(legal_actions[i])
                else:
                    # normal collect
                    # NOTE: Only legal actions possess visit counts, so the ``action_index_in_legal_action_set`` represents
                    # the index within the legal action set, rather than the index in the entire action set.
                    action_index_in_legal_action_set, visit_count_distribution_entropy = select_action(
                        distributions, temperature=self._collect_mcts_temperature, deterministic=False
                    )
                    # NOTE: Convert the ``action_index_in_legal_action_set`` to the corresponding ``action`` in the entire action set.
                    action = np.where(action_mask[i] == 1.0)[0][action_index_in_legal_action_set]

                exploration_metrics = search_exploration_metrics(
                    np.asarray(policy_logits[i])[legal_actions[i]],
                    np.asarray(distributions),
                    self._collect_mcts_temperature,
                )

                next_latent_state = next_latent_state_with_env[i][action]

                if self._cfg.model.world_model_cfg.obs_type == 'text' and self._cfg.model.world_model_cfg.decode_loss_mode is not None and self._cfg.model.world_model_cfg.decode_loss_mode.lower() != 'none':
                    # Output the plain text content decoded by the decoder from the next latent state
                    predicted_next = self._collect_model.tokenizer.decode_to_plain_text(embeddings=next_latent_state, max_length=256)
                else:
                    predicted_next = None

                output[env_id] = {
                    'action': action,
                    'visit_count_distributions': distributions,
                    'visit_count_distribution_entropy': visit_count_distribution_entropy,
                    'searched_value': value,
                    'predicted_value': pred_values[i],
                    'predicted_policy_logits': policy_logits[i],
                    'timestep': timestep[i],
                    'predicted_next_text': predicted_next,
                    'simulation/depth_mean': float(self._mcts_collect.last_search_depth_mean[i]),
                    'simulation/value_mean': float(value),
                    'simulation/policy_entropy': float(visit_count_distribution_entropy),
                    **exploration_metrics,
                }
                batch_action.append(action)

            if hasattr(self, '_collect_history'):
                for slot, eid in enumerate(ready_env_id):
                    self._collect_history[eid].append((data[slot:slot + 1].detach().clone(), batch_action[slot], int(timestep[slot])))
            self._update_last_infer_inputs(
                'last_batch_obs_collect', 'last_batch_action_collect',
                data, batch_action, ready_env_id, self.collector_env_num
            )

            # This logic is a temporary workaround specific to the muzero_segment_collector.
            if active_collect_env_num < self.collector_env_num:
                logging.info(
                    f'Partial collect batch: active envs {active_collect_env_num} < total envs '
                    f'{self.collector_env_num}; preserving per-env KV cache slots.'
                )

                # If the sampling type is 'episode', it's unexpected for the number of active environments to drop,
                # as this suggests an inconsistent state or a potential issue in the collection logic.
                if getattr(self._cfg, 'sample_type', '') == 'episode':
                    logging.warning('Inconsistent state detected. `sample_type` is "episode", but the number of active environments has changed.')

        return output

    def _init_eval(self) -> None:
        """
        Overview:
            Evaluate mode init method. Called by ``self.__init__``. Initialize the eval model and MCTS utils.
        """
        self._eval_model = self._model
        self.pad_token_id = self._observation_pad_token_id()

        # Create a configuration copy for eval MCTS and set specific simulation count
        mcts_eval_cfg = copy.deepcopy(self._cfg)
        mcts_eval_cfg.num_simulations = self._cfg.eval_num_simulations
        mcts_eval_cfg.deterministic = getattr(self._cfg, 'eval_mcts_deterministic', True)

        if self._cfg.mcts_ctree:
            self._mcts_eval = MCTSCtree(mcts_eval_cfg)
        else:
            # NOTE: a python-tree MCTS variant for UniZero is not implemented in this fork.
            raise NotImplementedError('UniZero policy only supports mcts_ctree=True (C++ tree MCTS).')

        self.evaluator_env_num = self._cfg.evaluator_env_num
        self._eval_cache_env_offset = resolve_eval_cache_env_offset(
            self._eval_model.world_model.env_num,
            self._cfg.collector_env_num,
            self.evaluator_env_num,
            bool(getattr(self._cfg, 'isolate_eval_cache', False)),
        )

        if self._cfg.model.model_type == 'conv':
            self.last_batch_obs_eval = torch.zeros(
                (self.evaluator_env_num, *self._cfg.model.observation_shape), device=self._cfg.device
            )
            self.last_batch_action_eval = [-1 for i in range(self.evaluator_env_num)]
        elif self._cfg.model.model_type == 'mlp':
            self.last_batch_obs_eval = torch.full(
                [self.evaluator_env_num, self._cfg.model.observation_shape], fill_value=self.pad_token_id,
            ).to(self._cfg.device)
            self.last_batch_action_eval = [-1 for i in range(self.evaluator_env_num)]

    def _forward_eval(self, data: torch.Tensor, action_mask: list, to_play: int = -1,
                      ready_env_id: np.array = None, timestep: List = [0], task_id: int = None,) -> Dict:
        """
        Overview:
            The forward function for evaluating the current policy in eval mode. Use model to execute MCTS search.
            Choosing the action with the highest value (argmax) rather than sampling during the eval mode.
        Arguments:
            - data (:obj:`torch.Tensor`): The input data, i.e. the observation.
            - action_mask (:obj:`list`): The action mask, i.e. the action that cannot be selected.
            - to_play (:obj:`int`): The player to play.
            - ready_env_id (:obj:`list`): The id of the env that is ready to eval.
            - timestep (:obj:`list`): The step index of the env in one episode.
            - task_id (:obj:`int`): The task id. Default is None, which means UniZero is in the single-task mode.
        Shape:
            - data (:obj:`torch.Tensor`):
                - For Atari, :math:`(N, C*S, H, W)`, where N is the number of eval_env, C is the number of channels, \
                    S is the number of stacked frames, H is the height of the image, W is the width of the image.
                - For lunarlander, :math:`(N, O)`, where N is the number of eval_env, O is the observation space size.
            - action_mask: :math:`(N, action_space_size)`, where N is the number of eval_env.
            - to_play: :math:`(N, 1)`, where N is the number of eval_env.
            - ready_env_id: None
            - timestep: :math:`(N, 1)`, where N is the number of eval_env.

        Returns:
            - output (:obj:`Dict[int, Any]`): Dict type data, the keys including ``action``, ``distributions``, \
                ``visit_count_distribution_entropy``, ``value``, ``pred_value``, ``policy_logits``.
        """
        self._eval_model.eval()
        active_eval_env_num = data.shape[0]
        ready_env_id = self._normalize_ready_env_id(ready_env_id, active_eval_env_num)
        output = {i: None for i in ready_env_id}
        with torch.no_grad():
            last_obs_batch, last_action_batch = self._select_last_infer_inputs(
                self.last_batch_obs_eval, self.last_batch_action_eval, ready_env_id, self.evaluator_env_num
            )
            cache_ready_env_id = [env_id + self._eval_cache_env_offset for env_id in ready_env_id]
            network_output = self._eval_model.initial_inference(
                last_obs_batch, last_action_batch, data, timestep, ready_env_id=cache_ready_env_id
            )
            latent_state_roots, reward_roots, pred_values, policy_logits = mz_network_output_unpack(network_output)

            # if not in training, obtain the scalars of the value/reward
            pred_values = self._mcts_eval.value_inverse_scalar_transform_handle(pred_values).detach().cpu().numpy()
            latent_state_roots = latent_state_roots.detach().cpu().numpy()
            policy_logits = policy_logits.detach().cpu().numpy().tolist()  # list shape（B, A）

            legal_actions = [np.nonzero(action_mask[j])[0].tolist() for j in range(active_eval_env_num)]
            roots = MCTSCtree.roots(active_eval_env_num, legal_actions)
            roots.prepare_no_noise(reward_roots, policy_logits, to_play)
            next_latent_state_with_env = self._mcts_eval.search(roots, self._eval_model, latent_state_roots, to_play, timestep)

            # list of list, shape: ``{list: batch_size} -> {list: action_space_size}``
            roots_visit_count_distributions = roots.get_distributions()
            roots_values = roots.get_values()  # shape: {list: batch_size}

            batch_action = []

            for i, env_id in enumerate(ready_env_id):
                distributions, value = roots_visit_count_distributions[i], roots_values[i]

                # NOTE: Only legal actions possess visit counts, so the ``action_index_in_legal_action_set`` represents
                # the index within the legal action set, rather than the index in the entire action set.
                #  Setting deterministic=True implies choosing the action with the highest value (argmax) rather than
                # sampling during the evaluation phase.
                action_index_in_legal_action_set, visit_count_distribution_entropy = select_action(
                    distributions, temperature=1, deterministic=True
                )
                # NOTE: Convert the ``action_index_in_legal_action_set`` to the corresponding ``action`` in the
                # entire action set.
                action = np.where(action_mask[i] == 1.0)[0][action_index_in_legal_action_set]

                # Predict the next latent state based on the selected action and policy
                next_latent_state = next_latent_state_with_env[i][action]

                if self._cfg.model.world_model_cfg.obs_type == 'text' and self._cfg.model.world_model_cfg.decode_loss_mode is not None and self._cfg.model.world_model_cfg.decode_loss_mode.lower() != 'none':
                    # Output the plain text content decoded by the decoder from the next latent state
                    predicted_next = self._eval_model.tokenizer.decode_to_plain_text(embeddings=next_latent_state, max_length=256)
                else:
                    predicted_next = None

                output[env_id] = {
                    'action': action,
                    'visit_count_distributions': distributions,
                    'visit_count_distribution_entropy': visit_count_distribution_entropy,
                    'searched_value': value,
                    'predicted_value': pred_values[i],
                    'predicted_policy_logits': policy_logits[i],
                    'timestep': timestep[i],
                    'predicted_next_text': predicted_next,
                }
                batch_action.append(action)

            self._update_last_infer_inputs(
                'last_batch_obs_eval', 'last_batch_action_eval',
                data, batch_action, ready_env_id, self.evaluator_env_num
            )

        return output

    @staticmethod
    def _interval_env_ids(env_id, current_steps, env_num: int, interval: int) -> List[int]:
        """Return only environments whose own step counter reached ``interval``.

        The collector invokes ``reset`` after every transition and supplies a
        per-environment counter.  A global ``world_model.clear_caches()`` here
        therefore incorrectly discarded the root histories of all other
        in-flight episodes.
        """
        if current_steps is None or interval <= 0:
            return []
        if env_id is None:
            env_ids = list(range(env_num))
        elif isinstance(env_id, (int, np.integer)):
            env_ids = [int(env_id)]
        else:
            env_ids = [int(value) for value in env_id]
        if isinstance(current_steps, (list, tuple, np.ndarray, torch.Tensor)):
            steps = list(current_steps)
        else:
            steps = [current_steps] * len(env_ids)
        if len(steps) == 1 and len(env_ids) > 1:
            steps *= len(env_ids)
        return [
            env_ids[index]
            for index, step in enumerate(steps[:len(env_ids)])
            if int(step) > 0 and int(step) % interval == 0
        ]

    @staticmethod
    def _clear_env_root_caches(world_model, env_ids: List[int], label: str) -> None:
        """Clear root/raw-token caches for selected environments only."""
        if not env_ids:
            return
        valid_ids = sorted({int(eid) for eid in env_ids if int(eid) >= 0})
        if getattr(world_model, 'use_new_cache_manager', False):
            pools = getattr(getattr(world_model, 'kv_cache_manager', None), 'init_pools', [])
            for eid in valid_ids:
                if eid < len(pools):
                    pools[eid].clear()
        else:
            root_pools = getattr(world_model, 'past_kv_cache_init_infer_envs', [])
            for eid in valid_ids:
                if eid < len(root_pools):
                    root_pools[eid].clear()
        token_pools = getattr(world_model, 'past_token_context_init_infer_envs', [])
        for eid in valid_ids:
            if eid < len(token_pools):
                token_pools[eid].clear()
        logging.debug('[%s] cleared root KV/raw-token caches for envs=%s', label, valid_ids)

    def _reset_collect(self, env_id: int = None, current_steps: int = None, reset_init_data: bool = True, task_id: int = None) -> None:
        """
        Overview:
            This method resets the collection process for a specific environment. It clears caches and memory
            when certain conditions are met, ensuring optimal performance. If reset_init_data is True, the initial data
            will be reset.
        Arguments:
            - env_id (:obj:`int`, optional): The ID of the environment to reset. If None or list, the function returns immediately.
            - current_steps (:obj:`int`, optional): The current step count in the environment. Used to determine
              whether to clear caches.
            - reset_init_data (:obj:`bool`, optional): Whether to reset the initial data. If True, the initial data will be reset.
        """
        # We must handle both single int and list of ints for env_id.
        if env_id is not None:
            if isinstance(env_id, (int, np.integer)):
                env_ids_to_reset = [env_id]
            else: # Assumes it's a list
                env_ids_to_reset = [int(eid) for eid in env_id]
        else:
            env_ids_to_reset = None

        if reset_init_data:
            if hasattr(self, '_collect_history'):
                for eid in range(self.collector_env_num) if env_ids_to_reset is None else env_ids_to_reset:
                    self._collect_history[eid].clear()
                    self._collect_history_dirty.discard(eid)
            if env_ids_to_reset is None:
                self.last_batch_obs_collect = initialize_pad_batch(
                    self._cfg.model.observation_shape,
                    self._cfg.collector_env_num,
                    self._cfg.device,
                    pad_token_id=self.pad_token_id
                )
                self.last_batch_action_collect = [-1 for _ in range(self._cfg.collector_env_num)]
            else:
                reset_obs = initialize_pad_batch(
                    self._cfg.model.observation_shape,
                    len(env_ids_to_reset),
                    self._cfg.device,
                    pad_token_id=self.pad_token_id
                )
                for idx, eid in enumerate(env_ids_to_reset):
                    if 0 <= eid < self._cfg.collector_env_num:
                        self.last_batch_obs_collect[eid].copy_(reset_obs[idx])
                        self.last_batch_action_collect[eid] = -1

            # The key condition: `current_steps` is None only on the end-of-episode reset call from the collector.
        if env_ids_to_reset is not None:
            if current_steps is None:
                world_model = self._collect_model.world_model
                for eid in env_ids_to_reset:
                    # ==================== BUG FIX: Refactored Cache Clearing ====================
                    # Clear the specific environment's initial inference cache.
                    if hasattr(world_model, 'use_new_cache_manager') and world_model.use_new_cache_manager:
                        # NEW SYSTEM: Use KVCacheManager to clear per-environment cache
                        if eid < world_model.env_num:
                            world_model.kv_cache_manager.init_pools[eid].clear()
                            logging.info(f'>>> [Collector] Cleared KV cache for env_id: {eid} at episode end (NEW system).')
                    else:
                        # OLD SYSTEM: Use legacy cache dictionary
                        if eid < len(world_model.past_kv_cache_init_infer_envs):
                            world_model.past_kv_cache_init_infer_envs[eid].clear()
                            logging.info(f'>>> [Collector] Cleared KV cache for env_id: {eid} at episode end (OLD system).')
                    if hasattr(world_model, 'past_token_context_init_infer_envs') and eid < world_model.env_num:
                        world_model.past_token_context_init_infer_envs[eid].clear()
                    # =============================================================================

        # Clear only the selected environment's root cache at its interval.
        clear_interval = int(getattr(self._cfg, 'kv_cache_clear_interval', 2000))
        envs_to_clear = self._interval_env_ids(
            env_id, current_steps, self.collector_env_num, clear_interval
        )
        if envs_to_clear:
            world_model = self._collect_model.world_model
            self._clear_env_root_caches(world_model, envs_to_clear, 'Collector interval')
            if hasattr(self, '_collect_history_dirty'):
                self._collect_history_dirty.update(envs_to_clear)
            if self._cfg.empty_cuda_cache_on_cache_reset and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _reset_eval(self, env_id: int = None, current_steps: int = None, reset_init_data: bool = True, task_id: int = None) -> None:
        """
        Overview:
            This method resets the evaluation process for a specific environment. It clears caches and memory
            when certain conditions are met, ensuring optimal performance. If reset_init_data is True,
            the initial data will be reset.
        Arguments:
            - env_id (:obj:`int`, optional): The ID of the environment to reset. If None or list, the function returns immediately.
            - current_steps (:obj:`int`, optional): The current step count in the environment. Used to determine
              whether to clear caches.
            - reset_init_data (:obj:`bool`, optional): Whether to reset the initial data. If True, the initial data will be reset.
        """
        if env_id is not None:
            if isinstance(env_id, (int, np.integer)):
                env_ids_to_reset = [env_id]
            else: # Assumes it's a list
                env_ids_to_reset = [int(eid) for eid in env_id]
        else:
            env_ids_to_reset = None

        if reset_init_data:
            if task_id is not None:
                reset_obs = initialize_pad_batch(
                    self._cfg.model.observation_shape_list[task_id],
                    self._cfg.evaluator_env_num if env_ids_to_reset is None else len(env_ids_to_reset),
                    self._cfg.device,
                    pad_token_id=self.pad_token_id
                )

            else:
                reset_obs = initialize_pad_batch(
                    self._cfg.model.observation_shape,
                    self._cfg.evaluator_env_num if env_ids_to_reset is None else len(env_ids_to_reset),
                    self._cfg.device,
                    pad_token_id=self.pad_token_id
                )

            if env_ids_to_reset is None:
                self.last_batch_obs_eval = reset_obs
                self.last_batch_action_eval = [-1 for _ in range(self._cfg.evaluator_env_num)]
            else:
                for idx, eid in enumerate(env_ids_to_reset):
                    if 0 <= eid < self._cfg.evaluator_env_num:
                        self.last_batch_obs_eval[eid].copy_(reset_obs[idx])
                        self.last_batch_action_eval[eid] = -1
            logging.info(f'unizero.py task_id:{task_id} after _reset_eval: last_batch_obs_eval:{self.last_batch_obs_eval.shape}')

        # This logic handles the crucial end-of-episode cache clearing for evaluation.
        # The evaluator calls `_policy.reset([env_id])` when an episode is done.
        if env_ids_to_reset is not None:
            # The key condition: `current_steps` is None only on the end-of-episode reset call from the evaluator.
            if current_steps is None:
                world_model = self._eval_model.world_model
                cache_env_ids = [eid + getattr(self, '_eval_cache_env_offset', 0) for eid in env_ids_to_reset]
                for eid in cache_env_ids:
                    # ==================== BUG FIX: Refactored Cache Clearing ====================
                    # Clear the specific environment's initial inference cache.
                    if hasattr(world_model, 'use_new_cache_manager') and world_model.use_new_cache_manager:
                        # NEW SYSTEM: Use KVCacheManager to clear per-environment cache
                        if eid < world_model.env_num:
                            world_model.kv_cache_manager.init_pools[eid].clear()
                            logging.info(f'>>> [Evaluator] Cleared KV cache for env_id: {eid} at episode end (NEW system).')
                    else:
                        # OLD SYSTEM: Use legacy cache dictionary
                        if eid < len(world_model.past_kv_cache_init_infer_envs):
                            world_model.past_kv_cache_init_infer_envs[eid].clear()
                            logging.info(f'>>> [Evaluator] Cleared KV cache for env_id: {eid} at episode end (OLD system).')
                    if hasattr(world_model, 'past_token_context_init_infer_envs') and eid < world_model.env_num:
                        world_model.past_token_context_init_infer_envs[eid].clear()
                    # =============================================================================

                # The recurrent cache is only scratch space for the current MCTS
                # search and is safe to clear globally. Do not call clear_caches()
                # here: that also drops root histories for every still-running
                # evaluator env whenever just one asynchronous episode ends.
                if hasattr(world_model, 'use_new_cache_manager') and world_model.use_new_cache_manager:
                    world_model.kv_cache_manager.clear_recur_cache()
                else:
                    world_model.past_kv_cache_recurrent_infer.clear()
                if hasattr(world_model, 'past_token_context_recurrent_infer'):
                    world_model.past_token_context_recurrent_infer.clear()
                world_model.keys_values_wm_list.clear()
                if self._cfg.empty_cuda_cache_on_cache_reset and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return

        # Clear only the selected environment's root cache at its interval.
        clear_interval = int(getattr(self._cfg, 'kv_cache_clear_interval', 2000))
        envs_to_clear = self._interval_env_ids(
            env_id, current_steps, self.evaluator_env_num, clear_interval
        )
        if envs_to_clear:
            world_model = self._eval_model.world_model
            cache_envs_to_clear = [
                eid + getattr(self, '_eval_cache_env_offset', 0) for eid in envs_to_clear
            ]
            self._clear_env_root_caches(world_model, cache_envs_to_clear, 'Evaluator interval')
            if self._cfg.empty_cuda_cache_on_cache_reset and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _monitor_vars_learn(self) -> List[str]:
        """
        Overview:
            Register the variables to be monitored in learn mode. The registered variables will be logged in
            tensorboard according to the return value ``_forward_learn``.
        """
        base_vars = [
            # ==================== Analysis Metrics ====================
            'analysis/dormant_ratio_encoder',
            'analysis/dormant_ratio_transformer',
            'analysis/dormant_ratio_head',
            'analysis/avg_weight_mag_encoder',
            'analysis/avg_weight_mag_transformer',
            'analysis/avg_weight_mag_head',
            'analysis/e_rank_last_linear',
            'analysis/e_rank_sim_norm',
            'analysis/latent_state_l2_norms',
            'analysis/latent_action_l2_norms',
            'analysis/l2_norm_before',
            'analysis/l2_norm_after',
            'analysis/grad_norm_before',
            'analysis/grad_norm_after',

            # ==================== Step-wise Loss Analysis ====================
            'analysis/first_step_loss_value',
            'analysis/first_step_loss_policy',
            'analysis/first_step_loss_rewards',
            'analysis/first_step_loss_obs',
            'analysis/middle_step_loss_value',
            'analysis/middle_step_loss_policy',
            'analysis/middle_step_loss_rewards',
            'analysis/middle_step_loss_obs',
            'analysis/last_step_loss_value',
            'analysis/last_step_loss_policy',
            'analysis/last_step_loss_rewards',
            'analysis/last_step_loss_obs',

            # ==================== Open-loop / KV-window Diagnostics ====================
            'analysis/open_loop_latent_mse_mean',
            'analysis/open_loop_latent_mse_first',
            'analysis/open_loop_latent_mse_middle',
            'analysis/open_loop_latent_mse_last',
            'analysis/rolling_teacher_latent_mse_mean',
            'analysis/rolling_teacher_latent_mse_first',
            'analysis/rolling_teacher_latent_mse_middle',
            'analysis/rolling_teacher_latent_mse_last',
            'analysis/teacher_forced_latent_mse_mean',
            'analysis/teacher_forced_latent_mse_first',
            'analysis/rolling_context_ratio',
            'analysis/open_loop_exposure_ratio',
            'analysis/open_loop_total_ratio',

            # ==================== System Metrics ====================
            'Current_GPU',
            'Max_GPU',
            'collect_epsilon',
            'collect_mcts_temperature',
            'cur_lr_world_model',

            # ==================== Core Losses ====================
            'weighted_total_loss',
            'obs_loss',
            'policy_loss',
            'orig_policy_loss',
            'policy_entropy',
            'latent_recon_loss',
            'perceptual_loss',
            'open_loop_consistency_loss',
            'open_loop_recurrent_loss',
            'open_loop_recurrent_latent_loss',
            'open_loop_recurrent_reward_loss',
            'open_loop_recurrent_value_loss',
            'open_loop_recurrent_policy_loss',
            'target_policy_entropy',
            'reward_loss',
            'value_loss',
            'value_priority',
            'target_reward',
            'target_value',
            'transformed_target_reward',
            'transformed_target_value',

            # ==================== Gradient Norms ====================
            'total_grad_norm_before_clip_wm',

            # ==================== Temperature Parameters ====================
            'temperature_value',
            'temperature_reward',
            'temperature_policy',

            # ==================== Training Configuration ====================
            'current_policy_label_eps',
            'schedule/reward_label_eps',
            'schedule/value_label_eps',
            'adaptive_alpha',
            'adaptive_target_entropy_ratio',
            'alpha_loss',
            'current_encoder_clip_value',
            'encoder_clip/enabled',
            'encoder_clip/applied',
            'encoder_clip/apply_count',
            'encoder_clip/scale_factor',
            'encoder_clip/max_latent_norm',
            'encoder_clip/threshold',

            # ==================== Replay / PER Diagnostics ====================
            'replay/is_weight_mean',
            'replay/is_weight_std',
            'replay/is_weight_min',
            'replay/is_weight_max',
            'replay/is_weight_ess_fraction',
            'replay/value_priority_mean',
            'replay/value_priority_std',
            'replay/value_priority_min',
            'replay/value_priority_max',
            'replay/buffer_fill_fraction',
            'replay/sample_age_fraction_mean',
            'replay/sample_age_fraction_std',
            'replay/sample_oldest_quarter_fraction',
            'replay/sample_newest_quarter_fraction',

            # ==================== Gradient clipping diagnostics ====================
            'grad/clip_threshold',
            'grad/clip_applied',
            'grad/clip_scale',
            'grad/world_model_post_clip_norm',
            'grad/clip_encoder_scale',
            'grad/clip_non_encoder_scale',
            'grad/encoder_pre_clip_norm',
            'grad/non_encoder_pre_clip_norm',

            # ==================== Value calibration diagnostics ====================
            'value_calibration/pred_mean',
            'value_calibration/pred_std',
            'value_calibration/target_mean',
            'value_calibration/target_std',
            'value_calibration/bias',
            'value_calibration/mae',
            'value_calibration/rmse',
            'value_calibration/correlation',
        ]

        # ==================== [NEW] Norm and Intermediate Tensor Monitoring Variables ====================
        norm_vars = [
            # Module total norms (parameter norms)
            'norm/encoder/_total_norm',
            'norm/transformer/_total_norm',
            'norm/head_value/_total_norm',
            'norm/head_reward/_total_norm',
            'norm/head_policy/_total_norm',

            # Module total norms (gradient norms)
            'grad/encoder/_total_norm',
            'grad/transformer/_total_norm',
            'grad/head_value/_total_norm',
            'grad/head_reward/_total_norm',
            'grad/head_policy/_total_norm',
            'grad/action_embedding/_total_norm',
            'grad/head_observation/_total_norm',

            # Intermediate tensor x (Transformer output) statistics
            'norm/x_token/mean',
            'norm/x_token/std',
            'norm/x_token/max',
            'norm/x_token/min',
            'activation/x_token/feature_std_mean',
            'activation/x_token/feature_std_min',
            'activation/x_token/near_constant_fraction',

            # Detailed logits statistics (Value)
            'logits/value/mean',
            'logits/value/std',
            'logits/value/max',
            'logits/value/min',
            'logits/value/abs_max',

            # Detailed logits statistics (Policy)
            'logits/policy/mean',
            'logits/policy/std',
            'logits/policy/max',
            'logits/policy/min',
            'logits/policy/abs_max',

            # Detailed logits statistics (Reward)
            'logits/reward/mean',
            'logits/reward/std',
            'logits/reward/max',
            'logits/reward/min',
            'logits/reward/abs_max',

            # Embeddings statistics
            'embeddings/obs/norm_mean',
            'embeddings/obs/norm_std',
            'embeddings/obs/norm_max',
            'embeddings/obs/norm_min',

        ]

        head_clip_vars = []
        # Check if head_clip is enabled and manager exists
        if getattr(self, 'use_head_clip', False) and getattr(self, 'head_clip_manager', None) is not None:
            # Iterate through all enabled heads and generate corresponding monitoring keys
            for head_name in self.head_clip_manager.enabled_heads:
                head_clip_vars.append(f'head_clip/{head_name}/max_logits')
                head_clip_vars.append(f'head_clip/{head_name}/threshold')
                head_clip_vars.append(f'head_clip/{head_name}/scale_factor')


        enhanced_policy_vars = [
            # Policy logits statistics
            'policy_logits/norm',
            'policy_logits/max',
            'policy_logits/min',
            'policy_logits/std',
            # Target policy entropy statistics
            'target_policy_entropy/mean',
            'target_policy_entropy/min',
            'target_policy_entropy/max',
            'target_policy_entropy/std',
        ]

        stability_vars = [
            'stability/warning_count',  # Number of warnings issued in current check
            'stability/last_check_iter',  # Iteration that produced the cached stability metrics
        ]

        gradient_groups = (
            'encoder', 'transformer', 'action_embedding', 'head_observation',
            'head_reward', 'head_value', 'head_policy'
        )
        gradient_component_vars = ['grad_component/last_check_iter']
        gradient_component_vars.extend(
            f'grad_component/{component}/{group}'
            for component in ('obs', 'reward', 'value', 'policy')
            for group in (*gradient_groups, '_tracked_total_norm')
        )
        norm_vars.extend(
            f'grad/{group}/global_norm_fraction' for group in gradient_groups
        )

        core_metric_vars = list(DEFAULT_TB_METRIC_FILTER)

        all_vars = (
            base_vars + norm_vars + head_clip_vars + enhanced_policy_vars
            + stability_vars + gradient_component_vars + core_metric_vars
        )
        # Explicit whitelist entries may name measured metrics absent from the
        # legacy declaration (e.g. loss/obs or schedule/policy_label_eps).
        if self is not None and hasattr(self, '_cfg'):
            all_vars += list(getattr(self._cfg, 'tb_metric_filter', {}))
        # Preserve order while removing aliases that already occur in the legacy surface.
        all_vars = list(dict.fromkeys(all_vars))
        observed = getattr(self, '_observed_learn_metric_names', None)
        if observed is not None:
            all_vars = [name for name in all_vars if name in observed]
        if self is None or (
                not hasattr(self._cfg, 'log_metric') and not hasattr(self._cfg, 'tb_metric_filter')
        ):
            return all_vars
        if not getattr(self._cfg, 'log_metric', False):
            return []
        if getattr(self._cfg, 'tb_log_all', False):
            return all_vars
        metric_filter = dict(getattr(self._cfg, 'tb_metric_filter', DEFAULT_TB_METRIC_FILTER))
        return [name for name in all_vars if metric_filter.get(name, False)]


    def _state_dict_learn(self) -> Dict[str, Any]:
        """
        Overview:
            Return the state_dict of learn mode, usually including model, target_model and optimizer.
        Returns:
            - state_dict (:obj:`Dict[str, Any]`): The dict of current policy learn state, for saving and restoring.
        """
        state_dict = {
            'model': self._learn_model.state_dict(),
            'target_model': self._target_model.state_dict(),
            'optimizer_world_model': self._optimizer_world_model.state_dict(),
        }
        # ==================== START: Save Alpha Optimizer State ====================
        if self.use_adaptive_entropy_weight:
            state_dict['log_alpha'] = self.log_alpha.detach().clone()
            state_dict['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        # ===================== END: Save Alpha Optimizer State =====================
        return state_dict

    def _load_state_dict_learn(self, state_dict: Dict[str, Any]) -> None:
        """
        Overview:
            Load the state_dict variable into policy learn mode.
        Arguments:
            - state_dict (:obj:`Dict[str, Any]`): The dict of policy learn state saved before.
        """
        self._learn_model.load_state_dict(state_dict['model'])
        self._target_model.load_state_dict(state_dict['target_model'])
        if 'optimizer_world_model' in state_dict:
            self._optimizer_world_model.load_state_dict(state_dict['optimizer_world_model'])
        if self.use_adaptive_entropy_weight:
            if 'log_alpha' in state_dict:
                with torch.no_grad():
                    self.log_alpha.copy_(state_dict['log_alpha'].to(self.log_alpha.device))
            else:
                legacy_alpha = getattr(self._cfg, 'legacy_resume_adaptive_alpha', None)
                if legacy_alpha is not None:
                    legacy_alpha = float(legacy_alpha)
                    if legacy_alpha <= 0:
                        raise ValueError('legacy_resume_adaptive_alpha must be positive')
                    with torch.no_grad():
                        self.log_alpha.fill_(np.log(legacy_alpha))
                    logging.warning('Restored explicit legacy adaptive alpha=%.6g.', legacy_alpha)
                else:
                    logging.warning(
                        'Adaptive-entropy checkpoint has no log_alpha; keeping initialized alpha=%.6g. '
                        'Set legacy_resume_adaptive_alpha to restore a value recorded in external logs.',
                        self.log_alpha.exp().item(),
                    )
            if 'alpha_optimizer' in state_dict:
                self.alpha_optimizer.load_state_dict(state_dict['alpha_optimizer'])
            else:
                logging.warning('Adaptive-entropy checkpoint has no alpha_optimizer state.')

    def recompute_pos_emb_diff_and_clear_cache(self) -> None:
        """
            Overview:
            Clear the caches and precompute positional embedding matrices in the model.
        """
        if hasattr(self, '_collect_history'):
            self._collect_history_dirty.update(i for i, history in enumerate(self._collect_history) if history)
        models = []
        for attr in ('_learn_model', '_collect_model', '_eval_model', '_target_model'):
            model = getattr(self, attr, None)
            if model is not None and model not in models:
                models.append(model)

        for model in models:
            world_model = model.world_model
            # Position-difference tensors are consumed only by the legacy
            # approximate K/V rebase path.  Exact reset and raw-token rebuild
            # discard/rebuild the window instead, so recomputing these tensors
            # after every learning epoch is pure overhead.
            if (
                not self._cfg.model.world_model_cfg.rotary_emb
                and not world_model.exact_kv_window_reset
                and not world_model.rebuild_kv_window_from_tokens
            ):
                world_model.precompute_pos_emb_diff_kv()
            # All inference caches contain projections made with the old model
            # weights and must still be invalidated after learning.
            world_model.clear_caches()
        if self._cfg.empty_cuda_cache_on_cache_reset and torch.cuda.is_available():
            torch.cuda.empty_cache()
