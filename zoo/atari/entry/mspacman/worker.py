"""One recoverable training attempt, with immutable input configuration."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    spec = json.loads((args.job / 'job.json').read_text())
    args.attempt.mkdir(parents=True, exist_ok=False)
    import torch
    from easydict import EasyDict
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., spec.get('memory_cap_gib', 20) * 1024**3 / total))
    from zoo.atari.entry.mspacman.segment_experiment import atomic_json
    from zoo.atari.entry.mspacman.resilient_core import atomic_torch_save, GPUResourcePressure
    from zoo.atari.entry.mspacman.resilient_experiment import ResilientExperiment
    import ding.worker.learner.learner_hook as hook
    hook.save_file = lambda path, data, *a, **kw: atomic_torch_save(path, data)
    requested = json.loads((args.job / 'recipe.json').read_text())
    cfg, create = EasyDict(requested['main']), EasyDict(requested['create'])
    if create.policy.type == 'muzero':
        from lzero.entry.train_muzero_segment import train_muzero_segment as train
        optimizer_key = 'optimizer'
    else:
        from lzero.entry.train_unizero_segment import train_unizero_segment as train
        optimizer_key = 'optimizer_world_model'
    cfg.exp_name = os.path.relpath(args.attempt.resolve(), Path.cwd())
    cfg.policy.resume_buffer_min_transitions = spec.get('warmup_transitions', 10000)
    cfg.policy.periodic_ckpt_keep_last = 2
    cfg.policy.ignore_checkpoint_save_errors = False
    cfg.policy.use_wandb = False
    cfg.policy.learn.learner.hook.save_ckpt_after_iter = 50000
    atomic_json(args.attempt / 'requested_config.json', dict(main=cfg, create=create))
    manifest = dict(spec, pid=os.getpid(), attempt=str(args.attempt), resume_from=args.resume,
                    visible_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), python=sys.executable,
                    torch=torch.__version__, environment_protocol='atari_ready_obs_v3',
                    collector_episode_life=cfg.env.get('collector_episode_life', True),
                    learner_replay_context=cfg.policy.get('learner_replay_context', False))
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        manifest['resume_counters'] = {k: checkpoint[k] for k in ('last_step', 'last_iter')}
        manifest['optimizer_states'] = len(checkpoint[optimizer_key]['state'])
        del checkpoint
    atomic_json(args.attempt / 'manifest.json', manifest)
    experiment = ResilientExperiment(args.attempt, args.job, spec.get('eval_interval', 100000), spec['budget'],
                    save_updates=spec.get('save_updates', 1000), memory_headroom_gib=spec.get('headroom_gib', 12),
                    pressure_timeout=spec.get('pressure_timeout', 600), inject_oom_after=spec.get('inject_oom_after'))
    try:
        train([cfg, create], seed=spec['seed'], model_path=args.resume, max_env_step=spec['budget'], experiment=experiment)
    except (torch.cuda.OutOfMemoryError, GPUResourcePressure) as error:
        # Do not serialize possibly partially updated model/optimizer after an OOM.
        # The supervisor selects a checkpoint made at a completed-update boundary.
        atomic_json(args.attempt / 'failure.json', dict(recoverable=True, error=repr(error), traceback=traceback.format_exc()))
        raise SystemExit(75)
    except BaseException as error:
        atomic_json(args.attempt / 'failure.json', dict(recoverable=False, error=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # CUDA initialization/model-load OOMs happen before the training try-block.
        import torch
        if isinstance(error, torch.cuda.OutOfMemoryError):
            attempt = Path(sys.argv[sys.argv.index('--attempt') + 1])
            attempt.mkdir(parents=True, exist_ok=True)
            (attempt / 'failure.json').write_text(json.dumps(dict(recoverable=True, phase='initialization', error=repr(error))) + '\n')
            raise SystemExit(75)
        raise
