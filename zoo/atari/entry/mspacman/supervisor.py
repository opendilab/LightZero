"""Keep one experiment progressing through resource failures, never silently fresh-restart."""
import argparse
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def occupied_gpus(lock_dir):
    # Operators may identify a known background process by PID and kernel start time.
    exempt = lock_dir / 'shareable_process.json'
    allowed_pid = None
    if exempt.exists():
        identity = json.loads(exempt.read_text())
        stat = Path('/proc') / str(identity['pid']) / 'stat'
        try:
            if (Path('/proc/sys/kernel/random/boot_id').read_text().strip() == identity['boot_id'] and
                    stat.read_text().rsplit(')', 1)[1].split()[19] == str(identity['start_ticks'])):
                allowed_pid = str(identity['pid'])
        except FileNotFoundError:
            pass
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                          '--format=csv,noheader,nounits'], text=True)
    occupied = set()
    for line in processes.splitlines():
        uuid, pid = (item.strip() for item in line.split(','))
        if pid != allowed_pid:
            occupied.add(uuid)
    return occupied


@lru_cache(maxsize=1)
def visible_gpu_uuids():
    """Resolve CUDA ordinals in a short-lived process so the supervisor holds no CUDA context."""
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        return None
    command = ('import torch; '
               'print(*[torch.cuda.get_device_properties(i).uuid for i in range(torch.cuda.device_count())])')
    output = subprocess.check_output([sys.executable, '-c', command], text=True)
    if not output.strip():
        raise RuntimeError('CUDA_VISIBLE_DEVICES exposes no GPU to this experiment')
    return {f'GPU-{uuid}' for uuid in output.split()}


def choose_gpu(lock_dir, excluded=(), minimum_free_mib=24576, preferred_uuid=None, idle_only=False):
    allowed = visible_gpu_uuids()
    readings = {}
    for _ in range(5):
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.free',
                                          '--format=csv,noheader,nounits'], text=True)
        for line in output.splitlines():
            index, uuid, utilization, free = [part.strip() for part in line.split(',')]
            readings.setdefault(uuid, []).append((int(index), float(utilization), int(free)))
        time.sleep(1)
    choices = []
    for uuid, samples in readings.items():
        index = samples[0][0]
        if allowed is not None and uuid not in allowed:
            continue
        if index in excluded or min(s[2] for s in samples) < minimum_free_mib:
            continue
        choices.append(dict(uuid=uuid, index=index, mean_util=sum(s[1] for s in samples) / len(samples),
                            min_free_mib=min(s[2] for s in samples)))
    choices.sort(key=lambda g: (preferred_uuid is not None and g['uuid'] != preferred_uuid,
                                g['mean_util'], -g['min_free_mib']))
    lock_dir.mkdir(exist_ok=True)
    busy = occupied_gpus(lock_dir) if idle_only else set()
    for gpu in choices:
        if gpu['uuid'] in busy:
            continue
        stream = (lock_dir / (gpu['uuid'] + '.lock')).open('a+')
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            continue
        return gpu, stream
    return None, None


def retryable(code, failure):
    return code in (75, -9, 137) or failure.get('recoverable', False)


def final_evaluation(job, spec):
    if not spec.get('heldout', True) or job.parent.name != 'runs' or (job / 'heldout/result.json').exists():
        return
    while True:
        gpu, lease = choose_gpu(Path(spec['gpu_lock_dir']), minimum_free_mib=spec['minimum_free_mib'],
                                idle_only=spec.get('idle_gpu_only', False))
        if gpu is not None:
            break
        time.sleep(30)
    with lease, (job / 'heldout.log').open('a') as log:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'], PYTHONPATH=str(job / 'source'),
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable, str(Path(__file__).with_name('heldout.py')), '--job', str(job)],
                       cwd=job / 'source', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    job = args.job.resolve()
    spec = json.loads((job / 'job.json').read_text())
    job_lock = (job / '.supervisor.lock').open('a+')
    fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    controller_file = job / 'controller.json'
    if controller_file.exists():
        previous = json.loads(controller_file.read_text())
        if previous.get('state') == 'completed':
            final_evaluation(job, spec)
            return
        if previous.get('state') == 'failed_requires_attention':
            raise SystemExit(f"Inspect the failed attempt in {job} before restarting")
    # A worker survives an unexpected supervisor exit because it owns a separate
    # session. Reconcile the exact job and worker identity before allocating a GPU.
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv = (proc / 'cmdline').read_bytes().split(b'\0')
            pid = int(proc.name)
            if (os.getpgid(pid) == pid and os.fsencode(str(Path(__file__).resolve().with_name('worker.py'))) in argv
                    and b'--job' in argv and argv[argv.index(b'--job') + 1] == os.fsencode(str(job))):
                os.killpg(pid, signal.SIGTERM)
                for _ in range(100):
                    if not proc.exists() or (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                        break
                    time.sleep(.1)
                else:
                    os.killpg(pid, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    from zoo.atari.entry.mspacman.resilient_core import latest_checkpoint
    runtime = Path(__file__).resolve().parent
    stopping = False
    worker = None
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if worker is not None and worker.poll() is None:
            os.killpg(worker.pid, signal.SIGTERM)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    failures = 0
    next_attempt = len(list((job / 'attempts').glob('attempt_*'))) if (job / 'attempts').exists() else 0
    while not stopping:
        gpu, gpu_lock = choose_gpu(Path(spec['gpu_lock_dir']), spec.get('excluded_gpus', []),
                                   spec.get('minimum_free_mib', 24576),
                                   spec.get('first_gpu_uuid') if next_attempt == 0 else None,
                                   idle_only=spec.get('idle_gpu_only', False))
        if gpu is None:
            write_json(job / 'controller.json', dict(state='waiting_for_gpu', supervisor_pid=os.getpid(), updated_at=time.time()))
            time.sleep(30)
            continue
        algorithm = json.loads((job / 'recipe.json').read_text())['create']['policy']['type']
        optimizer_key = 'optimizer' if algorithm == 'muzero' else 'optimizer_world_model'
        checkpoint = latest_checkpoint(job / 'checkpoints', spec.get('initial_checkpoint'), optimizer_key)
        if next_attempt > 0 and checkpoint is None:
            # Reinitialization is allowed only when no learner ever got past
            # construction (which always writes a step-zero checkpoint).
            previous = job / 'attempts' / f'attempt_{next_attempt - 1:03d}'
            previous_failure = previous / 'failure.json'
            safe_initialization_retry = (previous_failure.exists() and
                json.loads(previous_failure.read_text()).get('phase') == 'initialization' and
                not (previous / 'status.json').exists() and spec.get('initial_checkpoint') is None)
            if not safe_initialization_retry:
                raise RuntimeError('No valid recovery checkpoint exists; refusing to silently restart from zero.')
        while (job / f'attempt_{next_attempt:03d}.log').exists():
            next_attempt += 1
        attempt = job / 'attempts' / f'attempt_{next_attempt:03d}'
        attempt.parent.mkdir(exist_ok=True)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', WANDB_MODE='disabled',
                   PYTHONPATH=os.pathsep.join(filter(None, (str(job / 'source'), os.environ.get('PYTHONPATH')))),
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        command = [sys.executable, '-u', str(runtime / 'worker.py'), '--job', str(job), '--attempt', str(attempt)]
        if checkpoint:
            command += ['--resume', checkpoint]
        with (job / f'attempt_{next_attempt:03d}.log').open('x') as stream:
            worker = subprocess.Popen(command, cwd=job / 'source', env=env, stdin=subprocess.DEVNULL,
                                      stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                      pass_fds=(gpu_lock.fileno(),))
        state = dict(state='running', pid=worker.pid, supervisor_pid=os.getpid(), attempt=str(attempt),
                     command=command, gpu=gpu, resume_from=checkpoint, started_at=time.time(), budget=spec['budget'])
        write_json(job / 'controller.json', state)
        with (job / 'attempt_history.jsonl').open('a') as stream:
            stream.write(json.dumps(state) + '\n')
        while worker.poll() is None:
            state['updated_at'] = time.time()
            status_file = attempt / 'status.json'
            if status_file.exists():
                state['training'] = json.loads(status_file.read_text())
            write_json(job / 'controller.json', state)
            time.sleep(15)
        code = worker.returncode
        # Clean only this worker's subprocess environment group, including after OOM.
        try:
            os.killpg(worker.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        gpu_lock.close()
        failure_file = attempt / 'failure.json'
        failure = json.loads(failure_file.read_text()) if failure_file.exists() else {}
        status_file = attempt / 'status.json'
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        state.update(returncode=code, finished_at=time.time(), failure=failure, training=status)
        if stopping:
            state['state'] = 'stopped_by_signal'
        elif code == 0 and status.get('state') == 'completed' and (
                status.get('envstep', 0) >= spec['budget'] or
                (spec.get('allow_score_stop') and status.get('stop_reason') == 'score_threshold')):
            state['state'] = 'completed'
        elif retryable(code, failure):
            state['state'] = 'recovering'
        else:
            state['state'] = 'failed_requires_attention'
        write_json(job / 'controller.json', state)
        if state['state'] == 'completed':
            final_evaluation(job, spec)
        if state['state'] == 'failed_requires_attention':
            raise SystemExit(f'Training failed; inspect {attempt}')
        if state['state'] != 'recovering':
            return
        failures += 1
        next_attempt += 1
        time.sleep(min(spec.get('retry_delay_seconds', 30) * failures, 300))


if __name__ == '__main__':
    main()
