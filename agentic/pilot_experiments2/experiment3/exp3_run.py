"""Run the command loop on a task's development seeds, one episode per run folder, several GPUs at once.

    python agentic/pilot_experiments2/experiment3/exp3_run.py --task pp_box --commander scripted --tag 20261126-d1 --gpus 4 5
    python agentic/pilot_experiments2/experiment3/exp3_run.py --task sit_sofa --commander qwen --tag 20261126-q1 --gpus 1 \\
        --seeds 91000 91001 --vlm-model <qwen weights folder>

Without --episodes only the development seeds of exp3_harness.json are accepted (training-
distribution layouts; debugging never touches the evaluation episodes). The formal run uses the 60
official evaluation episodes of the task (plan v3, section 2 item 2): --episodes <list> from
exp3_eval_episodes.py together with --formal, and only once the configuration is frozen. Run folders
are named exp3dev-<task>-<commander>-<tag>-s<seed>, or exp3eval-<task>-<commander>-<tag>-g<group>r<repeat>. A run that ends without Arena's verdict (the simulator
crashed or hung) is moved to <runs>/infra-failed/ and tried again, so only played episodes count.
Each run is judged afterwards with exp3_judge.py.

Experiment 4 runs its ladder with the same runner: --config <its harness> --prefix exp4 (a configuration that
extends this one; see kimodo_vla.agent.commander.load_config). Defaults are experiment 3's.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'scripts'))  # agentic/scripts: paths.py and the launcher
from paths import AGENTIC as ROOT, REPO, RUNS
sys.path.insert(0, str(REPO))
from kimodo_vla.agent.commander import load_config  # noqa: E402

CONFIG = HERE/'exp3_harness.json'


def played(run):
    try:
        # A simulator or policy-server crash ('sim_error', e.g. a GPU another job filled) is not a played episode.
        return json.loads((run/'episode.json').read_text()).get('failure_reason') not in (None, 'sim_error')
    except (OSError, ValueError):
        return False


def fill_summary(run):
    """The loop writes loop/summary.json only when it ends the episode itself (done, a budget). When Arena ends it
    (its step limit, a fall, its own success check) there is none: write one from the logs, marked as such."""
    loop = run/'loop'
    if not loop.is_dir() or (loop/'summary.json').exists() or not played(run):
        return False
    lines = lambda name: [json.loads(l) for l in (loop/name).read_text().splitlines() if l.strip()] if (loop/name).exists() else []
    commands, calls, steps = lines('commands.jsonl'), lines('vlm.jsonl'), lines('steps.jsonl')
    episode = json.loads((run/'episode.json').read_text())
    (loop/'summary.json').write_text(json.dumps({
        'end_reason': 'arena_ended', 'arena_failure_reason': episode.get('failure_reason'),
        'time': steps[-1]['time'] if steps else None, 'commands': sum(c['kind'] == 'start' for c in commands),
        'commander_calls': len(calls), 'written_by': 'exp3_run.fill_summary (the loop did not end the episode)'}, indent=1))
    return True


lock_print = threading.Lock()


def work(gpu, jobs, args, lock):
    while True:
        try:
            name, seed, episode = jobs.get_nowait()
        except queue.Empty:
            return
        run = RUNS/name
        # One runner per run name: a second runner on the same name would put two simulators in one folder.
        lock = RUNS/f'{name}.lock'
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            with lock_print:
                print(f'{name}: another runner holds {lock.name}; skipped (delete the lock only if no runner is alive)', flush=True)
            continue
        attempt = refused = 0
        while attempt < args.tries and not played(run):
            if run.exists():
                failed = RUNS/'infra-failed'/f'{run.name}-{int(time.time())}'
                failed.parent.mkdir(exist_ok=True)
                shutil.move(run, failed)
            command = [sys.executable, 'scripts/run_oracle.py', '--run-id', name, '--command-loop', str(args.config),
                       '--commander', args.commander, '--task', args.task, '--seed', str(seed), '--condition', args.condition,
                       *(['--episode-seed', str(episode['episode_seed']), '--repeat-idx', str(episode['repeat_idx'])] if episode else []),
                       '--sim-gpu', str(gpu), '--policy-gpu', str(gpu), '--share-policy-sim-gpu', '--steps', str(args.steps),
                       *(['--vlm-model', str(args.vlm_model)] if args.vlm_model else []), *args.extra]
            with (RUNS/f'{name}.launch.log').open('a') as log:
                done = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            with lock:
                print(f'seed {seed} gpu {gpu} try {attempt+1}: exit {done.returncode}, played {played(run)}', flush=True)
            if done.returncode and not run.exists() and refused < args.refusals:
                refused += 1      # the launcher refused the GPU before anything started; ask again later
                time.sleep(60)
                continue
            attempt += 1
            time.sleep(20)
        fill_summary(run)
        lock.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['pp_box', 'sit_sofa', 'vision_navi', 'dd_basket'])
    p.add_argument('--commander', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--gpus', type=int, nargs='+', required=True)
    p.add_argument('--seeds', type=int, nargs='*', help='Default: every development seed of the task')
    p.add_argument('--episodes', type=Path, help='Evaluation-episode list (exp3_eval_episodes.py); needs --formal')
    p.add_argument('--formal', action='store_true', help='Allow the evaluation episodes: only for the formal run')
    p.add_argument('--condition', default='dev')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--vlm-model', type=Path)
    p.add_argument('--tries', type=int, default=2)
    p.add_argument('--refusals', type=int, default=30)
    p.add_argument('--config', type=Path, default=CONFIG, help='Command-loop configuration (default: experiment 3\'s)')
    p.add_argument('--prefix', default='exp3', help='Run folder prefix: <prefix>dev-... / <prefix>eval-...')
    p.add_argument('extra', nargs='*', help='Passed to run_oracle.py after --')
    a = p.parse_args()
    a.config = a.config.resolve()
    config = load_config(a.config)
    if a.commander not in config['commanders']:
        raise SystemExit(f'Unknown commander {a.commander!r}')
    jobs = queue.Queue()
    if a.episodes:
        if not a.formal or a.seeds:
            raise SystemExit('Evaluation episodes need --formal and no --seeds: they are for the formal run only')
        episodes = json.loads(a.episodes.read_text())
        if any(e['task'] != a.task for e in episodes):
            raise SystemExit(f'The list holds episodes of another task than {a.task}')
        for e in episodes:
            jobs.put((f"{a.prefix}eval-{a.task}-{a.commander}-{a.tag}-g{e['group_seed']}r{e['repeat_idx']:02d}", e['group_seed'], e))
    else:
        # development seeds, and the untouched ones kept for checking a fixed rule on new layouts
        allowed = config['tasks'][a.task]['dev_seeds']+config['tasks'][a.task].get('check_seeds', [])
        seeds = a.seeds or allowed
        if set(seeds)-set(allowed):
            raise SystemExit(f'Only development seeds of {a.task}: {allowed}')
        for seed in seeds:
            jobs.put((f'{a.prefix}dev-{a.task}-{a.commander}-{a.tag}-s{seed}', seed, None))
    lock = threading.Lock()
    threads = [threading.Thread(target=work, args=(gpu, jobs, a, lock)) for gpu in a.gpus]
    for t in threads:
        t.start()
        time.sleep(30)   # stagger simulator start-ups
    for t in threads:
        t.join()


if __name__ == '__main__':
    main()
