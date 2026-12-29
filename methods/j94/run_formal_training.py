"""J94 正式训练并行调度器：每个 (arm, seed) 在独立子进程运行 run_training，带文件锁防重复启动。

用法示例（后台）：
  python -m methods.j94.run_formal_training --arm full --seeds 42 43 44 --updates 3000 --workers 4 --max_parallel 3
  python -m methods.j94.run_formal_training --arm R4 --seeds 42 43 44 --updates 3000 --workers 4 --max_parallel 3
"""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path


def _run_one_worker(arm, seed, updates, workers, out_root):
    from methods.j94.train import run_training
    return run_training(arm=arm, seed=int(seed), updates=int(updates), device='cuda',
                        workers=int(workers), out_root=out_root, save_interval=250,
                        initial_wm_only=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['full', 'R4'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--updates', type=int, default=3000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max_parallel', type=int, default=3)
    ap.add_argument('--out_root', default='experiments/J94-v2b')
    args = ap.parse_args()

    lock_path = Path(f'/tmp/j94_formal_{args.arm}_lockfile')
    lf = open(lock_path, 'w')
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f'Scheduler for {args.arm} already running; exiting duplicate invocation.', flush=True)
        return

    arm_dir_name = 'J94-full' if args.arm == 'full' else 'R4'
    out_base = Path(args.out_root) / arm_dir_name
    out_base.mkdir(parents=True, exist_ok=True)
    sched_dir = Path(args.out_root) / '_schedulers'
    sched_dir.mkdir(parents=True, exist_ok=True)
    if (sched_dir / f"{args.arm}_seeds_summary.json").exists():
        print("Existing scheduler results preserved. Use a fresh out_root for a new run.")
        return
    log_path = sched_dir / f'{args.arm}_scheduler.log'

    pending = list(args.seeds)
    running = {}  # seed -> (proc, logfile_handle, out_dir)
    finished = {}

    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(log_path, 'a') as f:
            f.write(line + '\n')

    while pending or running:
        while pending and len(running) < args.max_parallel:
            seed = pending.pop(0)
            run_dir = out_base / str(seed) / 'run1'
            summary_file = run_dir / 'train_summary.json'
            if summary_file.exists():
                log(f'skip seed {seed} ({args.arm}) because train_summary.json already exists')
                finished[seed] = dict(skipped_existing=True, returncode=0, ok=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            flog = open(run_dir / 'train.log', 'x')
            cmd = [sys.executable, '-m', 'methods.j94.run_formal_training',
                   '--worker_one', str(seed), '--arm', args.arm,
                   '--updates', str(args.updates), '--workers', str(args.workers),
                   '--out_root', args.out_root]
            # pass hidden worker flag via env to avoid extra argparse flag
            env = dict(**__import__('os').environ, J94_FORMAL_WORKER_ONE=str(seed))
            cmd = [sys.executable, '-c',
                   'import os, sys; from methods.j94.run_formal_training import _run_one_worker; '
                   f'_run_one_worker("{args.arm}", {seed}, {args.updates}, {args.workers}, "{args.out_root}")']
            proc = subprocess.Popen(cmd, stdout=flog, stderr=subprocess.STDOUT)
            running[seed] = (proc, flog, run_dir)
            log(f'started {args.arm} seed {seed} pid={proc.pid} out={run_dir}')
        time.sleep(15.0)
        for seed, (proc, flog, run_dir) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                flog.close()
                del running[seed]
                ok = rc == 0 and (run_dir / 'train_summary.json').exists()
                finished[seed] = dict(returncode=int(rc), ok=bool(ok))
                log(f'finished {args.arm} seed {seed} returncode={rc} ok={ok}')

    out_summary = sched_dir / f'{args.arm}_seeds_summary.json'
    out_summary.write_text(json.dumps(dict(arm=args.arm, updates=args.updates, workers=args.workers,
                                          max_parallel=args.max_parallel, results=finished), indent=2))
    log(f'all done: {finished}')


if __name__ == '__main__':
    main()
