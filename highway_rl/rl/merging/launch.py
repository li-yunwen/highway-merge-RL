"""Launch three isolated CUDA workers and display progress from their atomic snapshots."""
import argparse
import json
import os
import subprocess
import sys
import time

from .config import HELDOUT, MODELS, N, ROOT, STEPS, TRAIN_SEEDS, UPDATES, VALIDATION


def duration(seconds):
    h,s = divmod(round(seconds),3600)
    return f'{h:02}:{s//60:02}:{s%60:02}'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',nargs=len(TRAIN_SEEDS),required=True)
    ids=parser.parse_args().gpus
    if len(set(ids)) != len(TRAIN_SEEDS):
        parser.error('Assign three distinct GPUs')
    ROOT.mkdir(parents=True,exist_ok=True)
    workers=[]
    for seed,gpu in zip(TRAIN_SEEDS, ids):
        (ROOT/f'progress_{seed}.json').unlink(missing_ok=True)
        with (ROOT/f'seed_{seed}.log').open('a') as log:
            workers.append(subprocess.Popen(
                [sys.executable,'-B','-u','-m','highway_rl.rl.merging.train',str(seed)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT))
    # Estimate later models by nominal physics ticks until their own speed is known.
    remaining = {kind: len(MODELS) - i - 1 for i, kind in enumerate(MODELS)}
    while True:
        lines=['SEED GPU   MODEL     UPDATES       DONE     DEC/S   MODEL ETA   SEED ETA']
        for seed, worker, gpu in zip(TRAIN_SEEDS, workers, ids):
            p=ROOT/f'progress_{seed}.json'
            code=worker.poll()
            if code is not None or not p.exists():
                state='starting' if code is None else ('finished' if code==0 else f'FAILED ({code})')
                lines.append(f'{seed:4} {gpu:<5} {state}')
                continue
            info=json.loads(p.read_text())
            i,rate=info['update'],info['rate']
            batch = N * STEPS[info['model']]
            eta=duration((UPDATES-i)*batch/rate) if rate else '--:--:--'
            seed_eta=duration((UPDATES*(1+remaining[info['model']])-i)*batch/rate) if rate else '--:--:--'
            lines.append(f"{seed:4} {gpu:<5} {info['model']:<8} {i:4}/{UPDATES}   {100*i/UPDATES:5.1f}% {rate:9.0f}   {eta}    {seed_eta}")
        display='\n'.join(lines)+'\n'
        (ROOT/'progress.txt').write_text(display)
        print(('\033[2J\033[H' if sys.stdout.isatty() else '')+display,flush=True)
        if all(w.poll() is not None for w in workers):
            break
        time.sleep(5)
    if any(w.returncode for w in workers):
        sys.exit(f'Check {ROOT}/seed_*.log and relaunch to resume.')
    episodes = (len(VALIDATION) + len(HELDOUT)) * (1 + len(MODELS) * len(TRAIN_SEEDS))
    print(f'Evaluating {episodes:,} episodes on CPU',flush=True)
    subprocess.run([sys.executable,'-B','-u','-m','highway_rl.rl.merging.evaluate'],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    (ROOT/'progress.txt').write_text(f'Complete. {episodes:,} episodes saved in episodes.csv\n')


if __name__=='__main__':
    main()
