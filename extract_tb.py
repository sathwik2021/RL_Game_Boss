"""Extract win_rate_tank and training diagnostics from recent player training runs."""
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import os

base = r'D:\Documents\RL game boss\logs\players'

# Check all PPO runs, sorted by modification time to find the 150k tank run
import os, time

run_dirs = []
for name in os.listdir(base):
    full = os.path.join(base, name)
    if os.path.isdir(full):
        # get mtime of the tfevents file inside
        for f in os.listdir(full):
            if f.startswith("events.out.tfevents"):
                mtime = os.path.getmtime(os.path.join(full, f))
                run_dirs.append((mtime, name, full))

run_dirs.sort()  # oldest first

for mtime, name, path in run_dirs[-6:]:   # last 6 runs
    print(f"\n{'='*60}")
    print(f"Run: {name}  [{time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))}]")
    try:
        ea = EventAccumulator(path)
        ea.Reload()
        tags = ea.Tags().get('scalars', [])

        for tag in ['eval_arch/win_rate_tank',
                    'eval_arch/mean_win_rate',
                    'rollout/ep_len_mean',
                    'rollout/ep_rew_mean',
                    'train/approx_kl',
                    'train/value_loss']:
            if tag in tags:
                events = ea.Scalars(tag)
                # Print every 5th event to keep log readable
                vals = [f"step={e.step}:{e.value:.1f}" for i, e in enumerate(events) if i % 5 == 0 or i == len(events)-1]
                print(f"  {tag}:")
                print(f"    {vals}")
            else:
                print(f"  {tag}: [not recorded]")
    except Exception as ex:
        print(f"  ERROR: {ex}")
