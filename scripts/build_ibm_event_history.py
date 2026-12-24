"""Create two lagged per-account observation groups strictly before each IBM event."""
import argparse
from pathlib import Path

import numpy as np

HORIZON = 2
CHANNELS = 4


def time_groups(accounts, times, amounts):
    order = np.lexsort((times, accounts))
    ordered_accounts, ordered_times = accounts[order], times[order]
    distinct = np.r_[True, (ordered_accounts[1:] != ordered_accounts[:-1]) |
                     (ordered_times[1:] != ordered_times[:-1])]
    starts = np.flatnonzero(distinct)
    sizes = np.diff(np.r_[starts, len(order)])
    group_times, group_accounts = ordered_times[starts], ordered_accounts[starts]
    group_amounts = np.add.reduceat(amounts[order], starts, dtype=np.float64)/sizes
    memberships = np.empty(len(order), dtype=np.int32)
    memberships[order] = np.repeat(np.arange(len(starts), dtype=np.int32), sizes)
    return memberships, group_accounts, group_times, sizes, group_amounts


def features_for(accounts, times, amounts, out):
    memberships, group_accounts, group_times, sizes, group_amounts = time_groups(accounts, times, amounts)
    for start in range(0, len(accounts), 250_000):
        stop = min(start+250_000, len(accounts))
        block = np.zeros((stop-start, HORIZON, CHANNELS), dtype=np.float32)
        for lag in range(1, HORIZON+1):
            group = memberships[start:stop] - lag
            safe = np.maximum(group, 0)
            valid = (group >= 0) & (group_accounts[safe] == accounts[start:stop])
            selected = group[valid]
            gap = times[start:stop][valid] - group_times[selected]
            if (gap <= 0).any():
                raise ValueError("Non-causal account history")
            block[valid, HORIZON-lag, 0] = 1
            block[valid, HORIZON-lag, 1] = np.log1p(gap/60)
            block[valid, HORIZON-lag, 2] = np.log1p(sizes[selected])
            block[valid, HORIZON-lag, 3] = group_amounts[selected]
        out[start:stop] = block


def build(data):
    target = data/"event_history.npy"
    if target.exists():
        raise FileExistsError(target)
    pending = target.with_suffix(".pending")
    if pending.exists():
        raise FileExistsError(pending)
    accounts, times, x = [np.load(data/f"{name}.npy", mmap_mode="r", allow_pickle=False)
                          for name in ("endpoints", "times", "features")]
    result = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32,
                                       shape=(len(times), HORIZON, CHANNELS*2))
    for role, column in enumerate((1, 0)):
        features_for(accounts[role], times, x[:, column], result[:, :, role*CHANNELS:(role+1)*CHANNELS])
    result.flush()
    del result
    pending.rename(target)
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/ibm-hi-small-phase2"))
    args = parser.parse_args()
    build(args.data)
