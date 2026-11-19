"""The width of a phase's policy: how far each of its snapshots spreads its moves.

`snapshot_widths(folder)` takes a fixed sample of the positions the phase's games left in
FOLDER/replay - decisions of the network with two moves or more - and, for every snapshot in
FOLDER/snapshots not measured yet, the policy's entropy over its legal moves, averaged over the
sample: 0 when it always names one move, log(k) when it spreads evenly over k. The lines go to
FOLDER/width.jsonl, one a snapshot. The phases that imitate a teacher log no entropy of their own;
the PPO phases log the entropy of their training batches (`loss_entropy`), which the charts draw
for them.

    python -m deepttr.width RUN/phase03 [--device cuda:1]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from deepttr import net as netmod
from deepttr.net import OBS_KEYS
from deepttr.train import replay as R

POSITIONS, SEED, CHUNK = 4000, 7, 500


def sample_positions(folder: Path, n: int = POSITIONS, seed: int = SEED) -> dict | None:
    """A fixed sample of the decisions with two moves or more in the phase's shards (lessons left
    out), the same for every snapshot; None without shards."""
    shards = sorted((folder / "replay").glob("*.npz"))
    if not shards:
        return None
    parts = []
    for p in shards:
        r = R.read_shard(p)
        keep = (np.asarray(r["legal"]).sum(1) > 1) & (np.asarray(r.get("lesson", np.zeros(len(r["legal"])))) == 0)
        parts.append({k: np.asarray(r[k])[keep] for k in OBS_KEYS})
    pool = {k: np.concatenate([p[k] for p in parts]) for k in OBS_KEYS}
    rows = len(pool["legal"])
    if rows == 0:
        return None
    pick = np.sort(np.random.default_rng(seed).choice(rows, size=min(n, rows), replace=False))
    return {k: v[pick] for k, v in pool.items()}


@torch.inference_mode()
def entropy(network, obs: dict, device: str) -> float:
    """The policy's mean entropy over the legal moves of `obs`."""
    total, rows = 0.0, len(obs["legal"])
    for i in range(0, rows, CHUNK):
        x = {k: torch.as_tensor(v[i:i + CHUNK].astype(np.float32) if v.dtype == np.float16 else v[i:i + CHUNK]).to(device)
             for k, v in obs.items()}
        logp = torch.log_softmax(network(x)["logits"].float(), -1)
        p = logp.exp()
        total += float(-(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1).sum())
    return total / rows


def snapshot_widths(folder: Path, device: str = "cpu") -> int:
    """The width of every snapshot of a phase not in FOLDER/width.jsonl yet -> how many it added."""
    obs = sample_positions(folder)
    if obs is None:
        return 0
    out = folder / "width.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(int(json.loads(line)["step"]))
            except (ValueError, KeyError, TypeError):
                pass
    added = 0
    for snap in sorted((folder / "snapshots").glob("*.pt")):
        m = re.fullmatch(r"(\d+)\.pt", snap.name)
        if not m or int(m.group(1)) in done:
            continue
        network, _ = netmod.load(snap, device)
        line = {"step": int(m.group(1)), "entropy": round(entropy(network, obs, device), 4), "positions": len(obs["legal"])}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        added += 1
    return added


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m deepttr.width", description="The width of the policy of a phase's snapshots.")
    ap.add_argument("folder", help="a phase's folder of a run, e.g. runs/one/phase03")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    print(snapshot_widths(Path(a.folder), a.device), "snapshots measured")


if __name__ == "__main__":
    main()
