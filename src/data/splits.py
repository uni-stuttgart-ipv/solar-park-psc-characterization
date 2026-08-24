"""Stage 5 - dataset splits (section 7).

Split by contiguous time-block AT MODULE LEVEL. Never randomly - consecutive
frames are minutes apart and near-duplicates (section 1.2), so a random split
would leak. Day-wise splitting is impossible (two days hold 95% of the June
data). Test-OOD is the entire Nov-2025 campaign, unconditionally - the honest
generalization number (different array geometry, weather, mask quality).
"""
from __future__ import annotations

from datetime import datetime, timezone


def _epoch_minutes(source_timestamp: str) -> int:
    ts = source_timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() // 60)


def block_key(campaign_id: str, source_timestamp: str, block_minutes: int) -> tuple:
    """(campaign_id, block_start_minutes) - the unit split_dataset assigns."""
    minutes = _epoch_minutes(source_timestamp)
    block_start = (minutes // block_minutes) * block_minutes
    return campaign_id, block_start


def split_dataset(records: list, splits_cfg: dict) -> dict:
    """Partition module-level records into train/val/test/test_ood.

    Each record must have 'campaign_id' and 'source_timestamp'. Records are
    returned unmodified (no keys added/removed) in the split's list.

    Blocks that fall in the temporal buffer between two splits are dropped
    entirely - not leaked into either neighbour.
    """
    ood_campaigns = set(splits_cfg["ood_campaigns"])
    ood = [r for r in records if r["campaign_id"] in ood_campaigns]
    rest = [r for r in records if r["campaign_id"] not in ood_campaigns]

    block_minutes = splits_cfg["block_minutes"]
    keyed = [(block_key(r["campaign_id"], r["source_timestamp"], block_minutes), r) for r in rest]

    unique_blocks = sorted(set(k for k, _ in keyed))
    n = len(unique_blocks)
    n_train = int(round(n * splits_cfg["train_frac"]))
    n_val = int(round(n * splits_cfg["val_frac"]))
    buffer = splits_cfg["buffer_blocks"]

    # Buffer only between train and val - the one boundary section 7 explicitly
    # requires ("no val block borders a train block"). val/test sits right
    # after val with no extra gap: with few distinct blocks in a bursty
    # capture pattern (measured: 2026-06 campaign has ~14 ten-minute blocks
    # total), a second buffer can consume the entire test split.
    train_blocks = set(unique_blocks[:n_train])
    val_start = n_train + buffer
    val_blocks = set(unique_blocks[val_start: val_start + n_val])
    test_start = val_start + n_val
    test_blocks = set(unique_blocks[test_start:])

    train = [r for k, r in keyed if k in train_blocks]
    val = [r for k, r in keyed if k in val_blocks]
    test = [r for k, r in keyed if k in test_blocks]

    return {
        "train": train,
        "val": val,
        "test": test,
        "test_ood": ood,
        "n_blocks": {"total": n, "train": len(train_blocks), "val": len(val_blocks), "test": len(test_blocks)},
    }
