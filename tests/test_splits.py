"""Tests for src.data.splits - Stage 5 contiguous time-block split."""
from src.data.splits import block_key, split_dataset


SPLITS_CFG = {
    "block_minutes": 30,
    "train_frac": 0.70,
    "val_frac": 0.15,
    "test_frac": 0.15,
    "buffer_blocks": 1,
    "ood_campaigns": ["2025-11"],
}


def make_records(n_blocks, campaign_id="2026-06", minutes_per_block=30, per_block=3):
    records = []
    for b in range(n_blocks):
        base_minute = b * minutes_per_block
        for i in range(per_block):
            ts_minutes = base_minute + i  # a few frames within the same block
            hour = ts_minutes // 60
            minute = ts_minutes % 60
            ts = f"2026-06-15T{hour:02d}:{minute:02d}:00Z"
            records.append({"campaign_id": campaign_id, "source_timestamp": ts, "panel_id": f"M_r0_c{i}"})
    return records


def test_block_key_groups_same_block():
    k1 = block_key("2026-06", "2026-06-15T11:00:05Z", 30)
    k2 = block_key("2026-06", "2026-06-15T11:29:55Z", 30)
    assert k1 == k2


def test_block_key_differs_across_blocks():
    k1 = block_key("2026-06", "2026-06-15T11:00:05Z", 30)
    k2 = block_key("2026-06", "2026-06-15T11:30:05Z", 30)
    assert k1 != k2


def test_split_dataset_ood_campaign_entirely_test_ood():
    records = make_records(10, campaign_id="2025-11")
    result = split_dataset(records, SPLITS_CFG)
    assert len(result["test_ood"]) == len(records)
    assert result["train"] == []
    assert result["val"] == []
    assert result["test"] == []


def test_split_dataset_roughly_matches_fractions():
    records = make_records(20)  # 20 contiguous blocks, non-OOD campaign
    result = split_dataset(records, SPLITS_CFG)
    n_blocks = result["n_blocks"]
    assert n_blocks["total"] == 20
    # 70/15/15 of 20 with 1-block buffers consumed at each boundary
    assert n_blocks["train"] == 14
    assert n_blocks["val"] == 3
    assert n_blocks["test"] <= 3


def test_split_dataset_no_leakage_between_splits():
    records = make_records(20)
    result = split_dataset(records, SPLITS_CFG)
    train_keys = {(r["campaign_id"], r["source_timestamp"]) for r in result["train"]}
    val_keys = {(r["campaign_id"], r["source_timestamp"]) for r in result["val"]}
    test_keys = {(r["campaign_id"], r["source_timestamp"]) for r in result["test"]}
    assert train_keys.isdisjoint(val_keys)
    assert val_keys.isdisjoint(test_keys)
    assert train_keys.isdisjoint(test_keys)


def test_split_dataset_buffer_drops_boundary_blocks():
    # 4 blocks, 1 per split with buffers is too small for real fractions, but
    # confirms boundary blocks are dropped rather than assigned to a neighbour.
    cfg = dict(SPLITS_CFG)
    cfg["train_frac"] = 0.5
    cfg["val_frac"] = 0.25
    cfg["buffer_blocks"] = 1
    records = make_records(8)
    result = split_dataset(records, cfg)
    total_assigned = len(result["train"]) + len(result["val"]) + len(result["test"])
    total_records = len(records)
    assert total_assigned < total_records  # some records dropped in buffer gaps


def test_split_dataset_chronological_order_train_before_val_before_test():
    records = make_records(20)
    result = split_dataset(records, SPLITS_CFG)
    max_train_ts = max(r["source_timestamp"] for r in result["train"])
    min_val_ts = min(r["source_timestamp"] for r in result["val"])
    max_val_ts = max(r["source_timestamp"] for r in result["val"])
    min_test_ts = min(r["source_timestamp"] for r in result["test"])
    assert max_train_ts < min_val_ts
    assert max_val_ts < min_test_ts
