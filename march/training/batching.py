"""Deterministic per-device training batches from cached crystal sizes."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import torch
from march.data.pipeline import loadSample
from march.training.configuration import configDigest


def sizeIndex(dataConfig, records, split="train"):
    """Keep independent size indexes, each bound to its ordered manifest records."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split: {split}")
    if dataConfig.get("sizeIndexPath"):
        custom = Path(dataConfig["sizeIndexPath"])
        path = custom if split == "train" else custom.with_name(f"{custom.stem}.{split}{custom.suffix}")
    else:
        path = Path(dataConfig["manifestPath"]).with_suffix(f".{split}-sizes.json")
    signature = configDigest(records)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["recordsDigest"] == signature:
            sizes = [tuple(saved["sizes"][r["materialId"]]) for r in records]
            if all(len(s) == 2 and all(type(v) is int and v > 0 for v in s) for s in sizes):
                return sizes
            raise ValueError(f"Invalid crystal sizes in {path}")
    sizes = []
    for record in records:
        sample = loadSample(record.get("cachePath") or record["sourcePath"], checkMask=False)
        if sample["materialId"] != record["materialId"]:
            raise ValueError(f"Material ID mismatch for {record['materialId']}")
        sizes.append((len(sample["atomicNumbers"]), sample["edgeIndex"].shape[1]))
    payload = {"recordsDigest": signature,
               "sizes": {r["materialId"]: s for r, s in zip(records, sizes)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle)
    Path(handle.name).replace(path)
    return sizes


def batchLimits(config):
    keys = ("maxAtomsPerDevice", "maxEdgesPerDevice")
    if not any(k in config for k in (*keys, "bucketSize")):
        return None
    limits = (config.get(keys[0]), config.get(keys[1]), config.get("bucketSize", 256))
    if any(type(v) is not int or v < 1 for v in limits):
        raise ValueError("Dynamic batching requires positive integer maxAtomsPerDevice, "
                         "maxEdgesPerDevice and bucketSize (default 256)")
    return limits


def checkSizes(records, sizes, limits):
    atoms, edges, _ = limits
    oversized = [f"{r['materialId']} ({a} atoms, {e} edges)"
                 for r, (a, e) in zip(records, sizes) if a > atoms or e > edges]
    if oversized:
        raise ValueError(f"{len(oversized)} crystals exceed per-device limits: " + ", ".join(oversized))


@dataclass
class EpochPlan:
    # One local batch per rank per round, with counts across all ranks.
    batches: list
    materialCounts: list
    dropped: int


def fixedPlan(count, seed, world, rank, batchSize):
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    usable = count // world * world
    local = order[rank:usable:world]
    batches = [local[i:i + batchSize] for i in range(0, len(local), batchSize)]
    return EpochPlan(batches, [len(batch) * world for batch in batches], count - usable)


def dynamicPlan(sizes, limits, seed, world, rank):
    maxAtoms, maxEdges, bucketSize = limits
    rng = random.Random(seed)
    order = list(range(len(sizes)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), bucketSize):
        window = sorted(order[start:start + bucketSize], key=lambda i: sizes[i][0])
        batch, atoms, edges = [], 0, 0
        for i in window:
            a, e = sizes[i]
            if batch and (a + atoms > maxAtoms or e + edges > maxEdges):
                batches.append(batch)
                batch, atoms, edges = [], 0, 0
            batch.append(i)
            atoms += a
            edges += e
        batches.append(batch)

    # Align rank counts by splitting non-singletons. If even all singletons
    # cannot form another full round, drop only a randomized material tail.
    needed = (-len(batches)) % world
    added = []
    for batch in batches:
        while needed and len(batch) > 1:
            added.append([batch.pop()])
            needed -= 1
        if not needed:
            break
    batches.extend(added)
    rng.shuffle(batches)
    dropped = 0
    if needed:
        dropped = len(batches) % world
        batches = batches[:-dropped]
    # Comparable edge loads share a round; randomize both the round order
    # and the rank assignment to avoid a size curriculum or a rank bias.
    batches.sort(key=lambda batch: sum(sizes[i][1] for i in batch))
    rounds = [batches[i:i + world] for i in range(0, len(batches), world)]
    rng.shuffle(rounds)
    local, counts = [], []
    for group in rounds:
        rng.shuffle(group)
        local.append(group[rank])
        counts.append(sum(map(len, group)))
    return EpochPlan(local, counts, dropped)
