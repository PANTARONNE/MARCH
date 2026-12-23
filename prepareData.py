"""Audit and cache a bounded source pool, then group structures before splitting."""
from __future__ import annotations
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
import json
import multiprocessing
import random
import re
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import torch
from march.training.configuration import loadConfig
from march.data.discovery import buildGroupedManifest, buildManifest, discoverSources, structureGroupId, validateSplitCounts
from march.data.pipeline import loadSample, cacheSample
from march.data.stratification import readPropertyClasses, validatePropertyIds


geometryKeys = ("lattice", "positions", "atomicNumbers")


def prepareSource(source, cacheRoot, stagedPath, representation):
    sample = loadSample(source, representation=representation)
    cachePath = cacheRoot / f"{sample['materialId']}.pt"
    cacheSample(sample, stagedPath, finalPath=cachePath)
    item = {key: sample[key] for key in ("materialId", "sourcePath", "cachePath", "audit")}
    # NumPy arrays travel by value, avoiding shared tensor descriptors per material.
    for key in geometryKeys:
        item[key] = sample[key].numpy().copy()
    return item


def preparedSources(sources, cacheRoot, requested, workers, representation):
    if requested <= 0 or not sources:
        return
    workers = min(workers, requested, len(sources))
    pool = (ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=torch.set_num_threads, initargs=(1,))
            if workers > 1 else nullcontext(None))
    cacheRoot.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cacheRoot) as staging, pool as executor:
        pending = deque()
        nextIndex = 0
        remaining = requested
        while remaining:
            # Never start more files than could still be accepted.
            while len(pending) < min(workers, remaining) and nextIndex < len(sources):
                source = sources[nextIndex]
                stagedPath = Path(staging) / f"{nextIndex}.pt"
                future = executor.submit(prepareSource, source, cacheRoot, stagedPath, representation) if executor else None
                pending.append((source, stagedPath, future))
                nextIndex += 1
            if not pending:
                break
            source, stagedPath, future = pending.popleft()
            try:
                item = future.result() if future else prepareSource(source, cacheRoot, stagedPath, representation)
                # Publish in source order, including inputs with the same material ID.
                stagedPath.replace(item["cachePath"])
            except BrokenProcessPool:
                raise
            except (ValueError, OSError, RuntimeError) as error:
                yield None, {"sourcePath": str(source), "reason": str(error), "errorType": type(error).__name__}
                continue
            for key in geometryKeys:
                item[key] = torch.from_numpy(item[key])
            remaining -= 1
            yield item, None


def reuseStructureGroups(previous, sourcePaths, cacheRoot, propertyClasses, representation):
    if previous.get("schemaVersion") != 1:
        raise ValueError("Unsupported source manifest schema")
    groups, groupSplits = {}, {}
    for split in ("train", "validation", "test"):
        for record in previous[split]:
            groupId = record["groupId"]
            if groupSplits.setdefault(groupId, split) != split:
                raise ValueError(f"Source manifest structure group {groupId} crosses partitions")
            groups.setdefault(groupId, []).append(record)
    validatePropertyIds((record["materialId"] for group in groups.values() for record in group),
                        propertyClasses, "Source manifest")
    for groupId, group in groups.items():
        if structureGroupId(group) != groupId:
            raise ValueError(f"Source manifest has inconsistent membership for structure group {groupId}")
        for record in group:
            materialId = record["materialId"]
            if Path(record["sourcePath"]).resolve() != sourcePaths[materialId]:
                raise ValueError(f"Source manifest source path differs for {materialId}: {record['sourcePath']}")
            expectedCache = cacheRoot / f"{materialId}.pt"
            if Path(record["cachePath"]).resolve() != expectedCache.resolve() or not expectedCache.is_file():
                raise ValueError(f"Source manifest cache path differs or is missing for {materialId}: {expectedCache}")
    # A cache directory uses one representation, which older manifests did not record.
    firstRecord = next(iter(groups.values()))[0]
    loadSample(firstRecord["cachePath"], representation=representation)
    return list(groups.values())


def writeManifest(manifestPath, manifest, root, explicit, excludedIds, excluded, propertiesPath):
    manifest.update(excluded=excluded, sourceRoot=str(root), maskClosure="conservativeGeometryCandidates",
                    timeReversal=False, explicitSmokeSelection=bool(explicit))
    if excludedIds:
        manifest["excludedMaterialIds"] = sorted(excludedIds)
    if propertiesPath:
        manifest["propertiesPath"] = str(propertiesPath)
    manifestPath.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=manifestPath.parent, delete=False, encoding="utf-8") as temporary:
        json.dump(manifest, temporary, indent=2)
    Path(temporary.name).replace(manifestPath)
    summary = {"manifest": str(manifestPath), "counts": manifest["actualCounts"]}
    if "propertyCategoryCounts" in manifest:
        summary["propertyCategoryCounts"] = manifest["propertyCategoryCounts"]
    print(json.dumps(summary), flush=True)
    return manifest


def prepareData(config, *, resplitFrom=None):
    dataConfig = config["data"]
    root = Path(dataConfig["sourceRoot"])
    cacheRoot = Path(dataConfig["cacheRoot"])
    manifestPath = Path(dataConfig["manifestPath"])
    splitCounts = {name: int(dataConfig[f"{name}Count"]) for name in ("train", "validation", "test")}
    requested = sum(splitCounts.values())
    seed = int(config["seed"])
    representation = config.get("model", {}).get("representation", "spinScalar")
    explicit = dataConfig.get("sourceIds")
    sources = [root / f"{identity}.pth" for identity in explicit] if explicit else discoverSources(root)
    excludedIds = set(dataConfig.get("excludedMaterialIds", []))
    if explicit and excludedIds.intersection(explicit):
        raise ValueError(f"data.sourceIds includes excluded material IDs: {sorted(excludedIds.intersection(explicit))}")
    if excludedIds:
        sources = [source for source in sources
                   if not (material := re.match(r"mp-\d+", source.stem))
                   or material.group() not in excludedIds]
    propertiesPath = dataConfig.get("propertiesPath")
    propertyClasses = None
    if propertiesPath:
        propertyClasses = readPropertyClasses(Path(propertiesPath))
        validatePropertyIds((source.stem for source in sources if source.is_file()), propertyClasses, "Source pool")
        validateSplitCounts(splitCounts, len(propertyClasses))
    if resplitFrom is not None:
        if propertyClasses is None:
            raise ValueError("--resplitFrom requires data.propertiesPath")
        previousPath = Path(resplitFrom)
        if previousPath.resolve() == manifestPath.resolve():
            raise ValueError("--resplitFrom requires a separate output manifest path")
        previous = json.loads(previousPath.read_text(encoding="utf-8"))
        groups = reuseStructureGroups(previous, {source.stem: source.resolve() for source in sources},
                                       cacheRoot, propertyClasses, representation)
        manifest = buildGroupedManifest(groups, splitCounts, seed, propertyClasses)
        return writeManifest(manifestPath, manifest, root, explicit, excludedIds,
                             previous.get("excluded", []), propertiesPath)
    if not explicit and propertyClasses is None:
        random.Random(seed).shuffle(sources)
    metadata, excluded = [], []
    workers = dataConfig.get("prepareWorkers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("data.prepareWorkers must be a positive integer")
    for item, record in preparedSources(sources, cacheRoot, requested, workers, representation):
        if record is not None:
            excluded.append(record)
            print(json.dumps({"excluded": record}), flush=True)
            continue
        metadata.append(item)
        print(json.dumps({"prepared": item["materialId"], "accepted": len(metadata),
                          "requested": requested, "audit": item["audit"]}), flush=True)
    report = {"requested": requested, "accepted": len(metadata), "excluded": excluded,
              "sourceRoot": str(root), "explicitSmokeSelection": bool(explicit)}
    if excludedIds:
        report["excludedMaterialIds"] = sorted(excludedIds)
    manifestPath.parent.mkdir(parents=True, exist_ok=True)
    (manifestPath.parent / "preparationAudit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if len(metadata) != requested:
        raise RuntimeError(f"Only {len(metadata)}/{requested} eligible samples; see preparationAudit.json")
    manifest = buildManifest(metadata, trainCount=splitCounts["train"], valCount=splitCounts["validation"],
                             testCount=splitCounts["test"], seed=seed, propertyClasses=propertyClasses)
    return writeManifest(manifestPath, manifest, root, explicit, excludedIds, excluded, propertiesPath)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--sourceRoot")
    parser.add_argument("--cacheRoot")
    parser.add_argument("--workers", type=int, help="Concurrent files (overrides data.prepareWorkers, default 1)")
    parser.add_argument("--resplitFrom", type=Path, help="Reuse structure groups and caches from an existing manifest")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = loadConfig(args.config)
    if args.workers is not None:
        config["data"]["prepareWorkers"] = args.workers
    if args.sourceRoot:
        config["data"]["sourceRoot"] = args.sourceRoot
    if args.cacheRoot:
        config["data"]["cacheRoot"] = args.cacheRoot
    prepareData(config, resplitFrom=args.resplitFrom)


if __name__ == "__main__":
    main()


