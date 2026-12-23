"""Per-crystal training, material-balanced accumulation, DDP and restart support."""
from __future__ import annotations
import contextlib
import copy
import json
import math
import time
from pathlib import Path
import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from march.codec.socCodec import SocCodec
from march.models.reconstructionModel import ReconstructionModel
from march.data.pipeline import chooseReference, loadSample, prepareSample, validateStatistics
from march.losses.reconstructionLoss import ReconstructionLoss
from march.optim.optimizerFactory import createOptimizer
from march.optim.schedulerFactory import createScheduler
from march.logging.experimentLogger import ExperimentLogger
from march.training.batching import batchLimits, checkSizes, dynamicPlan, fixedPlan, sizeIndex
from march.training.configuration import configDigest, saveConfig
from march.training.distributed import initializeDistributed, setSeed, unwrapModel, reduceMetrics, finishDistributed
from march.training.checkpoints import readCheckpoint, saveCheckpoint, restoreRandomState


class RecordDataset(Dataset):
    def __init__(self, records, representation=None):
        self.records = records
        self.representation = representation

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        # Admission has already run. prepareSample selects the task's reference.
        sample = loadSample(record.get("cachePath") or record["sourcePath"], checkMask=False,
                            representation=self.representation)
        if sample["materialId"] != record["materialId"]:
            raise ValueError(f"Material ID mismatch for {record['materialId']}")
        return sample


def makeLoader(records, config, batchSize=1, *, batches=None, representation=None):
    batching = {"batch_size": batchSize} if batches is None else {"batch_sampler": batches}
    return DataLoader(RecordDataset(records, representation), **batching,
                      num_workers=int(config.get("numWorkers", 0)), collate_fn=list,
                      generator=torch.Generator().manual_seed(0))


def mergeModelInputs(inputs):
    """Form a disconnected graph, preserving edge order for per-material losses."""
    if len(inputs) == 1:
        return inputs[0]
    edgeIndices = []
    nodeOffset = 0
    for item in inputs:
        edgeIndices.append(item["edgeIndex"] + nodeOffset)
        nodeOffset += len(item["atomicNumbers"])
    merged = {key: torch.cat([item[key] for item in inputs])
              for key in inputs[0] if key != "edgeIndex"}
    merged["edgeIndex"] = torch.cat(edgeIndices, dim=1)
    return merged


def readJson(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sharedSizes(records, config, context, limits, split):
    shared = [sizeIndex(config["data"], records, split) if context["rank"] == 0 else None]
    if context["worldSize"] > 1:
        distributed.broadcast_object_list(shared, src=0)
    checkSizes(records, shared[0], limits)
    return shared[0]


def localEvaluationBatches(sizes, limits, seed):
    # A one-node forward can use a different FP32 linear algebra kernel when
    # merged. Preserve singleton predictions for checkpoint selection.
    singles = [[i] for i, (atoms, _) in enumerate(sizes) if atoms == 1]
    indices = [i for i, (atoms, _) in enumerate(sizes) if atoms > 1]
    plan = dynamicPlan([sizes[i] for i in indices], limits, seed, world=1, rank=0)
    return singles + [[indices[i] for i in batch] for batch in plan.batches]


def evaluationLoader(records, config, context, split="validation"):
    shard = slice(context["rank"], None, context["worldSize"])
    training = config["training"]
    limits = batchLimits(training)
    batches = None
    if limits:
        sizes = sharedSizes(records, config, context, limits, split)
        seed = int(config["data"]["validationMaskSeed"])
        # The shard already belongs to this rank. A local plan retains every tail.
        batches = localEvaluationBatches(sizes[shard], limits, seed)
    return makeLoader(records[shard], training, batches=batches, representation=config["model"]["representation"])


def forwardBatch(model, samples, codec, statistics, seed, epoch, maskRatio, inputMode="hAndS"):
    inputs, targets = zip(*(prepareSample(sample, codec, statistics, seed=seed,
                                          epoch=epoch, maskRatio=maskRatio, inputMode=inputMode)
                            for sample in samples))
    edgeCounts = [item["edgeIndex"].shape[1] for item in inputs]
    modelInput = mergeModelInputs(inputs)
    del inputs
    outputs = model(modelInput)
    splits = {key: value.split(edgeCounts) for key, value in outputs.items()}
    return [{key: values[i] for key, values in splits.items()} for i in range(len(samples))], targets


def pairedEvaluationTarget(sample, seed, maskRatio, device):
    """Use the H -> H closure, retries and true visible reference only for scoring."""
    hidden, reference = chooseReference(sample, seed, epoch=0, maskRatio=maskRatio)
    truth = sample["hamiltonian"][hidden] - reference * sample["overlap"][hidden]
    return hidden.to(device), sample["overlap"].to(device), truth.to(device)


def evaluate(model, records, codec, statistics, lossFunction, config, context, *, loader=None, split="validation"):
    model = unwrapModel(model)
    model.eval()
    inputMode = config["model"].get("inputMode", "hAndS")
    validateStatistics(statistics, inputMode, config["model"]["representation"])
    structureOnly = inputMode == "structureOnly"
    ratio = float(config["data"]["maskRatio"])
    if loader is None:
        loader = evaluationLoader(records, config, context, split)
    limits = batchLimits(config["training"])
    device = context["device"]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    sums = dict.fromkeys(lossFunction.logKeys, 0.)
    sums.update(actualMaskRatio=0., rawMae=0., onsiteMae=0., offsiteMae=0., onsiteCount=0., offsiteCount=0.)
    if structureOnly:
        sums.update(pairedRawMae=0., pairedActualMaskRatio=0.)
    count = 0
    seed = int(config["data"]["validationMaskSeed"])
    for samples in loader:
        if limits and (sum(len(s["atomicNumbers"]) for s in samples) > limits[0] or
                       sum(s["edgeIndex"].shape[1] for s in samples) > limits[1]):
            raise ValueError(f"{split} batch exceeds its budget; rebuild the size index")
        # TraceGrad needs derivatives in the forward pass. Metrics only need values.
        with torch.enable_grad():
            predictions, targets = forwardBatch(model, samples, codec, statistics, seed, 0, ratio, inputMode)
        predictions = [{key: value.detach() for key, value in p.items()} for p in predictions]
        for prediction, target, sample in zip(predictions, targets, samples):
            parts, raw = lossFunction.components(prediction, target, returnRaw=True)
            if not torch.isfinite(parts["loss"]):
                raise FloatingPointError(f"Nonfinite {split} loss: {sample['materialId']}")
            paired = pairedEvaluationTarget(sample, seed, ratio, device) if structureOnly else None
            metrics = lossFunction.rawMetrics(raw, target, paired=paired)
            if structureOnly:
                for key in ("pairedRawMae", "pairedActualMaskRatio"):
                    sums[key] += metrics[key]
            for onsite, name in ((True, "onsite"), (False, "offsite")):
                if (target["hiddenMask"] & (target["onsiteMask"] == onsite)).any():
                    sums[name + "Mae"] += metrics[name + "Mae"]
                    sums[name + "Count"] += 1
            for key in lossFunction.logKeys:
                sums[key] += float(parts[key])
            sums["rawMae"] += metrics["rawMae"]
            sums["actualMaskRatio"] += metrics["actualMaskRatio"]
            count += 1
        del predictions, targets, prediction, target, raw, paired
    metrics, count = reduceMetrics(sums, count, context)
    # Both sums and counts have been divided by the global material count.
    for name in ("onsite", "offsite"):
        fraction = metrics.pop(name + "Count")
        if fraction:
            metrics[name + "Mae"] /= fraction
        else:
            metrics.pop(name + "Mae")
    if structureOnly:
        for suffix in ("RawMae", "ActualMaskRatio"):
            metrics[f"paired{100 * ratio:g}{suffix}"] = metrics.pop("paired" + suffix)
    if count != len(records):
        raise RuntimeError(f"{split} evaluated {count} of {len(records)} materials")
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.
    maxima = torch.tensor([time.monotonic() - started, peak], dtype=torch.float64, device=device)
    if context["worldSize"] > 1:
        distributed.all_reduce(maxima, op=distributed.ReduceOp.MAX)
    metrics["elapsedSeconds"], metrics["peakMemoryMiB"] = maxima.tolist()
    return metrics, count


def trainBatch(model, samples, codec, statistics, lossFunction, config, epoch, lossWeight):
    """Run a complete training microbatch, retaining equal weight per material."""
    inputMode = config["model"].get("inputMode", "hAndS")
    predictions, targets = forwardBatch(model, samples, codec, statistics, int(config["seed"]),
                                        epoch, float(config["data"]["maskRatio"]), inputMode)
    parts, raws = zip(*(lossFunction.components(p, t, returnRaw=True) for p, t in zip(predictions, targets)))
    means = {key: torch.stack([part[key] for part in parts]).mean() for key in lossFunction.logKeys}
    loss = means["loss"]
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite training loss: {[s['materialId'] for s in samples]}")
    (loss * lossWeight).backward()
    sums = {key: float(value.detach()) * len(samples) for key, value in means.items()}
    sums.update(rawMae=0., actualMaskRatio=0.)
    if inputMode == "structureOnly":
        sums["supervisedRatio"] = float(len(samples))
    for raw, target in zip(raws, targets):
        metrics = lossFunction.rawMetrics(raw, target)
        for key in ("rawMae", "actualMaskRatio"):
            sums[key] += metrics[key]
    return sums


def trainRun(config, resumePath=None, switchToDynamic=False):
    context = initializeDistributed(config["training"])
    logger = None
    success = False
    started = time.monotonic()
    try:
        batchSize = config["training"].get("perDeviceBatchSize", 1)
        if type(batchSize) is not int or batchSize < 1:
            raise ValueError("perDeviceBatchSize must be a positive integer")
        if config["training"].get("precision", "float32") != "float32":
            raise ValueError("TraceGrad training is validated in float32 only")
        setSeed(int(config["seed"]))
        representation = config["model"]["representation"]
        checkpoint = readCheckpoint(resumePath) if resumePath else None
        if checkpoint and checkpoint["config"]["model"]["representation"] != representation:
            raise ValueError("Cannot resume across Hamiltonian representations")
        manifest = readJson(config["data"]["manifestPath"])
        statistics = readJson(config["data"]["statisticsPath"])
        inputMode = config["model"].get("inputMode", "hAndS")
        validateStatistics(statistics, inputMode, representation)
        if inputMode != "structureOnly" and "statisticsMaskRatio" in config["data"]:
            if statistics.get("maskRatio") != config["data"]["statisticsMaskRatio"]:
                raise ValueError("Frozen statistics mask ratio differs from statisticsMaskRatio")
        trainRecords, validationRecords = manifest["train"], manifest["validation"]
        expectedIds = sorted(record["materialId"] for record in trainRecords)
        if sorted(statistics["trainIds"]) != expectedIds:
            raise ValueError("Frozen scale statistics were not fitted on this exact training partition")
        groupSets = [{record["groupId"] for record in manifest[name]} for name in ("train", "validation", "test")]
        if any(groupSets[i] & groupSets[j] for i in range(3) for j in range(i)):
            raise ValueError("A structure group crosses dataset partitions")
        if len(trainRecords) < context["worldSize"] or not validationRecords:
            raise ValueError("Need at least one training material per rank and a nonempty validation set")
        training = config["training"]
        world, rank = context["worldSize"], context["rank"]
        limits = batchLimits(training)
        sizes = sharedSizes(trainRecords, config, context, limits, "train") if limits else None
        validationLoader = evaluationLoader(validationRecords, config, context)
        codec = SocCodec(device=context["device"], representation=representation)
        model = ReconstructionModel(config).to(context["device"])
        optimizer = createOptimizer(model, config["optimizer"])
        scheduler = createScheduler(optimizer, config["scheduler"], config["training"]["epochs"], config["seed"])
        progress = {"epoch": 0, "nextSampleOffset": 0, "globalStep": 0, "bestValidationLoss": math.inf}
        if switchToDynamic:
            if not checkpoint or not limits or batchLimits(checkpoint["config"]["training"]):
                raise ValueError("--switchToDynamic requires a fixed-batch checkpoint and dynamic limits")
            if checkpoint["progress"]["nextSampleOffset"] != 0:
                raise ValueError("Switch batching at an epoch boundary (nextSampleOffset must be zero)")
            output = Path(config["outputDir"]).resolve()
            previousDirs = (Path(resumePath).resolve().parent, Path(checkpoint["config"]["outputDir"]).resolve())
            if output in previousDirs or (output.exists() and any(output.iterdir())):
                raise ValueError("Switch batching into a fresh outputDir")
        if checkpoint:
            previousConfig = copy.deepcopy(checkpoint["config"])
            currentConfig = copy.deepcopy(config)
            for candidate in (previousConfig, currentConfig):
                if switchToDynamic:
                    for key in ("maxAtomsPerDevice", "maxEdgesPerDevice", "bucketSize", "perDeviceBatchSize"):
                        candidate["training"].pop(key, None)
                    candidate["data"].pop("sizeIndexPath", None)
                for key in ("outputDir", "runName", "logging"):
                    candidate.pop(key, None)
                for key in ("maxOptimizerSteps", "ncclTimeoutMinutes"):
                    candidate["training"].pop(key, None)
            if previousConfig != currentConfig:
                raise ValueError("Exact resume permits only output/logging/maxOptimizerSteps/ncclTimeoutMinutes changes; "
                                 "training semantics differ")
            if checkpoint["statistics"] != statistics or checkpoint["manifest"] != manifest:
                raise ValueError("Resume data split/statistics mismatch")
            if checkpoint["worldSize"] != context["worldSize"]:
                raise ValueError("Exact resume requires the same worldSize as the saved checkpoint")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            progress.update(checkpoint["progress"])
            if switchToDynamic:
                progress["bestValidationLoss"] = math.inf
        if limits:
            digest = configDigest({"plannerVersion": 1, "sizes": sizes})
            if checkpoint and not switchToDynamic and progress.get("batchPlanDigest") != digest:
                raise ValueError("Resume batch planner or training sizes mismatch")
            progress.update(batchPlanDigest=digest, nextBatchOffset=progress.get("nextBatchOffset", 0))
            progress.pop("nextSampleOffset", None)
        if context["worldSize"] > 1:
            model = DistributedDataParallel(model,
                device_ids=[context["localRank"]] if context["device"].type == "cuda" else None,
                find_unused_parameters=bool(config["training"].get("findUnusedParameters", True)))
        logger = ExperimentLogger(config, config["outputDir"], context["rank"],
                                  checkpoint.get("wandbRunId") if checkpoint and not switchToDynamic else None)
        if checkpoint:
            restoreRandomState(checkpoint["randomStates"][context["rank"]])
        outputDir = Path(config["outputDir"])
        if context["rank"] == 0:
            saveConfig(config, outputDir / "resolvedConfig.yaml")
            (outputDir / "runMetadata.json").write_text(json.dumps({
                "torchVersion": torch.__version__, "cudaVersion": torch.version.cuda,
                "device": str(context["device"]), "worldSize": context["worldSize"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainableParameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "inputMode": inputMode, "representation": representation,
                "irrepRmsFloor": getattr(unwrapModel(model), "irrepRmsFloor", 0.),
                "moduleParameters": {name: sum(p.numel() for p in module.parameters())
                                     for name, module in unwrapModel(model).named_children()},
                "trainMaterials": len(trainRecords), "validationMaterials": len(validationRecords),
                "precision": "float32", "testUsedForSelection": False,
            }, indent=2), encoding="utf-8")
        lossFunction = ReconstructionLoss(codec, config.get("loss"))
        accumulation = int(config["training"].get("gradientAccumulation", 1))
        if accumulation < 1:
            raise ValueError("gradientAccumulation must be positive")
        maximum = config["training"].get("maxOptimizerSteps")
        if int(config["training"]["epochs"]) < 1 or (maximum is not None and int(maximum) < 1):
            raise ValueError("epochs and maxOptimizerSteps must be positive")
        stop = maximum is not None and progress["globalStep"] >= int(maximum)
        previousPeak = 0
        firstEpoch = int(progress["epoch"])
        for epoch in range(firstEpoch, int(config["training"]["epochs"])):
            if stop:
                break
            model.train()
            scheduler.step(epoch)
            seed = int(config["seed"]) + epoch
            if limits:
                plan = dynamicPlan(sizes, limits, seed, world, rank)
                offset = progress["nextBatchOffset"]
            else:
                plan = fixedPlan(len(trainRecords), seed, world, rank, batchSize)
                offset = progress["nextSampleOffset"] // batchSize
            optimizer.zero_grad(set_to_none=True)
            windowSums = {}
            consumed = windowCount = windowAtoms = windowEdges = 0
            cuda = context["device"].type == "cuda"
            previousPeak = max(previousPeak, torch.cuda.max_memory_allocated()) if cuda else 0
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            windowStarted = time.monotonic()
            loader = makeLoader(trainRecords, training, batches=plan.batches[offset:], representation=representation)
            for index, samples in enumerate(loader, offset):
                if limits:
                    for i, sample in zip(plan.batches[index], samples):
                        actual = (len(sample["atomicNumbers"]), sample["edgeIndex"].shape[1])
                        if actual != sizes[i]:
                            raise ValueError(f"Size index is stale for {sample['materialId']}: "
                                             f"expected {sizes[i]}, found {actual}; rebuild the size index")
                if windowCount == 0:
                    windowEnd = min(index + accumulation, len(plan.batches))
                    globalCount = sum(plan.materialCounts[index:windowEnd])
                batchCount = len(samples)
                consumed += batchCount
                windowCount += batchCount
                updateNow = index + 1 == windowEnd
                sync = contextlib.nullcontext() if updateNow or context["worldSize"] == 1 else model.no_sync()
                with sync:
                    sums = trainBatch(model, samples, codec, statistics, lossFunction, config, epoch,
                                      batchCount * world / globalCount)
                for key, value in sums.items():
                    windowSums[key] = windowSums.get(key, 0.) + value
                windowAtoms += sum(len(item["atomicNumbers"]) for item in samples)
                windowEdges += sum(item["edgeIndex"].shape[1] for item in samples)
                if not updateNow:
                    continue
                clip = config["training"].get("clipGradientNorm")
                gradientNorm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(clip) if clip is not None else math.inf, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                progress["globalStep"] += 1
                if limits:
                    progress["nextBatchOffset"] = index + 1
                else:
                    progress["nextSampleOffset"] = offset * batchSize + consumed
                metrics, materialCount = reduceMetrics(windowSums, windowCount, context)
                peak = torch.cuda.max_memory_allocated() if cuda else 0
                previousPeak = max(previousPeak, peak)
                totalSizes = torch.tensor([windowAtoms, windowEdges], dtype=torch.int64, device=context["device"])
                elapsed = time.monotonic() - windowStarted
                maxima = torch.tensor([peak / 2**20, elapsed], dtype=torch.float64, device=context["device"])
                if world > 1:
                    distributed.all_reduce(totalSizes)
                    distributed.all_reduce(maxima, op=distributed.ReduceOp.MAX)
                atoms, edges = totalSizes.tolist()
                stepPeak, seconds = maxima.tolist()
                logger.log({**{f"train/{key}": value for key, value in metrics.items()},
                            "train/gradientNorm": float(gradientNorm), "train/materialsInStep": materialCount,
                            "train/epoch": epoch, "train/epochTailDropped": plan.dropped,
                            "train/atomsInStep": atoms, "train/edgesInStep": edges,
                            "train/materialsPerSecond": materialCount / seconds,
                            "train/edgesPerSecond": edges / seconds,
                            "system/stepPeakMemoryMiB": stepPeak,
                            "train/learningRate": optimizer.param_groups[0]["lr"],
                            "system/maxMemoryMiB": previousPeak / 2**20}, progress["globalStep"])
                windowSums = {}
                windowCount = windowAtoms = windowEdges = 0
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                windowStarted = time.monotonic()
                if maximum is not None and progress["globalStep"] >= int(maximum):
                    stop = True
                    break
            cursor = "nextBatchOffset" if limits else "nextSampleOffset"
            if progress[cursor] >= (len(plan.batches) if limits else sum(map(len, plan.batches))):
                progress.update(epoch=epoch + 1)
                progress[cursor] = 0
            validation, count = evaluate(model, validationRecords, codec, statistics, lossFunction, config, context,
                                         loader=validationLoader)
            logger.log({**{f"validation/{key}": value for key, value in validation.items()},
                        "validation/materialCount": count}, progress["globalStep"])
            selectionLoss = validation.get("reconLoss", validation["loss"])
            improved = selectionLoss < progress["bestValidationLoss"]
            if improved:
                progress["bestValidationLoss"] = selectionLoss
            for filename in (["latest.pt", "best.pt"] if improved else ["latest.pt"]):
                saveCheckpoint(outputDir / filename, model, optimizer, scheduler, dict(progress),
                               config, statistics, manifest, context, logger.runId)
        if context["rank"] == 0:
            summary = {"status": "completed", **progress, "elapsedSeconds": time.monotonic() - started,
                       "worldSize": context["worldSize"], "device": str(context["device"])}
            (outputDir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        success = True
        return progress
    finally:
        if logger is not None:
            logger.finish(success)
        finishDistributed()



