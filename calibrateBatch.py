"""Preview training batches on CPU or measure representative batches on one allocated GPU."""
import argparse
import json
import time

import torch

from march.codec.socCodec import SocCodec
from march.losses.reconstructionLoss import ReconstructionLoss
from march.models.reconstructionModel import ReconstructionModel
from march.optim.optimizerFactory import createOptimizer
from march.training.batching import batchLimits, checkSizes, dynamicPlan, sizeIndex
from march.training.configuration import loadConfig
from march.training.distributed import setSeed
from march.training.trainer import RecordDataset, readJson, trainBatch


def probeBatches(plan, sizes):
    totals = [(sum(sizes[i][0] for i in batch), sum(sizes[i][1] for i in batch)) for batch in plan.batches]
    byEdges = sorted(range(len(totals)), key=lambda i: totals[i][1])
    candidates = [("lowEdges", byEdges[0]), ("medianEdges", byEdges[len(byEdges) // 2]),
                  ("maxAtoms", max(range(len(totals)), key=lambda i: totals[i][0])),
                  ("maxCrystals", max(range(len(totals)), key=lambda i: len(plan.batches[i]))),
                  ("maxEdgeDensity", max(range(len(totals)), key=lambda i: totals[i][1] / totals[i][0])),
                  ("maxEdges", byEdges[-1])]
    # Compare edge density at exactly the same atom count.
    byAtoms = {}
    for index in byEdges:
        byAtoms.setdefault(totals[index][0], []).append(index)
    group = max(byAtoms.values(), key=lambda g: totals[g[-1]][1] / totals[g[0]][1])
    if totals[group[0]][1] < totals[group[-1]][1]:
        candidates.extend([("sameAtomsLowEdges", group[0]), ("sameAtomsHighEdges", group[-1])])
    seen = set()
    for label, index in candidates:
        if index not in seen:
            seen.add(index)
            yield label, plan.batches[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_30.yaml")
    parser.add_argument("--maxAtomsPerDevice", type=int)
    parser.add_argument("--maxEdgesPerDevice", type=int)
    parser.add_argument("--measure", action="store_true", help="Run real forward/backward/Adam steps on cuda:0")
    args = parser.parse_args()
    config = loadConfig(args.config)
    training = config["training"]
    records = readJson(config["data"]["manifestPath"])["train"]
    sizes = sizeIndex(config["data"], records)
    for j, key in enumerate(("maxAtomsPerDevice", "maxEdgesPerDevice")):
        override = getattr(args, key)
        training[key] = override if override is not None else training.get(key, max(s[j] for s in sizes))
    limits = batchLimits(training)
    checkSizes(records, sizes, limits)
    plan = dynamicPlan(sizes, limits, config["seed"], 1, 0)
    print(json.dumps({"trainingMaterials": len(records), "batches": len(plan.batches),
                      "maxAtomsPerDevice": limits[0], "maxEdgesPerDevice": limits[1]}), flush=True)
    if args.measure:
        device = torch.device("cuda", 0)
        setSeed(config["seed"])
        model = ReconstructionModel(config).to(device).train()
        codec = SocCodec(device=device, representation=model.representation)
        criterion = ReconstructionLoss(codec, config.get("loss"))
        optimizer = createOptimizer(model, config["optimizer"])
        statistics = readJson(config["data"]["statisticsPath"])
        dataset = RecordDataset(records, model.representation)
    for label, indices in probeBatches(plan, sizes):
        row = {"case": label, "crystals": [records[i]["materialId"] for i in indices],
               "atoms": sum(sizes[i][0] for i in indices), "edges": sum(sizes[i][1] for i in indices)}
        print(json.dumps(row), flush=True)
        if args.measure:
            samples = [dataset[i] for i in indices]
            accumulation = training.get("gradientAccumulation", 1)
            # Warm up Adam state, then measure with persistent optimizer state and accumulated gradients.
            for repeat in range(2):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                for _ in range(accumulation):
                    trainBatch(model, samples, codec, statistics, criterion, config, 0, 1 / accumulation)
                clip = training.get("clipGradientNorm")
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip) if clip is not None else float("inf"),
                                               error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                print(json.dumps({"case": label, "repeat": repeat, "stepSeconds": time.monotonic() - started,
                                  "allocatedMiB": torch.cuda.max_memory_allocated() / 2**20,
                                  "reservedMiB": torch.cuda.max_memory_reserved() / 2**20}), flush=True)


if __name__ == "__main__":
    main()
