"""Fit scale-only normalization exclusively on the manifest training partition."""
import argparse
import json
import multiprocessing
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
import torch
from march.codec.socCodec import SocCodec
from march.data.pipeline import loadSample, accumulateStatistics, finishStatistics
from march.training.configuration import loadConfig


def trainingSamples(records, representation):
    for record in records:
        sample = loadSample(record.get("cachePath") or record["sourcePath"],
                            checkMask=False, representation=representation)
        if sample["materialId"] != record["materialId"]:
            raise ValueError(f"Material ID mismatch for {record['materialId']}")
        sample["split"] = "train"
        yield sample


def initializeWorker(representation):
    global workerCodec
    torch.set_num_threads(1)
    workerCodec = SocCodec(representation=representation)


def fitShard(records, seed, ratio, inputMode):
    return accumulateStatistics(trainingSamples(records, workerCodec.representation),
                                workerCodec, seed, ratio, inputMode)


def reportProgress(partials, total):
    fitted = 0
    for ids, sums in partials:
        fitted += len(ids)
        if fitted % 100 == 0 or fitted == total:
            print(f"Fitted {fitted}/{total} training materials", flush=True)
        yield ids, sums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU statistics workers")
    args = parser.parse_args()
    if args.workers < 1 or (args.workers > 1 and args.device != "cpu"):
        parser.error("Use positive --workers and a single worker on CUDA")
    torch.set_num_threads(2)
    config = loadConfig(args.config)
    manifest = json.loads(Path(config["data"]["manifestPath"]).read_text(encoding="utf-8"))
    inputMode = config["model"].get("inputMode", "hAndS")
    representation = config["model"]["representation"]
    codec = SocCodec(device=args.device, representation=representation)
    seed = int(config["seed"])
    ratio = float(config["data"].get("statisticsMaskRatio", config["data"]["maskRatio"]))
    records = manifest["train"]
    shards = (records[i:i+20] for i in range(0, len(records), 20))
    if args.workers == 1:
        parts = (accumulateStatistics(trainingSamples(shard, representation), codec, seed, ratio, inputMode)
                 for shard in shards)
        statistics = finishStatistics(reportProgress(parts, len(records)), codec, seed, ratio, inputMode)
    else:
        with multiprocessing.get_context("spawn").Pool(
                args.workers, initializeWorker, (representation,)) as pool:
            parts = pool.imap(partial(fitShard, seed=seed, ratio=ratio, inputMode=inputMode), shards)
            statistics = finishStatistics(reportProgress(parts, len(records)), codec, seed, ratio, inputMode)
    destination = Path(config["data"]["statisticsPath"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False, encoding="utf-8") as temporary:
        json.dump(statistics, temporary, indent=2)
    Path(temporary.name).replace(destination)
    print(json.dumps({"statistics": str(destination), "trainingMaterials": len(statistics["trainIds"])}))


if __name__ == "__main__":
    main()
