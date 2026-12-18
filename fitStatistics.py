"""Fit scale-only normalization exclusively on the manifest training partition."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import torch
from march.codec.socCodec import SocCodec
from march.data.pipeline import loadSample, fitStatistics
from march.training.configuration import loadConfig


def trainingSamples(manifest, inputMode="hAndS"):
    for index, record in enumerate(manifest["train"]):
        if index and index % 100 == 0:
            print(f"Fitted {index}/{len(manifest['train'])} training materials", flush=True)
        sample = loadSample(record.get("cachePath") or record["sourcePath"], checkMask=inputMode != "structureOnly")
        sample["split"] = "train"
        yield sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = loadConfig(args.config)
    manifest = json.loads(Path(config["data"]["manifestPath"]).read_text(encoding="utf-8"))
    inputMode = config["model"].get("inputMode", "hAndS")
    statistics = fitStatistics(trainingSamples(manifest, inputMode), SocCodec(device=args.device),
                               seed=int(config["seed"]), maskRatio=float(config["data"]["maskRatio"]),
                               inputMode=inputMode)
    destination = Path(config["data"]["statisticsPath"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False, encoding="utf-8") as temporary:
        json.dump(statistics, temporary, indent=2)
    Path(temporary.name).replace(destination)
    print(json.dumps({"statistics": str(destination), "trainingMaterials": len(statistics["trainIds"])}))


if __name__ == "__main__":
    main()
