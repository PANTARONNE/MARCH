"""Budget, exact restart and unequal-rank weighting regressions."""
import json

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from march.training import trainer
from march.training.batching import batchLimits, checkSizes, dynamicPlan, fixedPlan, sizeIndex
from march.training.configuration import loadConfig
from march.training.checkpoints import readCheckpoint


def testBudgetsAndCoverage():
    for sizes in ([(3, 7)] * 13, [(1, 1)] * 5, [(1 + i % 3, 1 + i % 6) for i in range(100)]):
        limits = (4, 8, 13)
        plans = [dynamicPlan(sizes, limits, 42, 4, rank) for rank in range(4)]
        seen = []
        for index, group in enumerate(zip(*(p.batches for p in plans))):
            for batch in group:
                assert batch
                assert all(sum(sizes[i][k] for i in batch) <= limits[k] for k in (0, 1))
                seen.extend(batch)
            assert all(p.materialCounts[index] == sum(map(len, group)) for p in plans)
        assert all(len(p.batches) == len(plans[0].batches) for p in plans)
        assert len(set(seen)) == len(seen) == len(sizes) - plans[0].dropped
        assert plans[0].dropped < 4
        assert plans[0] == dynamicPlan(sizes, limits, 42, 4, 0)
    assert plans[0] != dynamicPlan(sizes, limits, 43, 4, 0)
    with pytest.raises(ValueError, match="mp-big.*4 atoms, 20 edges"):
        checkSizes([{"materialId": "mp-big"}], [(4, 20)], limits)
    with pytest.raises(ValueError, match="maxEdgesPerDevice"):
        batchLimits({"maxAtomsPerDevice": 15})


def testFixedPlanPreservesOrder():
    order = torch.randperm(23, generator=torch.Generator().manual_seed(42)).tolist()
    for rank in range(4):
        plan = fixedPlan(23, 42, 4, rank, 3)
        assert sum(plan.batches, []) == order[rank:20:4]
        assert plan.materialCounts == [12, 8] and plan.dropped == 3


class ToyModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.75]))

    def forward(self, inputs):
        return {"qPrediction": self.weight * inputs["value"]}


class ToyLoss(torch.nn.Module):
    def __init__(self, codec):
        super().__init__()

    def forward(self, predictions, targets):
        if isinstance(targets, tuple):
            return torch.stack([self(p, t) for p, t in zip(predictions, targets)]).mean()
        return (predictions - targets).square().mean()

    def metrics(self, prediction, target):
        return {"rawMae": (prediction - target).abs().mean().item(), "actualMaskRatio": 0.5}


def toyInput(sample, *args, **kwargs):
    n = sample["edgeIndex"].shape[1]
    return {**{k: sample[k] for k in ("edgeIndex", "atomicNumbers")},
            "value": torch.ones(n), "hiddenMask": torch.ones(n, dtype=torch.bool)}, sample["target"]


def patchToyModel(monkeypatch):
    monkeypatch.setattr(trainer, "ReconstructionModel", ToyModel)
    monkeypatch.setattr(trainer, "SocCodec", lambda **kwargs: None)
    monkeypatch.setattr(trainer, "ReconstructionLoss", ToyLoss)
    monkeypatch.setattr(trainer, "prepareSample", toyInput)


def toyRun(tmp_path, count):
    config = loadConfig("configs/pretrain.yaml")
    config["model"]["representation"] = "fullSOC"
    records = []
    for i in range(count + 1):
        name = f"mp-{i}"
        path = tmp_path / f"{name}.pt"
        torch.save({"materialId": name, "schemaVersion": 1, "atomicNumbers": torch.ones(1),
                    "edgeIndex": torch.zeros(2, 1 + i % 5, dtype=torch.long),
                    "target": torch.tensor(i / 2)}, path)
        records.append({"materialId": name, "groupId": name, "cachePath": str(path)})
    manifest = {"train": records[:-1], "validation": records[-1:], "test": []}
    for name, data in (("manifest", manifest), ("statistics", {"trainIds": [r["materialId"] for r in records[:-1]]})):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        config["data"][name + "Path"] = str(path)
    config["logging"]["enabled"] = False
    config["training"].update(device="cpu", perDeviceBatchSize=3, gradientAccumulation=2, maxOptimizerSteps=3)
    return config


def testMigrationAndExactRestart(tmp_path, monkeypatch):
    patchToyModel(monkeypatch)
    config = toyRun(tmp_path, 15)
    fixed = tmp_path / "fixed"
    config["outputDir"] = str(fixed)
    assert trainer.trainRun(config)["epoch"] == 1
    config["training"].update(maxAtomsPerDevice=5, maxEdgesPerDevice=5, maxOptimizerSteps=5)
    split = tmp_path / "split"
    config["outputDir"] = str(split)
    progress = trainer.trainRun(config, fixed / "latest.pt", switchToDynamic=True)
    assert progress["epoch"] == 1 and progress["nextBatchOffset"] == 4
    config["training"]["maxOptimizerSteps"] = 7
    config["outputDir"] = str(tmp_path / "resumed")
    trainer.trainRun(config, split / "latest.pt")
    config["outputDir"] = str(tmp_path / "continuous")
    trainer.trainRun(config, fixed / "latest.pt", switchToDynamic=True)
    a, b = [readCheckpoint(tmp_path / run / "latest.pt") for run in ("resumed", "continuous")]
    torch.testing.assert_close(a["model"]["weight"], b["model"]["weight"], atol=0, rtol=0)
    assert a["progress"] == b["progress"]
    records = json.loads((tmp_path / "manifest.json").read_text())["train"]
    assert sizeIndex(config["data"], records) == [(1, 1 + i % 5) for i in range(15)]


def testEvaluationBatches(tmp_path, monkeypatch):
    patchToyModel(monkeypatch)
    config = toyRun(tmp_path, 15)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    records = manifest["train"]
    for record in records[1:]:
        sample = torch.load(record["cachePath"], weights_only=True)
        sample["atomicNumbers"] = torch.ones(2)
        torch.save(sample, record["cachePath"])
    context = {"device": torch.device("cpu"), "rank": 0, "worldSize": 1}
    model = ToyModel({})
    args = model, records, None, {}, ToyLoss(None), config, context
    fixed, count = trainer.evaluate(*args)
    assert count == len(records)
    config["training"].update(maxAtomsPerDevice=6, maxEdgesPerDevice=8)
    config["data"]["sizeIndexPath"] = str(tmp_path / "custom.json")
    sizeIndex(config["data"], records[:1])
    loader = trainer.evaluationLoader(records, config, context, "test")
    assert [0] in loader.batch_sampler
    assert len(loader) < len(records)
    assert sorted(i for batch in loader.batch_sampler for i in batch) == list(range(count))
    assert (tmp_path / "custom.test.json").is_file()
    assert len(json.loads((tmp_path / "custom.json").read_text())["sizes"]) == 1
    actual, count = trainer.evaluate(*args, loader=loader, split="test")
    assert count == len(records)
    for key in ("loss", "rawMae", "actualMaskRatio"):
        assert actual[key] == pytest.approx(fixed[key], abs=1e-7)


def checkRank(rank, rendezvous, world, config):
    torch.set_num_threads(1)
    sizes = [(1, 1 + i % 5) for i in range(53)]
    plans = [dynamicPlan(sizes, batchLimits(config["training"]), config["seed"], world, r) for r in range(world)]
    assert any(len(a) != len(b) for a, b in zip(plans[0].batches, plans[1].batches))
    steps = []
    for start in range(0, len(plans[0].batches), 2):
        steps.append([i for plan in plans for batch in plan.batches[start:start + 2] for i in batch])

    def initialize(config):
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        return {"device": torch.device("cpu"), "rank": rank, "worldSize": world, "localRank": rank}

    createOptimizer = trainer.createOptimizer
    checked = []

    def checkedOptimizer(model, options):
        optimizer = createOptimizer(model, options)

        def compareGradient(optimizer, args, kwargs):
            indices = steps[len(checked)]
            # Analytic derivative of the global per-material mean squared error.
            expected = 2 * (model.weight.detach() - torch.tensor(indices).float().mean() / 2)
            torch.testing.assert_close(model.weight.grad, expected)
            checked.append(True)

        optimizer.register_step_pre_hook(compareGradient)
        return optimizer

    with pytest.MonkeyPatch.context() as patch:
        patchToyModel(patch)
        patch.setattr(trainer, "initializeDistributed", initialize)
        patch.setattr(trainer, "createOptimizer", checkedOptimizer)
        trainer.trainRun(config)
    assert len(checked) == len(steps)


def testFourRankAccumulation(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = toyRun(tmp_path, 53)
    config["outputDir"] = str(tmp_path / "fourRanks")
    config["training"].update(maxAtomsPerDevice=4, maxEdgesPerDevice=9, bucketSize=13,
                              epochs=1, maxOptimizerSteps=None)
    mp.spawn(checkRank, args=((tmp_path / "rendezvous").as_uri(), 4, config), nprocs=4)
