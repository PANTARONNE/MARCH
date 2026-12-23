"""Geometry-only pretraining, matched initialization and gauge-aware scoring."""
import pytest
import torch
from e3nn import o3

from march.codec import SocCodec
from march.data import pipeline
from march.losses.reconstructionLoss import ReconstructionLoss
from march.models import ReconstructionModel
from march.optim.optimizerFactory import createOptimizer
from march.optim.schedulerFactory import createScheduler
from march.training.batching import batchLimits, dynamicPlan
from march.training.configuration import loadConfig
from march.training.trainer import evaluate, pairedEvaluationTarget
from testCodec import transformCoefficients
from testData import makeSample, unitStatistics


mode = "structureOnly"


@pytest.fixture(scope="module")
def codec():
    torch.set_num_threads(2)
    return SocCodec(representation="fullSOC")


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    return ReconstructionModel({"representation": "fullSOC", "preset": "smoke", "inputMode": mode}).eval()


def testMatchedInitializationAndTrainingPlan():
    torch.set_num_threads(2)
    baseline = loadConfig("configs/pretrain_30.yaml")
    structure = loadConfig("configs/pretrain_StoH.yaml")
    assert structure["model"] == dict(baseline["model"], inputMode=mode)
    assert structure["data"] == dict(baseline["data"], statisticsPath="runs/dataPreparationStratified/statistics_scalar_StoH.json")
    assert structure["outputDir"] != baseline["outputDir"]
    for key in ("optimizer", "scheduler", "training", "seed", "logging"):
        assert structure[key] == baseline[key]
    models, rates, plans = [], [], []
    for config in (baseline, structure):
        torch.manual_seed(config["seed"])
        net = ReconstructionModel(config)
        models.append(net)
        optimizer = createOptimizer(net, config["optimizer"])
        assert isinstance(optimizer, torch.optim.Adam) and len(optimizer.param_groups) == 1
        epochs = config["training"]["epochs"]
        scheduler = createScheduler(optimizer, config["scheduler"], epochs, config["seed"])
        lr = []
        for epoch in range(epochs):
            scheduler.step(epoch)
            lr.append(optimizer.param_groups[0]["lr"])
        rates.append((optimizer.defaults, lr))
        sizes = [(4 + i, 1100 + i * 50) for i in range(100)]
        plans.append([dynamicPlan(sizes, batchLimits(config["training"]), config["seed"], 4, r)
                      for r in range(4)])
    assert plans[0] == plans[1] and rates[0] == rates[1]
    first, second = models
    assert second.hiddenIrreps.dim == 392
    assert first.irrepRmsFloor == second.irrepRmsFloor == torch.finfo(torch.float32).eps ** .5
    for name in ("backbone", "contextMerge", "head", "inputEncoder.elements", "inputEncoder.geometryProjection"):
        left, right = (m.get_submodule(name) for m in models)
        assert type(left) is type(right)
        assert {k: p.requires_grad for k, p in left.named_parameters()} == {
            k: p.requires_grad for k, p in right.named_parameters()}
        torch.testing.assert_close(left.state_dict(), right.state_dict(), atol=0, rtol=0)
    assert not hasattr(second.inputEncoder, "fullProduct")
    assert not hasattr(second.inputEncoder, "shellPooling")
    assert sum(p.numel() for p in first.inputEncoder.parameters()) > sum(
        p.numel() for p in second.inputEncoder.parameters())
    # A legacy state dict must switch to the old arithmetic on load and keep it
    # across another save/load cycle. The state dict has no extra tensor keys.
    current = first.state_dict()
    legacy = first.state_dict()
    legacy._metadata[""]["version"] = 1
    first.load_state_dict(legacy)
    assert first.irrepRmsFloor == 0 and first.state_dict()._metadata[""]["version"] == 1
    first.load_state_dict(current)
    assert first.irrepRmsFloor == second.irrepRmsFloor


def testAllBlockStatisticsAndIsolation(monkeypatch, codec, model):
    def noMask(*args, **kwargs):
        pytest.fail("StoH training cannot sample a mask")
    monkeypatch.setattr(pipeline, "chooseReference", noMask)
    sample = makeSample()
    stats = pipeline.fitStatistics([sample], codec, inputMode=mode)
    assert stats["energyReference"] == "allBlocks" and "s" not in stats and "maskRatio" not in stats
    inputs, target = pipeline.prepareSample(sample, codec, stats, inputMode=mode)
    assert set(inputs) == {"edgeIndex", "edgeVec", "atomicNumbers"}
    assert target["hiddenMask"].all() and target["actualMaskRatio"] == 0
    assert target["reference"].item() == pytest.approx(26 / 7)
    valid = target["validIrreps"][:, codec.coefficientToIrrep]
    rms = target["qTarget"][valid].square().mean().sqrt()
    torch.testing.assert_close(target["qScale"][valid], rms.expand_as(target["qScale"][valid]))
    shifted = dict(sample, hamiltonian=sample["hamiltonian"] + 7.5 * sample["overlap"])
    _, newTarget = pipeline.prepareSample(shifted, codec, stats, epoch=3, maskRatio=.5, inputMode=mode)
    torch.testing.assert_close(newTarget["qTarget"], target["qTarget"], atol=2e-6, rtol=1e-5)
    changed = dict(sample, hamiltonian=-sample["hamiltonian"], overlap=sample["overlap"] * 2)
    other, different = pipeline.prepareSample(changed, codec, stats, inputMode=mode)
    assert not torch.equal(target["qTarget"], different["qTarget"])
    torch.testing.assert_close(inputs, other, atol=0, rtol=0)
    torch.testing.assert_close(model(inputs), model(other), atol=0, rtol=0)
    for key in ("qH", "qS", "support", "hiddenMask", "reference", "lossOrbit"):
        with pytest.raises(ValueError, match="isolation"):
            model(dict(inputs, **{key: torch.ones(1)}))
    with pytest.raises(ValueError, match="denominator") as error:
        pipeline.prepareSample(dict(sample, overlap=torch.zeros_like(sample["overlap"])), codec, stats, inputMode=mode)
    assert sample["materialId"] in str(error.value)
    with pytest.raises(ValueError, match="training samples"):
        pipeline.fitStatistics([dict(sample, split="test")], codec, inputMode=mode)
    with pytest.raises(ValueError, match="incompatible"):
        pipeline.prepareSample(sample, codec, unitStatistics(), inputMode=mode)
    with pytest.raises(ValueError, match="incompatible"):
        pipeline.prepareSample(sample, codec, stats)


def testPairedReferenceAndFullSupervision(codec):
    sample = makeSample()
    stats = pipeline.fitStatistics([sample], codec, inputMode=mode)
    _, target = pipeline.prepareSample(sample, codec, stats, inputMode=mode)
    _, baseline = pipeline.prepareSample(sample, codec, unitStatistics(), seed=12026)
    paired = pairedEvaluationTarget(sample, 12026, .3, codec.device)
    hidden, overlap, truth = paired
    assert torch.equal(hidden, baseline["hiddenMask"])
    torch.testing.assert_close(truth, baseline["hamiltonian"][hidden])
    loss = ReconstructionLoss(codec)
    prediction = target["qTarget"] / target["qScale"]
    assert loss(prediction, target) < 1e-10
    predicted = target["hamiltonian"] + 3 * overlap
    biased = codec.encode(predicted) / target["qScale"]
    metrics = loss.metrics(biased, target, paired=paired)
    assert metrics["rawMae"] > 0 and metrics["pairedRawMae"] < 2e-6
    assert metrics["pairedActualMaskRatio"] == baseline["actualMaskRatio"]
    predicted[hidden, 0, 0] += 2
    predicted[hidden, 27, 27] += 2
    biased = codec.encode(predicted) / target["qScale"]
    assert loss.metrics(biased, target, paired=paired)["pairedRawMae"] == pytest.approx(1., abs=2e-6)
    # Even an error exclusively outside the evaluation mask contributes to training.
    perturbed = target["hamiltonian"].clone()
    perturbed[~hidden, 0, 0] += 1
    assert loss(codec.encode(perturbed) / target["qScale"], target) > 0
    invalid = ~target["validIrreps"][:, codec.coefficientToIrrep]
    assert loss(prediction.masked_fill(invalid, 100), target) < 1e-10
    projected = loss.projectRaw(torch.randn_like(prediction), target)
    torch.testing.assert_close(projected, projected[target["reverseIndex"]].mH)
    assert not projected[~target["support"]].any()


@pytest.mark.parametrize("periodic", [False, True])
def testGeometryEquivarianceAndPermutation(model, periodic):
    vector = torch.tensor([1., .4, -.2])
    sample = {"atomicNumbers": torch.tensor([8, 6]),
              "edgeIndex": torch.tensor([[0, 1, 0, 1], [0, 1, 1, 0]]),
              "edgeVec": torch.stack([torch.zeros(3), torch.zeros(3), vector, -vector])}
    if periodic:
        crystal = makeSample()
        sample = {key: crystal[key] for key in model.allowedInputs}
    original = model(sample)["qPrediction"].detach()
    for rotation in (o3.rand_matrix(), -torch.eye(3)):
        transformed = model(dict(sample, edgeVec=sample["edgeVec"] @ rotation))["qPrediction"]
        expected = transformCoefficients(original, model.outputIrreps, rotation)
        torch.testing.assert_close(transformed, expected, rtol=2e-3, atol=2e-3)
    permuted = dict(sample, atomicNumbers=sample["atomicNumbers"].flip(0),
                    edgeIndex=len(sample["atomicNumbers"]) - 1 - sample["edgeIndex"])
    torch.testing.assert_close(model(permuted)["qPrediction"], original, atol=3e-5, rtol=3e-5)


def testSingleForwardPairedEvaluationAndAbsentTypes(codec, model):
    config = loadConfig("configs/pretrain_StoH.yaml")
    config["model"]["representation"] = "fullSOC"
    samples = [makeSample("mp-1"), makeSample("mp-2")]
    stats = pipeline.fitStatistics(samples, codec, inputMode=mode)
    # Drop the onsite edge from the second crystal while retaining reverse pairs.
    second = samples[1]
    second["edgeIndex"] = second["edgeIndex"][:, 1:]
    for key in ("edgeVec", "support", "hamiltonian", "overlap", "lossOrbit", "onsiteMask", "maskGroup"):
        second[key] = second[key][1:]
    for key in ("reverseIndex", "duplicateGroup"):
        second[key] = second[key][1:] - 1
    calls = []
    handle = model.register_forward_hook(lambda module, args, out: calls.append(out["qPrediction"].detach()))
    objective = ReconstructionLoss(codec)
    try:
        metrics, count = evaluate(model, samples, codec, stats, objective, config,
                                  {"device": codec.device, "rank": 0, "worldSize": 1}, loader=[samples])
    finally:
        handle.remove()
    assert len(calls) == 1 and count == 2
    assert metrics["actualMaskRatio"] == 0 and 0 < metrics["paired30ActualMaskRatio"] < 1
    assert metrics["paired30RawMae"] > 0
    _, first = pipeline.prepareSample(samples[0], codec, stats, inputMode=mode)
    expected = objective.metrics(calls[0][:7], first)["onsiteMae"]
    assert metrics["onsiteMae"] == pytest.approx(expected)
