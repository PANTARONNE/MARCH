"""Auxiliary heads, physical units, supervision masks and reporting."""
import math

import pytest
import torch
from e3nn import o3

from march.codec import SocCodec
from march.data.pipeline import fitStatistics, prepareSample, spinScalarSample
from march.losses.reconstructionLoss import ReconstructionLoss
from march.models import ReconstructionModel
from march.training.configuration import loadConfig, lossWeights
from march.training.trainer import evaluate
from testData import makeSample


@pytest.fixture(scope="module")
def codec():
    torch.set_num_threads(2)
    return SocCodec()


@pytest.mark.parametrize("value", [-.1, float("nan"), float("inf"), True, "0.1", None])
def testWeightValidation(value):
    for key in ("traceWeight", "blockWeight"):
        with pytest.raises(ValueError, match=key):
            lossWeights({key: value})


@pytest.mark.parametrize("trace,block", [(0, 0), (.1, 0), (0, .2), (.1, .2)])
def testAuxiliaryTermsAndMasks(codec, trace, block):
    # One visible block, one supervised reverse pair, four valid elements per block.
    support = torch.zeros(3, 27, 27, dtype=torch.bool)
    support[:, :2, :2] = True
    truth = torch.zeros_like(support, dtype=torch.float)
    truth[:, 0, 0] = 3.
    truth[:, 1, 1] = 4.
    target = dict(hamiltonian=truth, qTarget=codec.encode(truth), support=support,
                  validIrreps=codec.validIrreps(support), qScale=torch.ones(3, 729),
                  hGlobal=2., hiddenMask=torch.tensor([False, True, True]),
                  reverseIndex=torch.tensor([0, 2, 1]), duplicateGroup=torch.arange(3),
                  onsiteMask=torch.tensor([True, False, False]), lossOrbit=torch.tensor([0, 1, 1]))
    raw = torch.zeros_like(truth)
    raw[0] = 200.
    raw[~support] = 300.
    # Anti-Hermitian error is removed before computing the block norm.
    raw[1, 0, 0], raw[2, 0, 0] = 7., -7.
    output = {"qPrediction": codec.encode(raw).requires_grad_()}
    if trace:
        output["tracePrediction"] = torch.tensor([400., 0., 0.], requires_grad=True)
    objective = ReconstructionLoss(codec, dict(traceWeight=trace, blockWeight=block))
    parts = objective.components(output, target)
    baseline = ReconstructionLoss(codec)(output["qPrediction"], target)
    torch.testing.assert_close(parts["reconLoss"], baseline, atol=0, rtol=0)
    assert parts["traceLoss"].item() == pytest.approx(math.log1p(25 / 16) if trace else 0.)
    assert parts["blockLoss"].item() == pytest.approx(5 / 4 if block else 0.)
    torch.testing.assert_close(parts["loss"], baseline + trace * parts["traceLoss"] + block * parts["blockLoss"])
    parts["loss"].backward()
    for value in output.values():
        assert value.grad.isfinite().all() and not value.grad[0].any()
    perfect = {"qPrediction": target["qTarget"].clone().requires_grad_(),
               "tracePrediction": torch.full((3,), math.log1p(25 / 16))}
    perfectLoss = objective(perfect, target)
    assert perfectLoss.item() == pytest.approx(0., abs=1e-7)
    perfectLoss.backward()
    assert perfect["qPrediction"].grad.isfinite().all()


def testTraceHeadAndSharedInitialization(codec):
    config = loadConfig("configs/pretrain_StoH_traceBlock.yaml")
    config["model"]["preset"] = "smoke"
    torch.manual_seed(2026)
    baseline = ReconstructionModel(config["model"])
    torch.manual_seed(2026)
    model = ReconstructionModel(config)
    assert baseline.traceHead is None and model.traceHead.in_features == 64
    state = model.state_dict()
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)
    sample = spinScalarSample(makeSample())
    stats = fitStatistics([sample], codec, inputMode=model.inputMode)
    inputs, target = prepareSample(sample, codec, stats, inputMode=model.inputMode)
    output = model(inputs)
    assert len(model.encode(inputs)) == 2
    torch.testing.assert_close(output["qPrediction"], baseline(inputs)["qPrediction"], atol=0, rtol=0)
    objective = ReconstructionLoss(codec, config["loss"])
    for rotation in (o3.rand_matrix(), -torch.eye(3)):
        transformed = model(dict(inputs, edgeVec=inputs["edgeVec"] @ rotation))
        torch.testing.assert_close(transformed["tracePrediction"], output["tracePrediction"], atol=2e-3, rtol=2e-3)
    parts = objective.components(output, target)
    parts["traceLoss"].backward()
    for module in (model.traceHead, model.backbone.traceGrad[-1], model.backbone.blocks[0]):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grads) and any(g.abs().sum() > 0 for g in grads)


def testHtoHMissingSupervisedTypes(codec):
    config = loadConfig("configs/pretrain_30_traceBlock.yaml")
    # At 30%, the 7-edge crystal hides an offsite pair. The 3-edge one hides only onsite.
    samples = [spinScalarSample(makeSample(f"mp-{i}")) for i in (1, 2)]
    for key in ("edgeVec", "support", "hamiltonian", "overlap", "onsiteMask", "maskGroup",
                "lossOrbit", "duplicateGroup", "reverseIndex"):
        samples[1][key] = samples[1][key][:3]
    samples[1]["edgeIndex"] = samples[1]["edgeIndex"][:, :3]
    stats = fitStatistics(samples, codec)
    objective = ReconstructionLoss(codec, config["loss"])

    class ZeroModel(torch.nn.Module):
        def forward(self, inputs):
            return dict(qPrediction=torch.zeros_like(inputs["qH"]),
                        tracePrediction=torch.zeros(len(inputs["qH"])))

    context = dict(device=codec.device, rank=0, worldSize=1)
    metrics, count = evaluate(ZeroModel(), samples, codec, stats, objective, config, context, loader=[samples])
    assert count == 2
    for sample, name in zip(samples, ("offsite", "onsite")):
        _, t = prepareSample(sample, codec, stats, seed=config["data"]["validationMaskSeed"])
        assert (t["onsiteMask"][t["hiddenMask"]] == (name == "onsite")).all()
        expected = t["hamiltonian"][t["hiddenMask"]][:, 0, 0].abs().mean().item()
        assert metrics[name + "Mae"] == pytest.approx(expected)
    only, _ = evaluate(ZeroModel(), samples[:1], codec, stats, objective, config, context, loader=[samples[:1]])
    assert "onsiteMae" not in only and "offsiteMae" in only
