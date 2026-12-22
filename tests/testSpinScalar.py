"""Real spin-trace projection, and scalar reconstruction."""
import pytest
import torch
from e3nn import o3

from march.codec import SocCodec
from march.data.pipeline import (accumulateStatistics, finishStatistics, fitStatistics,
                                 prepareSample, spinScalarSample)
from march.losses.reconstructionLoss import ReconstructionLoss
from march.training.configuration import loadConfig
from march.training.checkpoints import readCheckpoint
from march.training.trainer import trainRun
from testCodec import transformCoefficients
from testData import makeSample, unitStatistics


def testRepresentationDefaultsAndLegacyCheckpoint(tmp_path):
    config = loadConfig("configs/pretrain_30.yaml")
    fifty = loadConfig("configs/pretrain_50.yaml")
    full = loadConfig("configs/pretrain_SOC.yaml")
    assert config["model"]["representation"] == "spinScalar"
    assert full["model"]["representation"] == "fullSOC"
    assert full["data"]["cacheRoot"] != config["data"]["cacheRoot"]
    assert fifty["data"]["statisticsPath"] == config["data"]["statisticsPath"]
    assert fifty["data"]["statisticsMaskRatio"] == .3 and fifty["data"]["maskRatio"] == .5
    path = tmp_path / "legacy.pt"
    torch.save({"config": {"model": {"preset": "smoke"}}}, path)
    assert readCheckpoint(path)["config"]["model"]["representation"] == "fullSOC"
    config["training"]["device"] = "cpu"
    with pytest.raises(ValueError, match="across Hamiltonian representations"):
        trainRun(config, path)


def testScalarProjectionAndSupport():
    sample = makeSample()
    sample["hamiltonian"][0, 0, 0] = 5 + 4j
    sample["hamiltonian"][0, 27, 27] = 3 - 2j
    sample["hamiltonian"][0, 0, 27] = 9 + 8j
    scalar = spinScalarSample(sample)
    assert scalar["hamiltonian"][0, 0, 0] == 4
    assert scalar["audit"]["hamiltonianImaginaryResidual"] == 1
    for key in ("hamiltonian", "overlap", "support"):
        value = scalar[key]
        assert value.shape == (7, 27, 27)
        assert value.dtype == (torch.bool if key == "support" else torch.float32)
        assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
    sample["support"][0, 27, 27] = False
    with pytest.raises(ValueError, match="spin sectors"):
        spinScalarSample(sample)


def testScalarCodec():
    torch.manual_seed(2026)
    codec = SocCodec()
    assert codec.irreps.dim == 729 and codec.irreps.lmax == 6
    raw = torch.randn(3, 27, 27)
    support = torch.zeros_like(raw, dtype=torch.bool)
    support[:, 4:7, 20:27] = True
    valid = codec.validIrreps(support)
    assert valid.sum(1).tolist() == [3] * 3
    assert not codec.encode(raw * support)[~valid[:, codec.coefficientToIrrep]].any()
    q = codec.encode(raw)
    assert (codec.decode(q) - raw).norm() < raw.norm() * 1e-5


def testScalarRotation():
    # Match the precision used for the full-SOC Wigner rotation reference.
    torch.manual_seed(27)
    codec = SocCodec(dtype=torch.float64)
    raw = torch.randn(3, 27, 27, dtype=torch.float64)
    q = codec.encode(raw)
    for rotation in (o3.rand_matrix(dtype=raw.dtype), -torch.eye(3, dtype=raw.dtype)):
        expected = transformCoefficients(q, codec.irreps, rotation)
        torch.testing.assert_close(codec.encode(codec.rotate(raw, rotation)), expected, atol=2e-5, rtol=2e-5)
        # Check FP32 in the same matrix norm used for the round trip.
        single = SocCodec()
        observed = single.encode(single.rotate(raw.float(), rotation.float()))
        assert (observed - expected).norm() / expected.norm() < 1e-5


@pytest.mark.parametrize("mode", ["hAndS", "structureOnly"])
def testScalarTargetsAndGauge(mode):
    sample = spinScalarSample(makeSample())
    codec = SocCodec()
    stats = fitStatistics([sample], codec, inputMode=mode)
    assert stats["representation"] == "spinScalar"
    inputs, target = prepareSample(sample, codec, stats, inputMode=mode)
    shifted = dict(sample, hamiltonian=sample["hamiltonian"] + 4 * sample["overlap"])
    _, other = prepareSample(shifted, codec, stats, inputMode=mode)
    torch.testing.assert_close(target["qTarget"], other["qTarget"])
    objective = ReconstructionLoss(codec)
    assert objective(target["qTarget"] / target["qScale"], target) < 1e-9
    if mode == "hAndS":
        hidden = target["hiddenMask"]
        sample["hamiltonian"][hidden, 0, 0] += 12
        changed, _ = prepareSample(sample, codec, stats)
        for key in inputs:
            torch.testing.assert_close(changed[key], inputs[key], rtol=0, atol=0)
    else:
        assert set(inputs) == {"edgeIndex", "edgeVec", "atomicNumbers"}
    with pytest.raises(ValueError, match="representation"):
        prepareSample(sample, codec, unitStatistics())
    with pytest.raises(ValueError, match="representation"):
        fitStatistics([makeSample()], codec)


def testScalarStatisticsCombineBeforeRms():
    codec = SocCodec()
    samples = [spinScalarSample(makeSample(f"mp-{i}")) for i in range(3)]
    samples[-1]["hamiltonian"] *= 5
    shards = [samples[:2], samples[2:]]
    partials = [accumulateStatistics(shard, codec, 2026, .3, "hAndS") for shard in shards]
    result = finishStatistics(partials, codec, 2026, .3, "hAndS")
    reference = fitStatistics(samples, codec)
    assert result["trainingDigest"] == reference["trainingDigest"]
    for channel in ("h", "s"):
        assert result[channel]["global"] == pytest.approx(reference[channel]["global"])
        assert result[channel]["groups"] == pytest.approx(reference[channel]["groups"])


def testScalarDuplicateProjection():
    codec = SocCodec()
    raw = torch.randn(4, 27, 27)
    target = dict(support=torch.ones_like(raw, dtype=torch.bool), qScale=torch.ones(4, 729),
                  reverseIndex=torch.tensor([2, 2, 0, 0]), duplicateGroup=torch.tensor([0, 0, 2, 2]))
    projected = ReconstructionLoss(codec).projectRaw(codec.encode(raw), target)
    expected = (raw[0] + raw[1] + raw[2].T + raw[3].T) / 4
    torch.testing.assert_close(projected, torch.stack([expected, expected, expected.T, expected.T]))
