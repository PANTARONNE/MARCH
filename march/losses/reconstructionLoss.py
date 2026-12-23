"""Hierarchical Hamiltonian reconstruction and optional invariant and block losses."""
from __future__ import annotations

import math
import torch
from torch import nn
from march.training.configuration import lossWeights


def meanIrreps(blockLoss, validIrreps, hiddenMask):
    if not hiddenMask.any():
        raise ValueError("Reconstruction loss requires at least one hidden block")
    validCount = validIrreps.sum(1)
    if (validCount[hiddenMask] == 0).any():
        raise ValueError("Hidden block has no valid orbital coefficients")
    return (blockLoss * validIrreps).sum(1) / validCount.clamp_min(1)


def meanBlocks(perBlock, hiddenMask, lossOrbit, onsiteMask):
    """Reduce one or more loss columns in the same orbit traversal."""
    typeLosses = []
    for onsite in (True, False):
        selected = hiddenMask & (onsiteMask == onsite)
        if not selected.any():
            continue
        orbitLosses = []
        for orbit in torch.unique(lossOrbit[selected]):
            members = selected & (lossOrbit == orbit)
            orbitLosses.append(perBlock[members].mean(0))
        typeLosses.append(torch.stack(orbitLosses).mean(0))
    return torch.stack(typeLosses).mean(0)


def hierarchicalMean(blockLoss, validIrreps, hiddenMask, lossOrbit, onsiteMask):
    return meanBlocks(meanIrreps(blockLoss, validIrreps, hiddenMask), hiddenMask, lossOrbit, onsiteMask)


class ReconstructionLoss(nn.Module):
    def __init__(self, codec, options=None):
        super().__init__()
        self.codec = codec
        self.traceWeight, self.blockWeight = lossWeights({} if options is None else options)
        self.logKeys = ("loss",)
        if self.traceWeight or self.blockWeight:
            self.logKeys += ("reconLoss", "traceLoss", "blockLoss")

    def projectRaw(self, prediction, target):
        """Denormalize, official inverse and project in raw matrix space."""
        raw = self.codec.decode(prediction * target["qScale"])
        raw = raw * target["support"]
        duplicateGroup = target["duplicateGroup"]
        # Repeated stored copies represent one physical block before projection.
        sums = torch.zeros_like(raw).index_add(0, duplicateGroup, raw)
        counts = torch.bincount(duplicateGroup, minlength=len(raw)).clamp_min(1)
        raw = (sums / counts[:, None, None])[duplicateGroup]
        return .5 * (raw + raw[target["reverseIndex"]].mH)

    def projectPrediction(self, prediction, target):
        raw = self.projectRaw(prediction, target)
        return raw, self.codec.encode(raw)

    def forward(self, prediction, target):
        if isinstance(target, (list, tuple)):
            if len(prediction) != len(target) or not target:
                raise ValueError("Material prediction/target batch lengths differ or are empty")
            return torch.stack([self.forward(p, t) for p, t in zip(prediction, target)]).mean()
        return self.components(prediction, target)["loss"]

    def components(self, prediction, target, *, returnRaw=False):
        """Compute one material's objective, optionally reusing its projection for MAE."""
        output = prediction if isinstance(prediction, dict) else {"qPrediction": prediction}
        raw, projected = self.projectPrediction(output["qPrediction"], target)
        squared = ((projected - target["qTarget"]) / target["qScale"]).square()
        perIrrep = torch.zeros_like(target["validIrreps"], dtype=squared.dtype)
        perIrrep.scatter_add_(1, self.codec.coefficientToIrrep[None].expand(len(squared), -1), squared)
        perIrrep = perIrrep / self.codec.irrepDimensions
        hidden = target["hiddenMask"]
        recon = meanIrreps(perIrrep, target["validIrreps"], hidden)
        groups = (hidden, target["lossOrbit"], target["onsiteMask"])
        if self.traceWeight or self.blockWeight:
            scale = target["hGlobal"]
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("Auxiliary losses require a finite positive global H RMS")
            support = target["support"]
            count = support.sum((1, 2)).to(recon.dtype)
            truth = target["hamiltonian"].masked_fill(~support, 0.)
            trace = block = torch.zeros_like(recon)
            if self.traceWeight:
                if "tracePrediction" not in output or output["tracePrediction"].shape != recon.shape:
                    raise ValueError("Trace supervision requires one tracePrediction per block")
                label = torch.log1p(truth.abs().square().sum((1, 2)) / (count * scale**2))
                trace = (output["tracePrediction"] - label).abs()
            if self.blockWeight:
                residual = torch.linalg.vector_norm(raw - truth, dim=(1, 2))
                block = residual / (count.sqrt() * scale)
            recon, trace, block = meanBlocks(torch.stack((recon, trace, block), 1), *groups).unbind()
            total = recon + self.traceWeight * trace + self.blockWeight * block
        else:
            total = recon = meanBlocks(recon, *groups)
            trace = block = recon.new_zeros(())
        parts = dict(loss=total, reconLoss=recon, traceLoss=trace, blockLoss=block)
        return (parts, raw.detach()) if returnRaw else parts

    @torch.no_grad()
    def metrics(self, prediction, target, *, paired=None):
        q = prediction["qPrediction"] if isinstance(prediction, dict) else prediction
        return self.rawMetrics(self.projectRaw(q, target), target, paired=paired)

    @torch.no_grad()
    def rawMetrics(self, raw, target, *, paired=None):
        errors = (raw - target["hamiltonian"]).abs()
        selected = target["hiddenMask"][:, None, None] & target["support"]
        result = {"rawMae": errors[selected].mean().item(),
                  "actualMaskRatio": float(target["actualMaskRatio"])}
        for onsite, name in ((True, "onsiteMae"), (False, "offsiteMae")):
            mask = selected & (target["onsiteMask"] == onsite)[:, None, None]
            result[name] = errors[mask].mean().item() if mask.any() else 0.0
        if paired is not None:
            # StoH predicts in the all-block gauge. Estimate its visible-block
            # shift from the prediction alone, using the same V as H -> H.
            hidden, overlap, hiddenTarget = paired
            visibleS = overlap[~hidden]
            shift = (visibleS.conj() * raw[~hidden]).real.sum() / visibleS.abs().square().sum()
            difference = raw[hidden] - shift * overlap[hidden] - hiddenTarget
            result["pairedRawMae"] = difference.abs()[target["support"][hidden]].mean().item()
            result["pairedActualMaskRatio"] = hidden.float().mean().item()
        return result


