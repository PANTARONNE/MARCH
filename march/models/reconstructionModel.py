"""Target-isolated reconstruction model and reusable encoder interface."""
import torch
from torch import nn
from e3nn import o3
from march.codec import SocCodec
from march.heads import ReconstructionHead
from march.training.configuration import lossWeights
from .inputEncoder import GeometryInputEncoder, InputEncoder
from .backbone import NextHamBackbone


irrepPowerFloor = torch.finfo(torch.float32).eps


def guardNearZeroIrreps(norm, inputs):
    """Prevent FP32 cancellation residuals from growing under repeated normalization."""
    features, = inputs
    parts = []
    for (_, irrep), region in zip(norm.irreps, norm.irreps.slices()):
        field = features[:, region]
        if irrep.l:
            # Match the layer's reduction over copies and magnetic components.
            # A decision per component would break rotational equivariance.
            power = field.detach().square().mean(dim=-1, keepdim=True)
            field = field.masked_fill(power < irrepPowerFloor, 0.)
        parts.append(field)
    return torch.cat(parts, dim=-1),


def hiddenRepresentation(width):
    if width not in ("main", "smoke"):
        raise ValueError("model.width must be main or smoke")
    divisor = 4 if width == "smoke" else 1
    return o3.Irreps([(mul // divisor, ir) for mul, ir in o3.Irreps(
        "32x0e+16x1o+16x1e+8x2e+8x2o+8x3e+8x3o+8x4e")])


class ReconstructionModel(nn.Module):
    # PyTorch stores this in state_dict metadata, including after a resumed run.
    _version = 2
    allowedInputs = frozenset(("qH", "qS", "hiddenMask", "support", "edgeIndex",
                              "edgeVec", "atomicNumbers"))

    def __init__(self, config=None):
        super().__init__()
        config = config or {}
        traceWeight, _ = lossWeights(config.get("loss", {}))
        config = config.get("model", config)
        self.inputMode = config.get("inputMode", "hAndS")
        if self.inputMode not in ("hAndS", "sOnly", "structureOnly"):
            raise ValueError(f"Unknown inputMode: {self.inputMode}")
        width = config.get("preset", config.get("width", "main"))
        if not config.get("traceGrad", True):
            raise ValueError("This pretraining preset requires TraceGrad; replace the backbone for an ablation")
        smoke = width == "smoke"
        self.hiddenIrreps = hiddenRepresentation(width)
        self.representation = config.get("representation", "spinScalar")
        codec = SocCodec(representation=self.representation)
        self.outputIrreps = codec.irreps
        self.inputEncoder = InputEncoder(
            self.outputIrreps, self.hiddenIrreps, config.get("fullMultiplicity", 1 if smoke else 2))
        traceInvariant = config.get("traceInvariant", 64 if smoke else 256)
        self.backbone = NextHamBackbone(
            self.hiddenIrreps, numLayers=config.get("layers", config.get("numLayers", 4)),
            numHeads=config.get("attentionHeads", config.get("numHeads", 4)), radialBasis=config.get("radialBasis", 64),
            radialMaximum=config.get("radialMaximum", 10.0),
            traceInvariant=traceInvariant,
            traceHidden=config.get("traceHidden", 256 if smoke else 1024))
        self.contextMerge = o3.Linear(self.hiddenIrreps + self.hiddenIrreps + self.hiddenIrreps, self.hiddenIrreps)
        self.head = ReconstructionHead(
            self.hiddenIrreps, self.outputIrreps, config.get("headMultiplicity", 1 if smoke else 2))
        self.traceHead = None
        if traceWeight > 0:
            # Keep all baseline initializations, including the StoH input swap, identical.
            with torch.random.fork_rng(devices=[]):
                self.traceHead = nn.Linear(traceInvariant, 1)
        # Swap only after building every shared layer, preserving the original
        # initialization RNG sequence for paired runs and old H/S checkpoints.
        if self.inputMode == "structureOnly":
            self.allowedInputs = frozenset(("edgeIndex", "edgeVec", "atomicNumbers"))
            self.inputEncoder = GeometryInputEncoder(self.inputEncoder)
        self._normGuards = []
        self._setNormGuards(True)

    def _setNormGuards(self, enabled):
        if enabled == bool(self._normGuards):
            return
        if enabled:
            for block in self.backbone.blocks:
                for norm in (block.norm_1, block.norm_edge, block.norm_2):
                    self._normGuards.append(norm.register_forward_pre_hook(guardNearZeroIrreps))
        else:
            for handle in self._normGuards:
                handle.remove()
            self._normGuards.clear()

    @property
    def irrepRmsFloor(self):
        return irrepPowerFloor ** .5 if self._normGuards else 0.

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args, **kwargs):
        # Historical H/S runs must retain their original numerics on both
        # evaluation and resume. Preserve their version when saving again.
        self._version = local_metadata.get("version", 2 if self.inputMode == "structureOnly" else 1)
        self._setNormGuards(self._version >= 2)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args, **kwargs)

    @torch.enable_grad()
    def encode(self, modelInput, *, returnInvariant=False):
        unexpected = set(modelInput) - self.allowedInputs
        missing = self.allowedInputs - set(modelInput)
        if unexpected or missing:
            raise ValueError(f"Model input isolation failed; unexpected={unexpected}, missing={missing}")
        edgeSh = self.backbone.geometricFeatures(modelInput["edgeVec"])
        nodeFeatures, edgeFeatures = self.inputEncoder(modelInput, edgeSh)
        return self.backbone(nodeFeatures, edgeFeatures, modelInput, edgeSh, returnInvariant=returnInvariant)

    @torch.enable_grad()
    def forward(self, modelInput, returnFeatures=False):
        features = self.encode(modelInput, returnInvariant=self.traceHead is not None)
        nodeFeatures, edgeFeatures = features[:2]
        source, target = modelInput["edgeIndex"]
        predictionFeatures = edgeFeatures + self.contextMerge(
            torch.cat((edgeFeatures, nodeFeatures[source], nodeFeatures[target]), dim=-1))
        output = {"qPrediction": self.head(predictionFeatures)}
        if self.traceHead is not None:
            output["tracePrediction"] = self.traceHead(features[2]).squeeze(-1)
        # DDP discovers unused parameters through returned tensors. Returning
        # unused final node features would hide those parameters from its scan.
        if returnFeatures:
            output.update(nodeFeatures=nodeFeatures, edgeFeatures=edgeFeatures)
        return output
