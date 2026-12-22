"""Compare real four-layer TraceGrad DDP updates with serial material averaging.

Run: torchrun --standalone --nproc_per_node=2 tests/ddpConsistency.py
Use --device cuda on a server with two GPUs for the corresponding NCCL check.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from march.codec import SocCodec
from march.models.reconstructionModel import ReconstructionModel
from march.optim.optimizerFactory import createOptimizer
from march.training.configuration import loadConfig


def makeInput(index, device, inputMode, codec):
    generator = torch.Generator().manual_seed(100 + index)
    if inputMode == "structureOnly":
        vector = torch.randn(3, generator=generator)
        return {"edgeIndex": torch.tensor([[0, 1, 0, 1], [0, 1, 1, 0]], device=device),
                "edgeVec": torch.stack([torch.zeros(3), torch.zeros(3), vector, -vector]).to(device),
                "atomicNumbers": torch.tensor([6, 8], device=device)}
    qH = torch.randn(4, codec.irreps.dim, generator=generator) * .2
    hidden = torch.tensor([False, True, False, False])
    qH[hidden] = 0
    return {"qH": qH.to(device), "qS": (torch.randn(qH.shape, generator=generator) * .1).to(device),
            "hiddenMask": hidden.to(device),
            "support": torch.ones(4, codec.matrixSize, codec.matrixSize, dtype=torch.bool, device=device),
            "edgeIndex": torch.tensor([[0, 1, 0, 1], [0, 1, 1, 0]], device=device),
            "edgeVec": torch.tensor([[0., 0., 0.], [0., 0., 0.], [1., 2., 3.], [-1., -2., -3.]], device=device),
            "atomicNumbers": torch.tensor([6, 8], device=device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--inputMode", choices=["hAndS", "structureOnly"], default="hAndS")
    parser.add_argument("--representation", choices=["spinScalar", "fullSOC"])
    parser.add_argument("--seed", type=int, help="Override the initialization seed for a numerical stress test")
    parser.add_argument("--output", default="reports/cpuDdpConsistency.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rank = int(os.environ["RANK"])
    worldSize = int(os.environ["WORLD_SIZE"])
    localRank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", localRank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    distributed.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        path = "pretrain_StoH" if args.inputMode == "structureOnly" else "pretrain_30"
        experiment = loadConfig(Path(__file__).resolve().parents[1] / "configs" / f"{path}.yaml")
        seed = args.seed if args.seed is not None else experiment["seed"]
        torch.manual_seed(seed)
        config = dict(experiment["model"], preset="smoke")
        if args.representation:
            config["representation"] = args.representation
        codec = SocCodec(representation=config["representation"])
        model = ReconstructionModel(config).to(device)
        serial = ReconstructionModel(config).to(device) if rank == 0 else None
        if serial is not None:
            serial.load_state_dict(model.state_dict())
        ddp = DistributedDataParallel(model, device_ids=[localRank] if device.type == "cuda" else None,
                                       find_unused_parameters=True)
        optimizer = createOptimizer(ddp, experiment["optimizer"])
        serialOptimizer = createOptimizer(serial, experiment["optimizer"]) if rank == 0 else None
        # Each rank evaluates once per step, the serial reference worldSize
        # times. Warm up both paths before comparing the optimized TorchScript
        # kernels, without stepping Adam or retaining any warm-up gradients.
        for _ in range(2):
            for net in (ddp, serial):
                if net is not None:
                    warmup = net(makeInput(0, device, args.inputMode, codec))["qPrediction"]
                    warmup.square().mean().backward()
                    net.zero_grad(set_to_none=True)
                    del warmup
        errors = []
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = ddp(makeInput(rank + step * worldSize, device, args.inputMode, codec))["qPrediction"]
            output.square().mean().backward()
            if rank == 0:
                serialOptimizer.zero_grad(set_to_none=True)
                for material in range(worldSize):
                    expected = serial(makeInput(material + step * worldSize, device, args.inputMode, codec))["qPrediction"]
                    (expected.square().mean() / worldSize).backward()
                maximum = 0.0
                for (name, parameter), (otherName, expectedParameter) in zip(model.named_parameters(), serial.named_parameters()):
                    assert name == otherName
                    assert (parameter.grad is None) == (expectedParameter.grad is None), name
                    if parameter.grad is not None:
                        torch.testing.assert_close(parameter.grad, expectedParameter.grad,
                                                   rtol=4e-4, atol=2e-6,
                                                   msg=lambda detail: f"Step {step}, {name}: {detail}")
                        maximum = max(maximum, float((parameter.grad - expectedParameter.grad).abs().max()))
                errors.append(maximum)
            optimizer.step()
            if rank == 0:
                serialOptimizer.step()
                for (name, parameter), (_, expectedParameter) in zip(model.named_parameters(), serial.named_parameters()):
                    torch.testing.assert_close(parameter, expectedParameter, rtol=3e-4, atol=2e-5,
                                               msg=lambda detail: f"Step {step}, {name}: {detail}")
            distributed.barrier()
        if rank == 0:
            result = {"passed": True, "device": args.device, "worldSize": worldSize, "inputMode": args.inputMode,
                      "seed": seed, "optimizerSteps": 2, "maximumGradientErrors": errors,
                      "representation": codec.representation,
                      "scope": "full four-layer model including TraceGrad versus serial material averaging"}
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result), flush=True)
    finally:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
