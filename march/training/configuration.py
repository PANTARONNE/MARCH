"""Portable YAML configuration and reproducible run directories."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import yaml


def lossWeights(options):
    """Missing loss settings preserve the original reconstruction-only experiment."""
    if not isinstance(options, dict):
        raise ValueError("loss must be a mapping")
    weights = []
    for name in ("traceWeight", "blockWeight"):
        value = options.get(name, 0.)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"loss.{name} must be a finite nonnegative number")
        weights.append(float(value))
    return tuple(weights)


def mergeConfig(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = mergeConfig(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def loadConfig(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping")
    parent = config.pop("extends", None)
    if parent:
        config = mergeConfig(loadConfig(path.parent / parent), config)
    lossWeights(config.get("loss", {}))
    model = config.get("model")
    if model is not None:
        representation = model.setdefault("representation", "spinScalar")
        if representation not in ("spinScalar", "fullSOC"):
            raise ValueError(f"Unknown representation: {representation}")
    return config


def configDigest(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def saveConfig(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
