"""Deterministic source discovery, leakage-safe structure groups and split records."""
from __future__ import annotations

import hashlib
from pathlib import Path
import random
import re

from .stratification import propertyCategories, stratifiedGroups, validatePropertyIds


def discoverSources(root, limit=None):
    sources = sorted(Path(root).glob("mp-*.pth"),
                     key=lambda path: (int(re.search(r"mp-(\d+)", path.stem).group(1)), path.name))
    return sources if limit is None else sources[:limit]


def structureGroupId(samples):
    identity = "\n".join(sorted(sample["materialId"] for sample in samples))
    return hashlib.sha256(identity.encode()).hexdigest()[:20]


def structureGroups(samples):
    """Exact material IDs and equivalent periodic structures cannot cross splits."""
    from pymatgen.core import Lattice, Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from .geometry import UnionFind

    structures = [
        Structure(Lattice(sample["lattice"].double().numpy()), sample["atomicNumbers"].tolist(),
                  sample["positions"].double().numpy(), coords_are_cartesian=True)
        for sample in samples
    ]
    matcher = StructureMatcher(ltol=.001, stol=.001, angle_tol=.1,
                               primitive_cell=True, scale=False, attempt_supercell=True)
    unions, byId, byComposition = UnionFind(len(samples)), {}, {}
    for index, (sample, structure) in enumerate(zip(samples, structures)):
        match = re.search(r"mp-\d+", sample["materialId"])
        materialId = match.group(0) if match else sample["materialId"]
        if materialId in byId:
            unions.union(index, byId[materialId])
        else:
            byId[materialId] = index
        formula = structure.composition.reduced_formula
        for previous in byComposition.setdefault(formula, []):
            if matcher.fit(structures[previous], structure):
                unions.union(index, previous)
        byComposition[formula].append(index)
    grouped = {}
    for sample, group in zip(samples, unions.labels().tolist()):
        grouped.setdefault(group, []).append(sample)
    return list(grouped.values())


def validateSplitCounts(requested, sampleCount):
    if not sampleCount:
        raise ValueError("Cannot split an empty sample pool")
    if any(value < 0 for value in requested.values()) or sum(requested.values()) == 0:
        raise ValueError("Requested split sizes must be nonnegative and nonempty")
    if sum(requested.values()) != sampleCount:
        raise ValueError(f"Split sizes request {sum(requested.values())} samples, but {sampleCount} were supplied")


def unstratifiedGroups(groups, requested, seed):
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    remaining = dict(requested)
    for group in shuffled:
        destination = max((name for name in requested if requested[name] > 0), key=remaining.get)
        remaining[destination] -= len(group)
        yield destination, group


def buildGroupedManifest(groups, requested, seed, propertyClasses=None):
    validateSplitCounts(requested, sum(map(len, groups)))
    records = {name: [] for name in requested}
    if propertyClasses is None:
        assigned = unstratifiedGroups(groups, requested, seed)
    else:
        validatePropertyIds((sample["materialId"] for group in groups for sample in group),
                            propertyClasses, "Structure groups")
        assigned = stratifiedGroups(groups, requested, seed, propertyClasses)
        categoryCounts = {name: dict.fromkeys(propertyCategories.values(), 0) for name in requested}
    for destination, group in assigned:
        groupId = structureGroupId(group)
        for sample in group:
            sample["split"], sample["groupId"] = destination, groupId
            record = {"materialId": sample["materialId"], "sourcePath": sample["sourcePath"],
                      "cachePath": sample.get("cachePath", sample["sourcePath"]), "groupId": groupId}
            if propertyClasses is not None:
                category = propertyClasses[record["materialId"]]
                record["propertyCategory"] = category
                categoryCounts[destination][category] += 1
            records[destination].append(record)
    for values in records.values():
        values.sort(key=lambda value: value["materialId"])
    records.update(schemaVersion=1, seed=seed, requestedCounts=requested,
                   actualCounts={name: len(records[name]) for name in requested},
                   structureGroupCount=len(groups), excluded=[])
    if propertyClasses is not None:
        records["propertyCategoryCounts"] = categoryCounts
    return records


def buildManifest(samples, trainCount=3500, valCount=250, testCount=250, seed=2026, *, propertyClasses=None):
    samples = list(samples)
    requested = {"train": trainCount, "validation": valCount, "test": testCount}
    validateSplitCounts(requested, len(samples))
    if propertyClasses is not None:
        samples.sort(key=lambda sample: sample["materialId"])
    return buildGroupedManifest(structureGroups(samples), requested, seed, propertyClasses)
