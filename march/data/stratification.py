"""Property label coverage and exact partition sizes for whole structure groups."""
from collections import Counter, defaultdict
import csv
import math
import random


modulusFields = ("bulk_modulus_vrh", "shear_modulus_vrh")
dielectricFields = ("e_electronic", "e_total")
propertyCategories = {
    (True, False): "modulusOnly",
    (False, True): "dielectricOnly",
    (True, True): "both",
    (False, False): "neither",
}


def finiteValue(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def readPropertyClasses(path):
    classes = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"material_id", *modulusFields, *dielectricFields}.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            materialId = (row["material_id"] or "").strip()
            if not materialId:
                raise ValueError(f"{path}:{reader.line_num}: empty material_id")
            if materialId in classes:
                raise ValueError(f"{path}:{reader.line_num}: duplicate material_id {materialId}")
            coverage = (any(finiteValue(row[key]) for key in modulusFields),
                        any(finiteValue(row[key]) for key in dielectricFields))
            classes[materialId] = propertyCategories[coverage]
    return classes


def validatePropertyIds(materialIds, classes, source):
    counts = Counter(materialIds)
    differences = {
        "duplicate IDs": {materialId for materialId, count in counts.items() if count > 1},
        "missing CSV materials": classes.keys() - counts.keys(),
        "IDs absent from CSV": counts.keys() - classes.keys(),
    }
    problems = [f"{kind} ({len(ids)}): {', '.join(sorted(ids)[:10])}"
                for kind, ids in differences.items() if ids]
    if problems:
        raise ValueError(f"{source}: {'; '.join(problems)}")


def stratifiedGroups(groups, requested, seed, classes):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    byProfile = defaultdict(list)
    for group in groups:
        coverage = Counter(classes[record["materialId"]] for record in group)
        profile = tuple(coverage[category] for category in propertyCategories.values())
        byProfile[profile].append(group)
    profiles = sorted(byProfile)
    membership = np.asarray(profiles)
    groupCounts = np.asarray([len(byProfile[profile]) for profile in profiles])
    splitCounts = np.asarray(list(requested.values()))
    nProfiles, nCategories = membership.shape
    nSplits = len(requested)
    targets = np.outer(groupCounts @ membership, splitCounts) / splitCounts.sum()

    # Integer variables count groups assigned to each split for each profile.
    # Continuous variables bound the absolute deviation of each category count.
    assignments = np.arange(nProfiles * nSplits).reshape(nProfiles, nSplits)
    deviations = assignments.size + np.arange(nCategories * nSplits).reshape(nCategories, nSplits)
    nVariables = assignments.size + deviations.size
    profileTotals = np.zeros((nProfiles, nVariables))
    profileTotals[np.arange(nProfiles)[:, None], assignments] = 1
    splitTotals = np.zeros((nSplits, nVariables))
    splitTotals[np.arange(nSplits)[:, None], assignments.T] = membership.sum(axis=1)
    categoryTotals = np.zeros((deviations.size, nVariables))
    for split in range(nSplits):
        categoryTotals[np.ix_(np.arange(split, deviations.size, nSplits), assignments[:, split])] = membership.T
    above = categoryTotals.copy()
    below = -categoryTotals
    above[np.arange(deviations.size), deviations.ravel()] = -1
    below[np.arange(deviations.size), deviations.ravel()] = -1
    objective = np.zeros(nVariables)
    objective[deviations] = 1
    integrality = np.zeros(nVariables, dtype=int)
    integrality[assignments] = 1
    result = milp(objective, integrality=integrality, bounds=Bounds(0, np.inf), constraints=[
        LinearConstraint(profileTotals, groupCounts, groupCounts),
        LinearConstraint(splitTotals, splitCounts, splitCounts),
        LinearConstraint(above, -np.inf, targets.ravel()),
        LinearConstraint(below, -np.inf, -targets.ravel()),
    ], options={"mip_rel_gap": 0.0})
    if not result.success:
        raise ValueError(f"Could not assign whole structure groups to exact split sizes {requested}: {result.message}")
    allocation = np.rint(result.x[assignments]).astype(int)
    if not (np.array_equal(allocation.sum(axis=1), groupCounts)
            and np.array_equal(membership.sum(axis=1) @ allocation, splitCounts)):
        raise RuntimeError("Solver returned inconsistent split counts")

    rng = random.Random(seed)
    for profile, counts in zip(profiles, allocation):
        candidates = sorted(byProfile[profile], key=lambda group: min(record["materialId"] for record in group))
        rng.shuffle(candidates)
        offset = 0
        for split, count in zip(requested, counts):
            for group in candidates[offset:offset + count]:
                yield split, group
            offset += count
