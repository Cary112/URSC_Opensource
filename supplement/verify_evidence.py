"""Verify the supplementary archive and reproduce selected headline counts."""

import hashlib
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count_lift(rows, arm):
    return sum(
        bool(row["arms"][arm]["execution"] and row["arms"][arm]["execution"]["target_only_lift_hold"])
        for row in rows
    )


def verify(archive_path):
    with ZipFile(archive_path) as archive:
        def load(name):
            return json.loads(archive.read(name))

        manifest = load("manifest.json")
        names = archive.namelist()
        require(len(names) == len(manifest) + 1, "Missing or duplicate archive entries")
        require(set(names) == {*manifest, "manifest.json"}, "Unexpected archive entries")
        for name, row in manifest.items():
            data = archive.read(name)
            require(len(data) == row["bytes"], f"Incorrect byte count: {name}")
            require(hashlib.sha256(data).hexdigest() == row["sha256"], f"Bad SHA-256: {name}")

        diagnostics = load("evidence/baseline/testB300_review_diagnostics.json")
        for backend, counts in {"fgc": (35, 45, 93, 45), "ovgnet": (45, 53, 80, 36)}.items():
            rows = [row for row in diagnostics["per_sample"] if row["backend"] == backend]
            require(len(rows) == len({row["id"] for row in rows}) == 300, f"Bad {backend} cohort")
            actual = tuple(sum(row[field] for row in rows)
                           for field in ("baseHit", "rescueHit", "finalHit", "finalEmpty"))
            require(actual == counts, f"Unexpected {backend} baseline/retry/ranking/empty counts")
            print(f"{backend}: baseline/retry/ranking = {actual[:3]}, final empty = {actual[3]}")

        directional = load("evidence/extension/directional_pixel_match.json")["heldout"]
        rows = directional["rows"]
        usable = [row for row in rows if row["shares_depth_spatial"] is not None]
        require(len(rows) == 783 and len(usable) == 777, "Unexpected directional cohort")
        depth, spatial = tuple(statistics.mean(row["shares_depth_spatial"][column] for row in usable)
                               for column in (0, 1))
        require(math.isclose(spatial - depth, directional["difference"]["delta"], abs_tol=1e-12),
                "Directional target purity disagrees with the paired table")
        print(f"Matched directional target purity: {100 * (spatial - depth):+.2f} pp ({len(usable)} images)")

        gx = load("evidence/baseline/GraspGenX_testB300.json")["rows"]
        counts = tuple(sum(row[arm]["hit_2d"] for row in gx) for arm in ("nominal", "final"))
        require(len(gx) == 300 and counts == (18, 59), "Unexpected GraspGenX result")
        print(f"GraspGenX: {counts[0]}/300 -> {counts[1]}/300")

        for backend, counts in {"fgc": (25, 26), "ovgnet": (40, 38)}.items():
            rows = load(f"evidence/extension/physical_{backend}.json")["rows"]
            actual = tuple(count_lift(rows, arm) for arm in ("spatial", "depth_only"))
            require(len(rows) == 48 and actual == counts, f"Unexpected {backend} simulated lift counts")
            print(f"{backend}: directional/depth-only lift and hold = {actual}/48")
        print(f"Verified SHA-256 for {len(manifest)} archive entries")


if __name__ == "__main__":
    verify(Path(__file__).with_name("evidence.zip"))
