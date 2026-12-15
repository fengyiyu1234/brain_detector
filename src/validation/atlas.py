"""Brain regions for the validation samplers, from a Registration_ants run.

Coordinates (all checked against the 10 four-channel TSC samples, 2026-12-14):

  raw tile px (channel's own tile)  --Stage 2.5 shift-->  aligned tile px (stitching frame)
  aligned tile px  --XML placement (stage3_geometry)-->   global px  (Stage 3/4 x, y, z)
  global px  --+ offset_px, x voxel_size_um / label zoom-->  labels_in_sample voxel

The detector works on raw voxels (0.65 x 0.65 x 8 um). The registration *image* is
downsampled 4x in xy only (2.6 x 2.6 x 8 um), but its yaml records the cell voxel
size and an ``offset_px`` in raw px / layers (detector frame -> registration image
frame), and ``labels_in_sample`` has its own isotropic zoom (20 um). So a lookup is
done in micrometres and never assumes a downsampling factor: x, y and z are
converted separately.

Cells: the registration run already assigned every Stage 4 cell to a region
(``cell_registration/<class>/cell_registration.csv``, row order = the run's
``cell_centroids/ob_<class>.csv``); the samplers use that, so they see exactly the
cells the statistics count. Blocks: looked up in ``labels_in_sample``.

A repositioned sample (``sample.reposition_plan``) cannot be looked up from raw
coordinates and is refused.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import struct

import numpy as np
import pandas as pd
import yaml

# Windows drive <-> HPC mount (same table as Registration_ants stats/tsc_ctx/common.py).
DRIVES = {"Y:": "/rsstu/users/a/agrinba/DeepDesign", "X:": "/rsstu/users/t/tekaeser/Chlamydia"}


def to_local(path):
    """X:/... <-> /rsstu/... for the machine this runs on; other paths unchanged."""
    if path is None:
        return None
    s = str(path).replace("\\", "/")
    for drive, root in DRIVES.items():
        if os.name == "nt":
            if s.startswith(root):
                return drive + s[len(root):]
        elif s[:2].upper() == drive:
            return root + s[2:]
    return s


def same_path(a, b) -> bool:
    norm = lambda p: os.path.normcase(os.path.normpath(to_local(p))).rstrip("\\/")
    return norm(a) == norm(b)


def localize_config_paths(config: dict) -> dict:
    """Detector config with every paths.* entry mapped to this machine (in place)."""
    paths = config.get("paths") or {}
    for key, value in list(paths.items()):
        if isinstance(value, str):
            paths[key] = to_local(value)
    return config


# ── NIfTI labels ────────────────────────────────────────────────────────────

_NIFTI_TYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4",
                1024: "i8", 1280: "u8"}


def read_nifti(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(array indexed [x, y, z], voxel size) of a 3D NIfTI-1 file (.nii or .nii.gz).

    Minimal reader (no nibabel in the detector environment). Only what label
    volumes use: one 3D volume, integer or float data, no intensity scaling.
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    for endian in "<>":
        if struct.unpack(endian + "i", raw[:4])[0] == 348:
            break
    else:
        raise ValueError(f"{path}: not a NIfTI-1 file")
    dim = struct.unpack(endian + "8h", raw[40:56])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    vox_offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    slope, inter = struct.unpack(endian + "2f", raw[112:120])
    if dim[0] < 3 or any(d > 1 for d in dim[4:dim[0] + 1]):
        raise ValueError(f"{path}: expected one 3D volume, got dim {dim}")
    if datatype not in _NIFTI_TYPES:
        raise ValueError(f"{path}: unsupported NIfTI datatype {datatype}")
    if slope not in (0.0, 1.0) or inter != 0.0:
        raise ValueError(f"{path}: scaled data (slope {slope}, intercept {inter}) is not a label volume")
    shape = tuple(int(d) for d in dim[1:4])
    data = np.frombuffer(raw, dtype=endian + _NIFTI_TYPES[datatype], count=int(np.prod(shape)),
                         offset=vox_offset).reshape(shape, order="F")
    return data, np.asarray(pixdim[1:4], dtype=float)


# ── Ontology and region selection ───────────────────────────────────────────

class Ontology:
    """CCF structure tree from an Allen-style ontology JSON (msg[0] = root, nested children)."""

    def __init__(self, path: str):
        with open(to_local(path), encoding="utf-8") as f:
            data = json.load(f)
        roots = data.get("msg", data) if isinstance(data, dict) else data
        roots = roots if isinstance(roots, list) else [roots]
        self.children, self.acronym, self.name = {}, {}, {}
        stack = list(roots)
        while stack:
            node = stack.pop()
            sid = int(node["id"])
            self.acronym[sid] = node.get("acronym", "")
            self.name[sid] = node.get("name", "")
            kids = node.get("children") or []
            self.children[sid] = [int(k["id"]) for k in kids]
            stack.extend(kids)
        self.by_acronym = {a.lower(): i for i, a in self.acronym.items() if a}

    def resolve(self, ref) -> int:
        """Structure id from an id (int or digit string) or an acronym."""
        if isinstance(ref, (int, np.integer)) or (isinstance(ref, str) and ref.strip().isdigit()):
            sid = int(ref)
            if sid not in self.children:
                raise KeyError(f"structure id {sid} is not in the ontology")
            return sid
        key = str(ref).strip().lower()
        if key not in self.by_acronym:
            raise KeyError(f"unknown structure acronym {ref!r}")
        return self.by_acronym[key]

    def subtree(self, sid: int) -> set[int]:
        out, stack = set(), [sid]
        while stack:
            s = stack.pop()
            if s not in out:
                out.add(s)
                stack.extend(self.children.get(s, ()))
        return out


class RegionSpec:
    """Union of included subtrees minus excluded subtrees. Empty include = the whole sample."""

    def __init__(self, ontology: Ontology | None, include=(), exclude=()):
        self.include_refs, self.exclude_refs = list(include or ()), list(exclude or ())
        if not self.include_refs:
            if self.exclude_refs:
                raise ValueError("region exclude needs an include")
            self.ids = None
            self.label = "whole sample"
            return
        if ontology is None:
            raise ValueError("an ontology is needed to select regions")
        inc = [ontology.resolve(r) for r in self.include_refs]
        exc = [ontology.resolve(r) for r in self.exclude_refs]
        ids = set().union(*(ontology.subtree(i) for i in inc))
        if exc:
            ids -= set().union(*(ontology.subtree(i) for i in exc))
        if not ids:
            raise ValueError("the region selection is empty")
        self.ids = np.array(sorted(ids), dtype=np.int64)
        self.label = " + ".join(ontology.acronym[i] for i in inc) + (
            " - " + ", ".join(ontology.acronym[i] for i in exc) if exc else "")

    @property
    def whole(self) -> bool:
        return self.ids is None

    def contains(self, region_ids) -> np.ndarray:
        region_ids = np.asarray(region_ids, dtype=np.int64)
        if self.ids is None:
            return np.ones(region_ids.shape, dtype=bool)
        return np.isin(region_ids, self.ids)

    def describe(self) -> dict:
        return dict(label=self.label, include=self.include_refs, exclude=self.exclude_refs)


# ── Registration run ────────────────────────────────────────────────────────

class RegistrationRun:
    """One Registration_ants run directory (the yaml it saved + its outputs)."""

    def __init__(self, run_dir: str, detector_config: dict | None = None):
        self.run_dir = to_local(run_dir)
        found = glob.glob(os.path.join(self.run_dir, "*.yaml"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected one yaml in {self.run_dir}, got {found}")
        self.yaml_path = found[0]
        with open(self.yaml_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        sample = self.cfg.get("sample") or {}
        cells = self.cfg.get("cells") or {}
        if sample.get("reposition_plan"):
            raise ValueError(f"{self.run_dir}: the sample was repositioned before registration; "
                             "raw coordinates cannot be looked up in its labels")
        self.name = sample.get("name") or os.path.basename(os.path.dirname(self.run_dir))
        self.cell_voxel_um = np.asarray(cells["voxel_size_um"], dtype=float)
        self.offset_px = np.asarray(cells.get("offset_px") or [0, 0, 0], dtype=float)
        self.centroids_dir = to_local(cells["cell_centroids_dir"])
        if detector_config is not None:
            self.check_detector(detector_config)
        self._labels = None

    def check_detector(self, config: dict):
        """The run must have registered this detector result, at its voxel size."""
        result_dir = config["paths"]["pATHRESULT"]
        expected = os.path.join(result_dir, "7_colocalization", "cell_centroids")
        if not same_path(self.centroids_dir, expected):
            raise ValueError(f"{self.run_dir} registered cells from {self.centroids_dir}, "
                             f"not from this detector result ({expected})")
        params = config.get("detection_params") or {}
        xy, z = params.get("xy_resolution_um"), params.get("z_resolution_um")
        if xy is not None and z is not None and not np.allclose(self.cell_voxel_um, [xy, xy, z]):
            raise ValueError(f"voxel size differs: registration {self.cell_voxel_um.tolist()} um, "
                             f"detector [{xy}, {xy}, {z}] um")

    def labels_path(self) -> str:
        found = glob.glob(os.path.join(self.run_dir, "*_labels_in_sample.nii*"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected one *_labels_in_sample.nii(.gz) in {self.run_dir}, got {found}")
        return found[0]

    def labels(self) -> tuple[np.ndarray, np.ndarray]:
        if self._labels is None:
            self._labels = read_nifti(self.labels_path())
        return self._labels

    def label_index(self, global_xyz) -> np.ndarray:
        """Label voxel index (float) of detector global coordinates (x px, y px, z layer)."""
        _, zoom = self.labels()
        xyz = np.asarray(global_xyz, dtype=float).reshape(-1, 3)
        return (xyz + self.offset_px) * self.cell_voxel_um / zoom

    def region_at(self, global_xyz) -> np.ndarray:
        """Structure id at detector global coordinates; 0 outside the label volume."""
        data, _ = self.labels()
        idx = np.round(self.label_index(global_xyz)).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(data.shape)), axis=1)
        out = np.zeros(len(idx), dtype=np.int64)
        out[ok] = data[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out

    def cell_regions(self) -> pd.DataFrame:
        """coloc_id -> region_id of every registered Stage 4 cell, as the run assigned it."""
        frames = []
        folders = sorted(glob.glob(os.path.join(self.run_dir, "cell_registration", "*")))
        if not folders:
            raise FileNotFoundError(f"no cell_registration folders in {self.run_dir}")
        for folder in folders:
            name = os.path.basename(folder)
            reg = pd.read_csv(os.path.join(folder, "cell_registration.csv"), header=None,
                              usecols=[0, 1, 2, 9])
            src = pd.read_csv(os.path.join(self.centroids_dir, f"ob_{name}.csv"),
                              usecols=["cx", "cy", "z", "coloc_id"])
            # Row order is the join key; refuse if the detection was re-run after registration.
            if len(reg) != len(src) or not np.allclose(reg[[0, 1, 2]].to_numpy(float),
                                                       src[["cx", "cy", "z"]].to_numpy(float), atol=1e-3):
                raise ValueError(f"{self.run_dir}/{name}: cell_registration does not match "
                                 f"{self.centroids_dir} (detection re-run after registration?)")
            frames.append(pd.DataFrame({"coloc_id": src["coloc_id"].to_numpy(),
                                        "region_id": reg[9].to_numpy(np.int64)}))
        out = pd.concat(frames, ignore_index=True)
        if out["coloc_id"].duplicated().any():
            raise ValueError(f"{self.run_dir}: a cell is registered twice")
        return out

    def describe(self) -> dict:
        return dict(run_dir=self.run_dir, yaml=self.yaml_path, name=self.name,
                    cell_voxel_um=self.cell_voxel_um.tolist(), offset_px=self.offset_px.tolist())


def load_ontology_or_none(path):
    return Ontology(path) if path else None


def region_fraction(run: RegistrationRun, spec: RegionSpec, corners_global, step_um=20.0) -> float:
    """Share of points (one per ~step_um) of an axis-aligned global box inside the region.

    corners_global: (x0, y0, z0, x1, y1, z1) in detector global px / layers, end exclusive.
    """
    if spec.whole:
        return 1.0
    x0, y0, z0, x1, y1, z1 = (float(v) for v in corners_global)
    vx, vy, vz = run.cell_voxel_um

    def axis(lo, hi, um):
        n = max(1, int(np.ceil((hi - lo) * um / step_um)))
        return lo + (np.arange(n) + 0.5) * (hi - lo) / n

    grid = np.stack(np.meshgrid(axis(x0, x1, vx), axis(y0, y1, vy), axis(z0, z1, vz),
                                indexing="ij"), -1).reshape(-1, 3)
    return float(spec.contains(run.region_at(grid)).mean())
