"""Step 2 of the 3D ground-truth workflow: review one sample's blocks in napari.

    python -m src.validation.review_app <session folder> [--blind]

Each cell is one box on its middle layer. In the default "edit" mode the ground
truth starts as the pipeline's Stage 3 tracks and you correct it; with --blind,
blocks not started yet begin empty and the pipeline layer is hidden.

Keys (also listed in the side panel):
  n / g      selected boxes -> neuron / glia (nothing selected: class for new boxes)
  u          toggle "uncertain" (excluded from scoring) on selected boxes
  c          copy the pipeline box under the mouse into the ground truth
  v          show / hide the pipeline layer
  , / .      previous / next block
  r          (napari) draw a rectangle on the current layer = add a missed cell
  Delete     (napari) delete selected boxes = false detection

Move or resize a box instead of deleting and redrawing it: a kept box stays linked to
its track. Annotations are saved after every change.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import napari
from qtpy.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
                            QVBoxLayout, QWidget)

from src.validation.common import (block_dir, gt_from_predictions, inside, load_block_meta,
                                   load_gt, load_pred_tracks, load_review, load_session, now_iso,
                                   save_gt, save_review)

COLORS = {"neuron": (0.2, 0.8, 1.0, 1.0), "glia": (1.0, 0.6, 0.1, 1.0), "uncertain": (1.0, 0.2, 1.0, 1.0)}
STATUS_MARK = {"reviewed": "[done]", "in_progress": "[....]", "todo": "[    ]"}
HELP = ("n / g : selected -> neuron / glia\n"
        "        (none selected: class of new boxes)\n"
        "u : toggle uncertain (not scored)\n"
        "c : copy pipeline box under mouse\n"
        "v : show / hide pipeline boxes\n"
        ", / . : previous / next block\n"
        "r : draw box (missed cell)\n"
        "Delete : remove selected (false detection)\n"
        "Move/resize boxes; do not delete and redraw.\n"
        "Yellow square = scoring box: cells whose centre\n"
        "is inside it (and inside its depth) are scored.")


def rectangle(z, x1, y1, x2, y2) -> np.ndarray:
    return np.array([[z, y1, x1], [z, y1, x2], [z, y2, x2], [z, y2, x1]], dtype=float)


def cell_color(cell) -> tuple:
    return COLORS["uncertain"] if cell["uncertain"] else COLORS[cell["class"]]


class ReviewApp:
    def __init__(self, session_dir: str, blind: bool):
        self.session_dir = session_dir
        self.session = load_session(session_dir)
        self.blind = blind
        self.block_ids = [b["block_id"] for b in self.session["blocks"]]
        if not self.block_ids:
            raise SystemExit("Session has no blocks")
        self.default_class = "neuron"
        self.cells: list[dict] = []
        self.next_id = 0
        self._syncing = False
        self.gt_layer = self.pred_layer = None
        self.viewer = napari.Viewer(title=f"3D ground truth - {self.session.get('sample', '')}")
        self._build_panel()
        self._bind_keys(self.viewer)
        self.viewer.dims.events.current_step.connect(lambda event: self._update_overlay())
        start = next((i for i, b in enumerate(self.block_ids)
                      if load_review(session_dir, b).get("status") != "reviewed"), 0)
        self.index = -1
        self.load_block(start)

    # ── Panel ───────────────────────────────────────────────────────────────
    def _build_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.block_list = QListWidget()
        self.block_list.currentRowChanged.connect(
            lambda row: self.load_block(row) if row >= 0 and row != self.index else None)
        layout.addWidget(self.block_list)
        row = QHBoxLayout()
        for text, slot in (("< Prev", lambda: self.step(-1)), ("Next >", lambda: self.step(1))):
            button = QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        self.reviewed_button = QPushButton()
        self.reviewed_button.clicked.connect(self.toggle_reviewed)
        layout.addWidget(self.reviewed_button)
        reset = QPushButton("Reset this block")
        reset.clicked.connect(self.reset_block)
        layout.addWidget(reset)
        self.default_label = QLabel()
        layout.addWidget(self.default_label)
        help_label = QLabel(HELP)
        help_label.setStyleSheet("font-family: monospace;")
        layout.addWidget(help_label)
        layout.addStretch()
        self.viewer.window.add_dock_widget(panel, name="Ground truth", area="right")

    def _refresh_panel(self):
        self.block_list.blockSignals(True)
        self.block_list.clear()
        for block_id in self.block_ids:
            status = load_review(self.session_dir, block_id).get("status", "todo")
            self.block_list.addItem(f"{STATUS_MARK.get(status, status)} {block_id}")
        self.block_list.setCurrentRow(self.index)
        self.block_list.blockSignals(False)
        meta, review = self.meta, self.review
        inner = meta["inner"]
        scored_gt = sum(1 for c in self.cells if inside(c, inner) and not c["uncertain"])
        scored_pred = sum(1 for t in self.tracks if inside(t, inner))
        self.info.setText(
            f"<b>{self.session.get('sample', '')}</b> - block {self.index + 1}/{len(self.block_ids)}<br>"
            f"{meta['block_id']}<br>channel {meta['channel']}, tile {meta['tile']}, "
            f"stratum {meta.get('stratum')}<br>mode <b>{review.get('mode')}</b>, "
            f"status <b>{review.get('status')}</b><br>"
            f"in scoring box: {scored_gt} GT cells, {scored_pred} pipeline tracks")
        self.reviewed_button.setText("Mark NOT reviewed" if review.get("status") == "reviewed"
                                     else "Mark reviewed and go to next")
        self.default_label.setText(f"New boxes: <b>{self.default_class}</b>")

    def _update_overlay(self):
        if self.gt_layer is None:
            return
        z = int(self.viewer.dims.current_step[0])
        inner = self.meta["inner"]
        where = "inside" if inner["z0"] <= z < inner["z1"] else "OUTSIDE"
        try:
            self.viewer.text_overlay.visible = True
            self.viewer.text_overlay.text = (f"layer {z}: {where} scoring depth "
                                             f"({inner['z0']}-{inner['z1'] - 1})")
        except AttributeError:
            pass

    # ── Blocks ──────────────────────────────────────────────────────────────
    def load_block(self, index: int):
        if self.gt_layer is not None:
            self.sync_from_layer()
        self.index = index
        block_id = self.block_ids[index]
        self.meta = load_block_meta(self.session_dir, block_id)
        self.tracks = load_pred_tracks(self.session_dir, block_id)
        cells = load_gt(self.session_dir, block_id)
        self.review = load_review(self.session_dir, block_id)
        if cells is None:
            mode = "blind" if self.blind else "edit"
            cells = [] if mode == "blind" else gt_from_predictions(self.tracks)
            self.review = dict(status="in_progress", mode=mode, started=now_iso())
            save_gt(self.session_dir, block_id, cells)
            save_review(self.session_dir, block_id, self.review)
        elif self.blind and self.review.get("mode") != "blind":
            print(f"[review] {block_id} was started in {self.review.get('mode')} mode; keeping it")
        self.cells = cells
        self.next_id = len(cells) + 1
        self._build_layers()
        self._refresh_panel()

    def _build_layers(self):
        self.gt_layer = self.pred_layer = None
        self.viewer.layers.clear()
        folder = block_dir(self.session_dir, self.meta["block_id"])
        image = tifffile.imread(os.path.join(folder, "image.tif"))
        low, high = np.percentile(image, [1, 99.8])
        self.viewer.add_image(image, name=self.meta["channel"], colormap="gray",
                              contrast_limits=(float(low), float(max(high, low + 1))))
        second = os.path.join(folder, "image2.tif")
        if os.path.isfile(second):
            image2 = tifffile.imread(second)
            low2, high2 = np.percentile(image2, [1, 99.8])
            self.viewer.add_image(image2, name=f"{self.meta.get('second_exposure')} (2nd exposure)",
                                  colormap="gray", visible=False,
                                  contrast_limits=(float(low2), float(max(high2, low2 + 1))))
        inner = self.meta["inner"]
        box = self.viewer.add_shapes([np.array([[inner["y0"], inner["x0"]], [inner["y1"], inner["x1"]]])],
                                     shape_type="rectangle", edge_color="yellow", face_color="transparent",
                                     edge_width=1, name="scoring box")
        box.editable = False

        pred = self.viewer.add_shapes(
            [rectangle(t["z"], t["x1"], t["y1"], t["x2"], t["y2"]) for t in self.tracks] or None,
            ndim=3, shape_type="rectangle", face_color="transparent", edge_width=1, opacity=0.7,
            edge_color=[COLORS[t["class"]] for t in self.tracks] or "white",
            name="pipeline (read-only)", visible=False)
        pred.editable = False
        self.pred_layer = pred

        self._syncing = True
        gt = self.viewer.add_shapes(
            [self._cell_rectangle(c) for c in self.cells] or None, ndim=3, shape_type="rectangle",
            face_color="transparent", edge_width=2, name="ground truth",
            edge_color=[cell_color(c) for c in self.cells] or "white",
            features=self._features(), text={"string": "{label}", "size": 9, "color": "white",
                                             "anchor": "upper_left"})
        self._syncing = False
        self.gt_layer = gt
        gt.events.data.connect(self._on_data)
        self._bind_keys(gt)
        self.viewer.layers.selection.active = gt
        self.viewer.dims.set_current_step(0, (inner["z0"] + inner["z1"]) // 2)
        self.viewer.reset_view()
        self._update_overlay()

    def _cell_rectangle(self, cell):
        return rectangle(cell["z"], cell["x1"], cell["y1"], cell["x2"], cell["y2"])

    def _features(self) -> pd.DataFrame:
        return pd.DataFrame({
            "cell_id": [c["cell_id"] for c in self.cells],
            "label": [c["class"][0].upper() + ("?" if c["uncertain"] else "") for c in self.cells],
        }, dtype=object)

    # ── Layer <-> cells ─────────────────────────────────────────────────────
    def _on_data(self, event):
        action = str(getattr(event, "action", ""))
        if self._syncing or action.endswith("ing"):   # skip "adding", "changing", ...
            return
        self.sync_from_layer()

    def sync_from_layer(self):
        """Rebuild the cell list from the GT layer (rows keep their cell_id; new rows get one)."""
        layer = self.gt_layer
        if layer is None or self._syncing:
            return
        old = {c["cell_id"]: c for c in self.cells}
        ids = list(layer.features["cell_id"]) if "cell_id" in layer.features else []
        cells, used = [], set()
        for row, vertices in enumerate(layer.data):
            cell_id = ids[row] if row < len(ids) else None
            if isinstance(cell_id, str) and cell_id in old and cell_id not in used:
                cell = dict(old[cell_id])
            else:   # a newly drawn box (napari may copy the selected row's features into it)
                cell_id = f"a{self.next_id}"
                self.next_id += 1
                cell = {"cell_id": cell_id, "class": self.default_class, "origin": "added",
                        "source_track_id": "", "uncertain": False}
            used.add(cell_id)
            vertices = np.asarray(vertices)
            cell.update(z=int(round(float(vertices[:, 0].mean()))),
                        y1=float(vertices[:, 1].min()), y2=float(vertices[:, 1].max()),
                        x1=float(vertices[:, 2].min()), x2=float(vertices[:, 2].max()))
            cells.append(cell)
        self.cells = cells
        self._restyle()
        self._save()

    def _restyle(self, rebuild=False):
        layer = self.gt_layer
        self._syncing = True
        try:
            selected = set(layer.selected_data)
            if rebuild:
                layer.selected_data = set()
                layer.data = [self._cell_rectangle(c) for c in self.cells]
                layer.selected_data = {i for i in selected if i < len(self.cells)}
            layer.features = self._features()
            if self.cells:
                layer.edge_color = np.array([cell_color(c) for c in self.cells])
            refresh_text = getattr(layer, "refresh_text", None)
            if refresh_text:
                refresh_text()
            layer.refresh()
        finally:
            self._syncing = False

    def _save(self):
        block_id = self.block_ids[self.index]
        save_gt(self.session_dir, block_id, self.cells)
        self.review["updated"] = now_iso()
        self.review["n_cells"] = len(self.cells)
        save_review(self.session_dir, block_id, self.review)
        try:
            self._refresh_panel()
        except RuntimeError:   # panel already closed (final save on exit)
            pass

    # ── Actions ─────────────────────────────────────────────────────────────
    def _selected(self) -> list[int]:
        return sorted(i for i in self.gt_layer.selected_data if i < len(self.cells))

    def set_class(self, name: str):
        self.sync_from_layer()
        rows = self._selected()
        if not rows:
            self.default_class = name
        for i in rows:
            self.cells[i]["class"] = name
        self._restyle()
        self._save()

    def toggle_uncertain(self):
        self.sync_from_layer()
        for i in self._selected():
            self.cells[i]["uncertain"] = not self.cells[i]["uncertain"]
        self._restyle()
        self._save()

    def copy_prediction(self):
        self.sync_from_layer()
        _, y, x = (float(v) for v in self.viewer.cursor.position[-3:])
        z = int(self.viewer.dims.current_step[0])
        hits = [t for t in self.tracks if t["z"] == z and t["x1"] <= x <= t["x2"] and t["y1"] <= y <= t["y2"]]
        if not hits:
            self.viewer.status = "No pipeline box under the mouse on this layer"
            return
        track = min(hits, key=lambda t: (t["x2"] - t["x1"]) * (t["y2"] - t["y1"]))
        if any(c.get("source_track_id") == track["track_id"] for c in self.cells):
            self.viewer.status = "That pipeline box is already in the ground truth"
            return
        cell = gt_from_predictions([track])[0]
        cell["cell_id"] = f"a{self.next_id}"
        self.next_id += 1
        self.cells.append(cell)
        self._restyle(rebuild=True)
        self._save()

    def toggle_predictions(self):
        if self.pred_layer is not None:
            self.pred_layer.visible = not self.pred_layer.visible

    def step(self, delta: int):
        index = self.index + delta
        if 0 <= index < len(self.block_ids):
            self.load_block(index)

    def toggle_reviewed(self):
        self.sync_from_layer()
        if self.review.get("status") == "reviewed":
            self.review["status"] = "in_progress"
            self._save()
            return
        self.review["status"] = "reviewed"
        self.review["reviewed"] = now_iso()
        self._save()
        self.step(1)

    def reset_block(self):
        mode = self.review.get("mode", "edit")
        text = ("Replace this block's ground truth with the pipeline boxes?" if mode == "edit"
                else "Delete all ground-truth boxes of this block?")
        if QMessageBox.question(None, "Reset block", text) != QMessageBox.Yes:
            return
        self.cells = gt_from_predictions(self.tracks) if mode == "edit" else []
        self.review["status"] = "in_progress"
        self._restyle(rebuild=True)
        self._save()

    def _bind_keys(self, target):
        bindings = {"n": lambda: self.set_class("neuron"), "g": lambda: self.set_class("glia"),
                    "u": self.toggle_uncertain, "c": self.copy_prediction, "v": self.toggle_predictions,
                    ",": lambda: self.step(-1), ".": lambda: self.step(1)}
        for key, action in bindings.items():
            target.bind_key(key, lambda _target, action=action: action(), overwrite=True)

    def close(self):
        if self.gt_layer is not None:
            self.sync_from_layer()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", help="Session folder written by src.validation.sample_blocks")
    parser.add_argument("--blind", action="store_true",
                        help="Blocks not started yet begin empty (draw every cell yourself)")
    args = parser.parse_args(argv)
    app = ReviewApp(args.session, args.blind)
    napari.run()
    app.close()


if __name__ == "__main__":
    main()
