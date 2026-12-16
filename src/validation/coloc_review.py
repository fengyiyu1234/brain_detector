"""Step 2 of the colocalization review: judge one cell at a time in napari.

    python -m src.validation.coloc_review <session folder>
    python -m src.validation.coloc_review <session folder> --unsure-morphology

--unsure-morphology opens only the cells whose saved answer has morphology "?" (the
list is fixed at start, so a cell changed to glia / neuron stays until you close).

The cell is the white box (one per soma channel) in the middle of the crop; scroll
through the layers with the slider. Channels: RFP red, GFP green (second exposure
GFP2, for saturated cells), Sox9 cyan, Olig2 magenta; only GFP is shown when a
cell opens (VISIBLE_ON_OPEN), the others are switched on with 1-5 (1 = GFP2, 2 = GFP). Contrast is fixed per sample
and channel; change it in the layer controls if needed.

Answer what you see, not what the cell should be:
  cell        one cell / not a cell / 2+ cells / unclear
  each marker +  -  ?      (a nucleus of that marker inside this cell's soma)
  morphology  glia / neuron / ?   (asked only when every marker is negative)

The pipeline's answer is hidden. "Show pipeline" works once your answer is complete.
The scored ("blind") answer is the one last saved with Enter (or Show pipeline): saving
a cell again replaces it. The answer as it stood when the pipeline was first shown is
kept as "pre_reveal", to count changes made after seeing it. The sample and group are
never shown.

Keys:
  1 2 3 4 5  show / hide image layers: GFP2 GFP RFP Sox9 Olig2
  q w e r    cell: one / not a cell / 2+ cells / unclear
  a s d      first marker  + - ?       z x c   second marker + - ?
  0 - =      morphology glia / neuron / ?
  Enter      save and go to the next cell    , .   previous / next cell
  Left Right z layer (napari's own keys)
  b          show / hide the cell box        h     show the pipeline answer
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.validation.coloc_common import (CELL_LABELS, CELL_STATES, MARK_STATES, MORPH_STATES,
                                         answer_complete, empty_answer, load_answer, needs_morphology,
                                         now_iso, read_json, save_answer)

MARK_KEYS = (("a", "s", "d"), ("z", "x", "c"))
MORPH_KEYS = ("0", "-", "=")
CELL_KEYS = ("q", "w", "e", "r")
LAYER_KEYS = ("2", "1", "3", "4", "5")   # in load order: GFP GFP2 RFP Sox9 Olig2
LOAD_HIDDEN_CHANNELS = True    # False: skip channels hidden by default (GFP2, the second exposure)
VISIBLE_ON_OPEN = ("GFP",)      # image layers shown when a cell opens; the rest start hidden
VIEW_FILL = 0.5   # crop width as a share of the canvas when a cell opens (0.5 = a quarter of the area)


def morphology_unsure(record) -> bool:
    """Saved (scored) answer, or the current one if never saved, has morphology '?'."""
    if not record:
        return False
    answer = record.get("blind") or record.get("answer") or {}
    return answer.get("morphology") == "?"


def rectangle(z, x1, y1, x2, y2) -> np.ndarray:
    return np.array([[z, y1, x1], [z, y1, x2], [z, y2, x2], [z, y2, x1]], dtype=float)


def box_shapes(boxes, n_layers):
    """One rectangle per layer of each box's z range (clipped to the crop)."""
    shapes, labels = [], []
    for b in boxes:
        for z in range(max(0, b["z_min"]), min(n_layers - 1, b["z_max"]) + 1):
            shapes.append(rectangle(z, b["x1"], b["y1"], b["x2"], b["y2"]))
            labels.append(b["channel"])
    return shapes, labels


class Record:
    """One item's answer file: current answer, scored (blind) answer, timing."""

    def __init__(self, session_dir, item_id, tf_channels, soma_channels, label_color):
        self.session_dir, self.item_id = session_dir, item_id
        data = load_answer(session_dir, item_id)
        if data is None:
            data = dict(item_id=item_id, status="todo", answer=empty_answer(tf_channels, label_color, soma_channels),
                        blind=None, revealed=False, seconds=0.0, started=None, updated=None)
        self.data = data

    @property
    def answer(self):
        return self.data["answer"]

    def complete(self):
        return answer_complete(self.answer)

    def freeze(self):
        """Make the current answer the scored one (replaces an earlier save)."""
        if self.complete():
            self.data["blind"] = copy.deepcopy(self.answer)
            self.data["blind_at"] = now_iso()

    def save(self, seconds=0.0):
        self.data["seconds"] = float(self.data.get("seconds") or 0) + float(seconds)
        self.data["started"] = self.data.get("started") or now_iso()
        self.data["updated"] = now_iso()
        if self.data["status"] == "todo":
            self.data["status"] = "in_progress"
        save_answer(self.session_dir, self.item_id, self.data)


class ColocReviewApp:
    def __init__(self, session_dir: str, viewer=None, unsure_morphology: bool = False):
        import napari
        self.session_dir = session_dir
        self.session = read_json(os.path.join(session_dir, "session.json"))
        if not self.session or not self.session.get("items"):
            raise SystemExit(f"{session_dir} has no session.json with items")
        self.items = self.session["items"]
        self.filter_label = ""
        if unsure_morphology:
            self.items = [it for it in self.items if morphology_unsure(load_answer(session_dir, it["item_id"]))]
            if not self.items:
                raise SystemExit("No saved cell has morphology '?'")
            self.filter_label = "only cells with morphology ?"
        self.tf = list(self.session["tf_channels"])
        self.soma = list(self.session["soma_channels"])
        self.channels = [ch for ch in self.session["channels"] if LOAD_HIDDEN_CHANNELS or ch.get("visible", True)]
        self.label_color = bool(self.session.get("options", {}).get("label_color"))
        self.viewer = viewer or napari.Viewer(title="Colocalization review")
        self.index, self.record, self._t0 = -1, None, None
        self.box_layer = self.pipe_layer = None
        self._build_panel()
        self._bind_keys()
        start = next((i for i, it in enumerate(self.items)
                      if (load_answer(session_dir, it["item_id"]) or {}).get("status") != "done"), 0)
        self.load(start)

    # ── Panel ───────────────────────────────────────────────────────────────
    def _group(self, layout, title, options, labels, callback):
        from qtpy.QtWidgets import QButtonGroup, QGroupBox, QHBoxLayout, QRadioButton
        box = QGroupBox(title)
        row = QHBoxLayout(box)
        group = QButtonGroup(box)
        buttons = {}
        for value, label in zip(options, labels):
            b = QRadioButton(label)
            group.addButton(b)
            row.addWidget(b)
            b.toggled.connect(lambda on, v=value: on and callback(v))
            buttons[value] = b
        layout.addWidget(box)
        return box, group, buttons

    def _build_panel(self):
        from qtpy.QtWidgets import QLabel, QLineEdit, QPushButton, QHBoxLayout, QVBoxLayout, QWidget
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.widgets = {}
        self.widgets["cell"] = self._group(layout, "Cell (q w e r)", CELL_STATES,
                                           [CELL_LABELS[s] for s in CELL_STATES],
                                           lambda v: self.set_value(("cell",), v))
        for k, ch in enumerate(self.tf):
            keys = " ".join(MARK_KEYS[k]) if k < len(MARK_KEYS) else ""
            self.widgets[("markers", ch)] = self._group(layout, f"{ch} ({keys})", MARK_STATES, MARK_STATES,
                                                        lambda v, ch=ch: self.set_value(("markers", ch), v))
        self.widgets["morphology"] = self._group(layout, "Morphology, all markers negative (0 - =)",
                                                 MORPH_STATES, ["glia-like", "neuron-like", "?"],
                                                 lambda v: self.set_value(("morphology",), v))
        if self.label_color:
            for ch in self.soma:
                self.widgets[("colors", ch)] = self._group(layout, f"{ch} in this cell", MARK_STATES, MARK_STATES,
                                                           lambda v, ch=ch: self.set_value(("colors", ch), v))
        self.note = QLineEdit()
        self.note.setPlaceholderText("note (optional)")
        self.note.editingFinished.connect(self._note_changed)
        layout.addWidget(self.note)
        self.save_button = QPushButton("Save and next (Enter)")
        self.save_button.clicked.connect(self.save_and_next)
        layout.addWidget(self.save_button)
        row = QHBoxLayout()
        for text, slot in (("< Prev (,)", lambda: self.step(-1)), ("Next > (.)", lambda: self.step(1)),
                           ("First unanswered", self.first_open)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        layout.addLayout(row)
        self.reveal_button = QPushButton("Show pipeline (h)")
        self.reveal_button.clicked.connect(self.reveal)
        layout.addWidget(self.reveal_button)
        self.pipeline_label = QLabel()
        self.pipeline_label.setWordWrap(True)
        layout.addWidget(self.pipeline_label)
        help_label = QLabel(__doc__.split("Keys:")[1].strip())
        help_label.setStyleSheet("font-family: monospace;")
        layout.addWidget(help_label)
        layout.addStretch()
        self.viewer.window.add_dock_widget(panel, name="Colocalization", area="right")

    def _bind_keys(self):
        bindings = {"Enter": self.save_and_next, ",": lambda: self.step(-1), ".": lambda: self.step(1),
                    "b": self.toggle_boxes, "h": self.reveal}
        for ch, key in zip(self.channels, LAYER_KEYS):
            bindings[key] = lambda name=ch["id"]: self.toggle_layer(name)
        for value, key in zip(CELL_STATES, CELL_KEYS):
            bindings[key] = lambda v=value: self.set_value(("cell",), v)
        for k, ch in enumerate(self.tf[:len(MARK_KEYS)]):
            for value, key in zip(MARK_STATES, MARK_KEYS[k]):
                bindings[key] = lambda ch=ch, v=value: self.set_value(("markers", ch), v)
        for value, key in zip(MORPH_STATES, MORPH_KEYS):
            bindings[key] = lambda v=value: self.set_value(("morphology",), v)
        self._bindings = bindings
        for key, action in bindings.items():
            self.viewer.bind_key(key, lambda _viewer, action=action: action(), overwrite=True)

    def _bind_layer(self, layer):
        """The active layer's keys win over the viewer's (napari binds e.g. O on image
        layers, letters on shapes layers), so every layer gets the review keys too."""
        for key, action in self._bindings.items():
            layer.bind_key(key, lambda _layer, action=action: action(), overwrite=True)

    # ── Items ───────────────────────────────────────────────────────────────
    def _elapsed(self):
        if self._t0 is None:
            return 0.0
        now = time.monotonic()
        seconds, self._t0 = now - self._t0, now
        return min(seconds, 300.0)   # an idle screen does not count past 5 min

    def load(self, index: int):
        if self.record is not None:
            self.record.save(self._elapsed())
        self.index = index
        item = self.items[index]
        self.folder = os.path.join(self.session_dir, item["folder"])
        self.meta = read_json(os.path.join(self.folder, "meta.json"))
        self.record = Record(self.session_dir, item["item_id"], self.tf, self.soma, self.label_color)
        self._build_layers()
        self._sync_widgets()
        self._t0 = time.monotonic()

    def _build_layers(self):
        self.viewer.layers.clear()
        self.pipe_layer = None
        contrast = self.meta.get("contrast", {})
        for ch in self.channels:
            path = os.path.join(self.folder, f"image_{ch['id']}.tif")
            if not os.path.isfile(path):
                continue
            image = tifffile.imread(path)
            limits = contrast.get(ch["id"]) or [float(image.min()), float(max(image.max(), image.min() + 1))]
            self.viewer.add_image(image, name=ch["id"], colormap=ch["color"], blending="additive",
                                  contrast_limits=limits, visible=ch["id"] in VISIBLE_ON_OPEN)
        n_layers = self.meta["shape"][0]
        shapes, _ = box_shapes(self.meta["soma_boxes"], n_layers)
        self.box_layer = self.viewer.add_shapes(shapes or None, ndim=3, shape_type="rectangle",
                                                edge_color="white", face_color="transparent",
                                                edge_width=1, name="cell box")
        self.box_layer.editable = False
        for layer in self.viewer.layers:
            self._bind_layer(layer)
        self.viewer.layers.selection.active = self.viewer.layers[0]
        lo, hi = self.meta["soma_z"]
        self.viewer.dims.set_current_step(0, (lo + hi) // 2)
        self.viewer.reset_view()
        self.viewer.camera.zoom *= VIEW_FILL
        if self.record.data.get("revealed"):
            self._show_pipeline()

    def _sync_widgets(self):
        a = self.record.answer
        values = {"cell": a.get("cell"), "morphology": a.get("morphology")}
        for ch in self.tf:
            values[("markers", ch)] = a["markers"].get(ch)
        for ch in (a.get("colors") or {}):
            values[("colors", ch)] = a["colors"].get(ch)
        for key, (box, group, buttons) in self.widgets.items():
            group.setExclusive(False)
            for value, b in buttons.items():
                b.blockSignals(True)
                b.setChecked(values.get(key) == value)
                b.blockSignals(False)
            group.setExclusive(True)
        self.widgets["morphology"][0].setEnabled(needs_morphology(a) or a.get("morphology") is not None)
        self.note.setText(a.get("note", ""))
        self._refresh_info()

    def _refresh_info(self):
        done = sum(1 for it in self.items
                   if (load_answer(self.session_dir, it["item_id"]) or {}).get("status") == "done")
        d = self.record.data
        state = d["status"] + (", pipeline shown" if d.get("revealed") else "")
        prefix = f"<i>{self.filter_label}</i><br>" if self.filter_label else ""
        self.info.setText(f"{prefix}<b>cell {self.index + 1} / {len(self.items)}</b> ({self.items[self.index]['item_id']})"
                          f"<br>{done} done<br>this cell: {state}")
        complete = self.record.complete()
        self.save_button.setEnabled(complete)
        self.reveal_button.setEnabled(complete and not d.get("revealed"))
        if not d.get("revealed"):
            self.pipeline_label.setText("")

    # ── Actions ─────────────────────────────────────────────────────────────
    def set_value(self, path, value):
        a = self.record.answer
        if path[0] in ("markers", "colors"):
            a[path[0]][path[1]] = value
        else:
            a[path[0]] = value
        if path[0] == "markers" and not needs_morphology(a):
            a["morphology"] = None
        self.record.save(self._elapsed())
        self._sync_widgets()

    def _note_changed(self):
        self.record.answer["note"] = self.note.text()
        self.record.save(self._elapsed())

    def save_and_next(self):
        if not self.record.complete():
            self.viewer.status = "Answer is not complete"
            return
        self.record.freeze()
        self.record.data["status"] = "done"
        self.record.save(self._elapsed())
        if self.index + 1 < len(self.items):
            self.load(self.index + 1)
        else:
            self._sync_widgets()
            self.viewer.status = "Last cell"

    def step(self, delta):
        index = self.index + delta
        if 0 <= index < len(self.items):
            self.load(index)

    def first_open(self):
        for i, it in enumerate(self.items):
            if (load_answer(self.session_dir, it["item_id"]) or {}).get("status") != "done":
                self.load(i)
                return
        self.viewer.status = "Every cell is done"

    def toggle_layer(self, name):
        if name in self.viewer.layers:
            layer = self.viewer.layers[name]
            layer.visible = not layer.visible

    def toggle_boxes(self):
        if self.box_layer is not None:
            self.box_layer.visible = not self.box_layer.visible

    def reveal(self):
        if not self.record.complete():
            self.viewer.status = "Finish your answer before showing the pipeline's"
            return
        self.record.freeze()
        if not self.record.data.get("revealed"):
            self.record.data["pre_reveal"] = copy.deepcopy(self.record.answer)
            self.record.data["revealed"] = True
            self.record.data["revealed_at"] = now_iso()
            self.record.save(self._elapsed())
        self._show_pipeline()
        self._refresh_info()

    def _show_pipeline(self):
        pipe = read_json(os.path.join(self.folder, "pipeline.json")) or {}
        if self.pipe_layer is None:
            shapes, _ = box_shapes(pipe.get("tf_boxes", []), self.meta["shape"][0])
            self.pipe_layer = self.viewer.add_shapes(shapes or None, ndim=3, shape_type="rectangle",
                                                     edge_color="yellow", face_color="transparent",
                                                     edge_width=1, name="pipeline nuclei")
            self.pipe_layer.editable = False
            self._bind_layer(self.pipe_layer)
            self.viewer.layers.selection.active = self.viewer.layers[0]
        self.pipeline_label.setText(f"<b>Pipeline:</b> {pipe.get('cell_class', '?')}<br>"
                                    "yellow = nuclei the pipeline assigned to this cell")

    def close(self):
        if self.record is not None:
            self.record.save(self._elapsed())


def main(argv=None):
    import napari
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", help="Session folder written by src.validation.sample_coloc")
    parser.add_argument("--unsure-morphology", action="store_true",
                        help="Open only the cells whose saved answer has morphology '?'")
    args = parser.parse_args(argv)
    app = ColocReviewApp(args.session, unsure_morphology=args.unsure_morphology)
    napari.run()
    app.close()


if __name__ == "__main__":
    main()
