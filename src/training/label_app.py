"""Label UI for training images: check the automatic boxes, fix the wrong ones, press Enter.

  python -m src.training.label_app Y:/Fengyi/MADM_training/label_sessions/T_x1.5

Opens the images that need a person (queues review, then audit) at the first unanswered one.

Boxes     green = sure, red = uncertain automatic box, orange = the hard example the image was
          cut for, magenta = possible missed cell; solid line = neuron, dashed line = glia
Green, red and orange boxes are saved as they are unless changed, magenta ones only once accepted. Delete what is wrong, add what
is missing (an unlabelled cell is trained as background). Changing or confirming a box makes
it green.
Answers go to <session>/labels, one file per image. Keys and mouse: see HELP.
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np

from src.training.label_editor import MIN_SIDE, Editor, handle_segments, line_segments
from src.training.label_session import (
    GLIA, NEURON, label_path, load_items, make_box, pre_path, read_image, read_json, same_boxes,
    to_8bit, write_json)

SURE, UNSURE = (0.1, 1.0, 0.2, 1.0), (1.0, 0.15, 0.15, 1.0)
MISSED, DRAWING = (1.0, 0.25, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0)
MISSED_FLAG = "missed?"   # boxes with this flag are proposals, not labels
TARGET_FLAG, TARGET = "hard example", (1.0, 0.6, 0.0, 1.0)   # the cell a hard-example image was cut for
LINE_WIDTH = 1.6
HELP = """green = sure    red = not sure
orange = the hard example
magenta = maybe missed, saved
          only if accepted
solid = neuron  dashed = glia
Unchanged boxes are saved as shown.

Add     1 / 2, then drag or click
Select  click a box
Resize  drag a corner or side
Move    drag the selected box
Q / W   box under the mouse (else
        the selected one): neuron /
        glia; empty place: add one
E, D, Delete  delete the box
Left / Right  layer down / up
Z  back to the labelled layer
,  .  previous / next image
J  first unanswered
[ ]  darker / brighter
T  auto contrast on every image
Esc  stop adding"""


def is_missed(box: dict) -> bool:
    return box["flag"].startswith(MISSED_FLAG)


def color_of(box: dict):
    if is_missed(box):
        return MISSED
    return TARGET if box["flag"].startswith(TARGET_FLAG) else UNSURE if box["flag"] else SURE


class LabelApp:
    def __init__(self, session: str, queues=("review", "audit"), viewer=None, redo: str | None = None):
        import napari
        self.session = session
        meta = os.path.join(session, "meta.json")
        self.settings = read_json(meta) if os.path.isfile(meta) else {}
        items = load_items(session)
        items = items[items["queue"].isin(queues)].copy()
        if redo:
            items = items[[self._status_of(i) == redo for i in items["item_id"]]]
        items["_q"] = items["queue"].map({q: k for k, q in enumerate(("review", "audit", "auto"))})
        order = ["_q"] if self.settings.get("order") == "items" else ["_q", "source_path"]   # "items": as in items.csv
        self.items = items.sort_values(order, kind="stable").to_dict("records")
        if not self.items:
            raise SystemExit("No images to label in this session.")
        self.done = {i["item_id"]: self._status_of(i["item_id"]) for i in self.items}
        self.viewer = viewer or napari.Viewer(title="Training labels")
        self.index, self.editor = 0, None
        self.selected, self.adding = None, None   # box index; class being added
        self.show_boxes, self.z, self._first = True, 0, True
        self._t0, self._message = time.monotonic(), ""
        self.image_layer = self.viewer.add_image(np.zeros((512, 512), np.uint8), name="image",
                                                 colormap="gray", contrast_limits=(0, 255))
        self.box_layer = self.viewer.add_vectors(np.zeros((1, 2, 2)), name="boxes", vector_style="line",
                                                 edge_width=LINE_WIDTH, length=1)
        self._build_panel()
        self._bind()
        self.viewer.mouse_drag_callbacks.append(self._on_mouse)
        self.load(self.first_open())

    def _status_of(self, item_id):
        path = label_path(self.session, item_id)
        return read_json(path)["status"] if os.path.isfile(path) else None

    def first_open(self) -> int:
        return next((i for i, it in enumerate(self.items) if not self.done[it["item_id"]]), 0)

    # ── Panel and keys ──────────────────────────────────────────────────────
    def _build_panel(self):
        from qtpy.QtWidgets import QGridLayout, QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(4)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        def button(text, action, checkable=False):
            b = QPushButton(text)
            b.setCheckable(checkable)
            b.clicked.connect(lambda _checked=False: action())
            return b

        group = QGroupBox("Boxes")
        grid = QGridLayout(group)
        self.add_buttons = {NEURON: button("Add neuron (1)", lambda: self.toggle_adding(NEURON), True),
                            GLIA: button("Add glia (2)", lambda: self.toggle_adding(GLIA), True)}
        for b in self.add_buttons.values():
            b.setStyleSheet("QPushButton:checked { background-color: #1f8a3b; }")
        self.box_buttons = [button("Set neuron (Q)", lambda: self.change_selected(NEURON)),
                            button("Set glia (W)", lambda: self.change_selected(GLIA)),
                            button("Delete box (E)", self.delete_selected)]
        self.hide_button = button("Hide boxes (B)", self.toggle_boxes, True)
        self.hide_button.setStyleSheet("QPushButton:checked { background-color: #8a1f1f; }")
        cells = [self.add_buttons[NEURON], self.add_buttons[GLIA], *self.box_buttons, button("Undo (U)", self.undo),
                 button("Accept all magenta (A)", self.accept_missed), self.hide_button]
        for k, b in enumerate(cells):
            grid.addWidget(b, k // 2, k % 2)
        layout.addWidget(group)
        group = QGroupBox("Layers")
        grid = QGridLayout(group)
        for k, (text, action) in enumerate((("Layer down (Left)", lambda: self.move_z(-1)),
                                            ("Layer up (Right)", lambda: self.move_z(1)),
                                            ("Labelled layer (Z)", self.centre_z))):
            grid.addWidget(button(text, action), k // 2, k % 2)
        layout.addWidget(group)

        self._build_contrast(layout)
        group = QGroupBox("Image")
        grid = QGridLayout(group)
        grid.addWidget(button("Save and next (Enter)", self.save_next), 0, 0, 1, 2)
        for k, (text, action) in enumerate((("Previous (,)", lambda: self.step(-1)), ("Next (.)", lambda: self.step(1)),
                                            ("Not sure (S)", lambda: self.save_next("unsure")),
                                            ("Exclude (X)", lambda: self.save_next("exclude")),
                                            ("First unanswered (J)", lambda: self.goto(self.first_open())))):
            grid.addWidget(button(text, action), 1 + k // 2, k % 2)
        layout.addWidget(group)
        text = QLabel(HELP)
        text.setStyleSheet("font-family: Consolas, monospace; font-size: 8pt;")
        layout.addWidget(text)
        layout.addStretch()
        self.viewer.window.add_dock_widget(panel, name="Labels", area="right")
        qt_viewer = self.viewer.window._qt_viewer   # brightness has its own panel: give the room to the image
        qt_viewer.dockLayerControls.hide()
        qt_viewer.dockLayerList.hide()

    def _build_contrast(self, layout):
        """Display only: the image files and the exported data are never changed."""
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QCheckBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout
        from superqt import QLabeledDoubleSlider, QLabeledRangeSlider
        group = QGroupBox("Contrast (display only)")
        box = QVBoxLayout(group)
        self.range_slider = QLabeledRangeSlider(Qt.Orientation.Horizontal)
        self.range_slider.setRange(0, 255)
        self.gamma_slider = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
        self.gamma_slider.setRange(0.2, 2.0)
        self.gamma_slider.setValue(1.0)
        self.auto_check = QCheckBox("Auto contrast on every image (T)")
        self.auto_check.setChecked(bool(self.settings.get("auto_contrast", True)))
        self.range_slider.valueChanged.connect(lambda _v: self._apply_contrast())
        self.gamma_slider.valueChanged.connect(lambda _v: self._apply_contrast())
        box.addWidget(QLabel("black / white level"))
        box.addWidget(self.range_slider)
        box.addWidget(QLabel("gamma (lower = dim parts brighter)"))
        box.addWidget(self.gamma_slider)
        row = QHBoxLayout()
        for text, action in (("Darker ([)", lambda: self.brighten(1 / 1.25)), ("Brighter (])", lambda: self.brighten(1.25)),
                             ("Auto (C)", self.auto_contrast), ("Full range (F)", self.full_contrast)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, action=action: action())
            row.addWidget(button)
        box.addLayout(row)
        box.addWidget(self.auto_check)
        layout.addWidget(group)

    def _set_levels(self, low, high):
        low, high = int(round(low)), int(round(high))
        self.range_slider.setValue((low, max(high, low + 1)))
        self._apply_contrast()

    def _apply_contrast(self):
        low, high = self.range_slider.value()
        self.image_layer.contrast_limits = (float(low), float(max(high, low + 1)))
        self.image_layer.gamma = float(self.gamma_slider.value())

    def auto_contrast(self):
        """Levels from the tissue: outside the tissue (near black) would pull them down."""
        data = self.image_layer.data
        inside = data[data > np.percentile(data, 99) * 0.05]
        self._set_levels(*np.percentile(inside if inside.size > 1000 else data, (1, 99.7)))

    def full_contrast(self):
        self.gamma_slider.setValue(1.0)
        self._set_levels(self.item["low"], self.item["high"])

    def _bind(self):
        keys = {"Enter": self.save_next, "q": lambda: self.key_class(NEURON), "w": lambda: self.key_class(GLIA),
                "1": lambda: self.toggle_adding(NEURON), "2": lambda: self.toggle_adding(GLIA),
                "e": self.key_delete, "d": self.key_delete, "Delete": self.key_delete, "Backspace": self.key_delete,
                "u": self.undo, "a": self.accept_missed, "Control-Z": self.undo, "Escape": self.escape,
                "s": lambda: self.save_next("unsure"), "x": lambda: self.save_next("exclude"),
                ",": lambda: self.step(-1), ".": lambda: self.step(1), "j": lambda: self.goto(self.first_open()),
                "Left": lambda: self.move_z(-1), "Right": lambda: self.move_z(1), "z": self.centre_z,
                "b": self.toggle_boxes, "c": self.auto_contrast, "f": self.full_contrast,
                "t": lambda: self.auto_check.setChecked(not self.auto_check.isChecked()),
                "[": lambda: self.brighten(1 / 1.25), "]": lambda: self.brighten(1.25)}
        for key, action in keys.items():
            run = lambda _obj, action=action: action()
            self.viewer.bind_key(key, run, overwrite=True)
            for layer in (self.image_layer, self.box_layer):   # layer keys win over viewer keys
                layer.bind_key(key, run, overwrite=True)

    # ── Load and draw ───────────────────────────────────────────────────────
    def _path(self, name):
        return os.path.join(self.session, name)

    def load(self, index: int):
        self.index = index
        item = self.item = self.items[index]
        self.image = read_image(self._path(item["image"]))
        pre = read_json(pre_path(self.session, item["item_id"]))
        self.pre = pre["boxes"]
        missed = [make_box(b["x1"], b["y1"], b["x2"], b["y2"], b["cls"], f"{MISSED_FLAG} ({b['why']})")
                  for b in pre["suspects"]]
        path = label_path(self.session, item["item_id"])
        saved = read_json(path) if os.path.isfile(path) else None
        eight = to_8bit(self.image, float(item["low"]), float(item["high"]))
        self.editor = Editor(eight, saved["boxes"] if saved else self.pre + missed)
        self._opened = copy.deepcopy(self.editor.boxes)
        self.stack, self.z, self.z0 = None, 0, 0
        if item["stack"]:
            import tifffile
            self.stack = tifffile.imread(self._path(item["stack"]))
            self.z0 = self.z = int(item["stack_center"])
        self.selected, self._t0 = None, time.monotonic()
        self._show_image(new_levels=True)
        self.draw()
        self.viewer.reset_view()

    def _show_image(self, new_levels=False):
        data = self.image
        if self.stack is not None and self.z != self.z0:
            data = self.stack[self.z]
        self.image_layer.data = data
        top = 255 if data.dtype == np.uint8 else int(max(data.max(), self.item["high"]))
        self.image_layer.contrast_limits_range = (0.0, float(top))
        if self.range_slider.maximum() != top:
            levels = self.range_slider.value()
            self.range_slider.setRange(0, top)
            self.range_slider.setValue(levels)
        if new_levels and self.auto_check.isChecked():
            self.auto_contrast()
        elif new_levels and self._first:
            self.full_contrast()
        else:
            self._apply_contrast()
        self._first = False

    def draw(self, moving=None, hidden=None):
        """moving: a box being drawn, moved or resized; hidden: index of the box it replaces."""
        segments, colors = [], []

        def put(parts, color):
            segments.extend(parts)
            colors.extend([color] * len(parts))

        for i, b in enumerate(self.editor.boxes):
            if i != hidden:
                put(line_segments(b, b["cls"] == GLIA), color_of(b))
        if moving is not None:
            put(line_segments(moving, moving["cls"] == GLIA), DRAWING)
        elif self.selected is not None:
            put(handle_segments(self.editor.boxes[self.selected], 2.5), DRAWING)
        layer = self.box_layer
        # Only touch the layer while it is visible: a hidden one keeps its old line numbers, and
        # setting fewer colours then raises IndexError and leaves the boxes invisible.
        layer.visible = self.show_boxes and bool(segments)
        if layer.visible:
            layer.data = np.array(segments)
            layer.edge_color = np.array(colors)
        self.viewer.layers.selection.active = self.image_layer
        if moving is None:
            self._refresh_info()

    def _refresh_info(self):
        boxes = self.editor.boxes
        labels = [b for b in boxes if not is_missed(b)]
        n = [sum(b["cls"] == c for b in labels) for c in (NEURON, GLIA)]
        done = sum(1 for s in self.done.values() if s)
        reasons = self.item["reasons"].replace(";", ", ") or ("random check" if self.item["queue"] == "audit" else "-")
        z = (f"   layer {self.z - self.z0:+d}" + ("" if self.z == self.z0 else " (boxes are for layer 0)")
             if self.stack is not None else "")
        picked = boxes[self.selected]["flag"] if self.selected is not None else ""
        self.info.setText(
            f"<b>{self.index + 1} / {len(self.items)}</b>   answered {done}   ({self.item['queue']})<br>"
            f"{self.item['item_id']}: {self.done[self.item['item_id']] or 'not answered'}{z}<br>"
            f"why: {reasons}<br>neuron {n[0]}, glia {n[1]}, red {sum(bool(b['flag']) for b in labels)}, "
            f"magenta {len(boxes) - len(labels)}<br>"
            f"<i>{('selected: ' + picked) if picked else self._message}</i>")
        for b in self.box_buttons:
            b.setEnabled(self.selected is not None)
        for cls, b in self.add_buttons.items():
            b.setChecked(self.adding == cls)
        self.hide_button.setChecked(not self.show_boxes)
        self.hide_button.setText("Show boxes (B)" if not self.show_boxes else "Hide boxes (B)")

    # ── Mouse ───────────────────────────────────────────────────────────────
    def cursor(self) -> tuple[float, float]:
        y, x = self.viewer.cursor.position[-2:]
        return float(x), float(y)

    def _on_mouse(self, viewer, event):
        if event.button != 1 or not self.show_boxes:
            return
        y0, x0 = (float(v) for v in event.position[-2:])
        ed, drawing = self.editor, self.adding is not None
        grip = None if drawing else ed.grip_at(x0, y0, 7 / viewer.camera.zoom, self.selected)
        if not drawing:
            hit = grip[0] if grip else ed.at(x0, y0)
            moves = grip is None and hit is not None and hit == self.selected
            if hit != self.selected:
                self.selected = hit
                self.draw()
            if grip is None and not moves:
                return   # dragging on from here pans the view
        pan, viewer.camera.mouse_pan = viewer.camera.mouse_pan, False
        box, start = None, None if drawing else dict(ed.boxes[self.selected])
        try:
            yield
            while event.type == "mouse_move":
                y, x = (float(v) for v in event.position[-2:])
                if drawing:
                    box = make_box(x0, y0, x, y, self.adding)
                elif grip:
                    side = dict(start, **{k: v for k, v in ((grip[1], x), (grip[2], y)) if k})
                    box = make_box(side["x1"], side["y1"], side["x2"], side["y2"], start["cls"])
                else:
                    box = make_box(start["x1"] + x - x0, start["y1"] + y - y0,
                                   start["x2"] + x - x0, start["y2"] + y - y0, start["cls"])
                self.draw(moving=box, hidden=None if drawing else self.selected)
                yield
        finally:
            viewer.camera.mouse_pan = pan
        if drawing:   # a click instead of a drag: usual size, glia fitted to the tuft
            click = box is None or max(box["x2"] - box["x1"], box["y2"] - box["y1"]) < MIN_SIDE
            if ed.add_at(x0, y0, self.adding) if click else ed.add(box):
                self.selected = len(ed.boxes) - 1
        elif box is not None:
            ed.replace(self.selected, box)
        self.draw()

    # ── Actions ─────────────────────────────────────────────────────────────
    def toggle_adding(self, cls):
        self.adding = None if self.adding == cls else cls
        self.selected, self.show_boxes = None, True
        self.draw()

    def escape(self):
        self.adding = self.selected = None
        self.draw()

    def key_class(self, cls):
        x, y = self.cursor()
        i = self.editor.at(x, y)
        if i is None and not (0 <= x < self.editor.width and 0 <= y < self.editor.height):
            i = self.selected   # mouse off the image (e.g. on the panel): the selected box
        if i is not None:
            self.editor.set_class(i, cls)
        elif self.editor.add_at(x, y, cls):
            self.selected = len(self.editor.boxes) - 1
        self.draw()

    def key_delete(self):
        """The box under the mouse; when there is none, the selected one."""
        i = self.editor.at(*self.cursor())
        self._delete(self.selected if i is None else i)

    def delete_selected(self):
        self._delete(self.selected)

    def _delete(self, i):
        if i is not None:
            self.editor.delete(i)
            self.selected = None
            self.draw()

    def change_selected(self, cls):
        if self.selected is not None:
            self.editor.set_class(self.selected, cls)
            self.draw()

    def accept_missed(self):
        self.editor.clear_flags(is_missed)
        self.draw()

    def undo(self):
        self.editor.undo()
        self.selected = None
        self.draw()

    def toggle_boxes(self):
        self.show_boxes = not self.show_boxes
        if not self.show_boxes:
            self.adding = None
        self.draw()

    def move_z(self, delta):
        if self.stack is not None:
            self.z = int(np.clip(self.z + delta, 0, len(self.stack) - 1))
            self._show_image()
            self._refresh_info()

    def centre_z(self):
        if self.stack is not None and self.z != self.z0:
            self.z = self.z0
            self._show_image()
            self._refresh_info()

    def brighten(self, factor):
        low, high = self.range_slider.value()
        self._set_levels(low, min(low + max((high - low) / factor, 2), self.range_slider.maximum()))

    def save(self, status=None):
        """Magenta boxes are left out; "correct" = the automatic boxes were kept as they were."""
        boxes = [dict(b, flag="") for b in self.editor.boxes if not is_missed(b)]
        status = status or ("correct" if same_boxes(boxes, self.pre) else "edited")
        item_id = self.item["item_id"]
        path = label_path(self.session, item_id)
        before = read_json(path)["seconds"] if os.path.isfile(path) else 0.0
        write_json(path, dict(item_id=item_id, status=status, boxes=boxes,
                              seconds=round(before + min(time.monotonic() - self._t0, 300), 1),
                              saved_at=time.strftime("%Y-%m-%dT%H:%M:%S")))
        self.done[item_id] = status
        self._opened = copy.deepcopy(self.editor.boxes)
        return status

    def save_next(self, status=None):
        self._message = f"{self.item['item_id']} saved: {self.save(status)}"
        if self.index + 1 < len(self.items):
            self.load(self.index + 1)
        else:
            self._message += ". Last image."
            self._refresh_info()

    def goto(self, index):
        """Leave without answering; changes are only kept by Enter, so ask first."""
        if self.editor.boxes != self._opened and not self._confirm():
            return
        self._message = ""
        self.load(index)

    def _confirm(self) -> bool:
        from qtpy.QtWidgets import QMessageBox
        answer = QMessageBox.question(None, "Unsaved changes", "Leave this image without saving its changes?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    def step(self, delta):
        index = int(np.clip(self.index + delta, 0, len(self.items) - 1))
        if index != self.index:
            self.goto(index)


def main(argv=None):
    import napari
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--queue", nargs="+", default=["review", "audit"], choices=["review", "audit", "auto"])
    p.add_argument("--redo", choices=["correct", "edited", "unsure", "exclude"],
                   help="open only the images answered this way")
    p.add_argument("--item", help="open at this image (e.g. t0345) instead of the first unanswered one")
    args = p.parse_args(argv)
    app = LabelApp(args.session, tuple(args.queue), redo=args.redo)
    if args.item:
        ids = [i["item_id"] for i in app.items]
        if args.item not in ids:
            raise SystemExit(f"{args.item} is not among the opened images.")
        app.load(ids.index(args.item))
    app.viewer.window._qt_window.showMaximized()
    napari.run()


if __name__ == "__main__":
    main()
