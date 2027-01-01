"""Step 2 of the 3D ground-truth workflow: review one sample's blocks in napari.

    python -m src.validation.review_app <session folder> [--blind]
    python -m src.validation.review_app <folder of sessions> [...]

A folder of sessions (e.g. X:/Fengyi/TSC/validation/gt3d_eval, whose sessions.txt adds
sessions kept elsewhere) first lists every sample with its blocks done / in progress /
skipped / to do; pick one to review it, and closing the review window returns to the list.

Each cell is one box on its middle layer. In the default "edit" mode the ground
truth starts as the pipeline's Stage 3 tracks and you correct it; with --blind (the
default for sessions whose session.json asks for it), blocks not started yet begin empty
and the pipeline layer is hidden.

Keys (also listed in the side panel):
  z / x      draw neuron / glia boxes by dragging (a plain click adds nothing); stays
             on until the same key again (then select mode: move / resize)
  right click  the box under the mouse: neuron <-> glia
  Return     mark the block reviewed and go to the next one
  u          toggle "uncertain" (excluded from scoring) on selected boxes
  c          copy the pipeline box under the mouse into the ground truth
  v          show / hide the pipeline layer
  , / .      previous / next block
  e          two-exposure blocks (GFP + GFP2): overlap <-> side by side
  [ / ]      darker / brighter (annotated image)
  Delete     (napari) delete selected boxes = false detection

Move or resize a box instead of deleting and redrawing it: a kept box stays linked to
its track. Annotations are saved after every change.

Two-exposure blocks open overlapped (1st green, 2nd magenta). The 2nd exposure is only a
reference: side by side, annotate on the left; the right panel shows display copies of the
scoring box and boxes, which exist only in that view.

Contrast panel (display only, image files never change): black / white level in the
image's own 16-bit units and gamma, one set per exposure; [ / ] darker /
brighter. "Auto contrast on every block" off keeps the levels when changing blocks.

"Skip block": bad image, not scored. Few or no cells is not a reason to skip.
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
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (QCheckBox, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                            QMessageBox, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout,
                            QWidget)
from superqt import QLabeledDoubleSlider, QLabeledRangeSlider

from src.validation.common import (block_dir, find_sessions, gt_from_predictions, inside,
                                   is_session, load_block_meta, load_gt, load_pred_tracks,
                                   load_review, load_session, next_cell_number, now_iso, save_gt,
                                   save_review, scored_track, session_progress, unique_cell_ids)

MIN_SIDE = 6.0     # a drawn box smaller than this was a click: dropped
BOX_INSIDE = dict(edge_color="#4dff4d", edge_width=1)   # scoring box, layer in depth
BOX_OUTSIDE = dict(edge_color="yellow", edge_width=4)  # layer outside the depth
COLORS = {"neuron": (0.2, 0.8, 1.0, 1.0), "glia": (1.0, 0.6, 0.1, 1.0), "uncertain": (1.0, 0.2, 1.0, 1.0)}
STATUS_MARK = {"reviewed": "[done]", "in_progress": "[....]", "todo": "[    ]", "skipped": "[skip]"}
FINISHED = ("reviewed", "skipped")
SKIP_REASONS = ["poor image quality", "out of focus / blurred", "tissue damaged or folded",
                "artefact (bubble, debris, stitching)",
                "location: section edge / outside the tissue, left out of scoring"]
SKIP_PROMPT = ("Why can this block not be judged?\n"
               "(Few or no cells, or no tissue kept as a negative, is NOT a reason:\n"
               "draw nothing and mark the block reviewed. Choose 'location' only to\n"
               "leave a section-edge / no-tissue block out of scoring.)")


def rectangle(z, x1, y1, x2, y2) -> np.ndarray:
    return np.array([[z, y1, x1], [z, y1, x2], [z, y2, x2], [z, y2, x1]], dtype=float)


def cell_color(cell) -> tuple:
    return COLORS["uncertain"] if cell["uncertain"] else COLORS[cell["class"]]


def plain_float(value) -> str:
    """A float without scientific notation: 1123.94, 6373, 0.000123."""
    value = float(value)
    if not np.isfinite(value):
        return str(value)
    if value == 0 or abs(value) >= 1:
        return np.format_float_positional(value, precision=2, trim="-")
    return np.format_float_positional(value, precision=3, fractional=False, trim="-")


def no_scientific_notation():
    """napari prints floats with '.3g' (1123.9 -> '1.12e+03') in the status bar and the
    contrast-limit messages, and superqt slider labels switch to '7e+04' when a label is
    narrower than the digits; use plain numbers in both (napari's own sliders included)."""
    import napari.layers.intensity_mixin as intensity_mixin
    import napari.utils.status_messages as status_messages
    from superqt.sliders._labeled import SliderLabel
    status_messages.format_float = plain_float
    intensity_mixin.format_float = plain_float

    def format_value(label, value):
        decimals = label.decimals()
        return f"{float(value):.{decimals}f}" if decimals >= 0 else plain_float(value)

    SliderLabel._format_value = format_value


def auto_levels(data: np.ndarray) -> tuple[float, float]:
    """1st / 99.7th percentile of the block's unsaturated pixels. Saturated pixels (dtype
    maximum, up to 60 % of some GFP blocks) are left out: they show white at any level.
    No tissue mask (unlike label_app): with bright cells, "> 5 % of the 99th percentile"
    called half the tissue background and put the black level above the median."""
    values = data.ravel()
    if np.issubdtype(data.dtype, np.integer):
        unsaturated = values[values < np.iinfo(data.dtype).max]
        values = unsaturated if unsaturated.size > 1000 else values
    low, high = np.percentile(values, (1, 99.7))
    return float(low), float(high)


class ContrastControl:
    """Display-only black / white level and gamma for one image layer, in the image's units."""

    def __init__(self, title: str):
        self.layer = None
        self.levels = None          # kept between blocks when auto is off
        self.group = QGroupBox(title)
        box = QVBoxLayout(self.group)
        self.range_slider = QLabeledRangeSlider(Qt.Orientation.Horizontal)
        self.range_slider.setRange(0, 65535)
        self.gamma_slider = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
        self.gamma_slider.setRange(0.2, 2.0)
        self.gamma_slider.setValue(1.0)
        self.range_slider.valueChanged.connect(lambda _v: self._apply())
        self.gamma_slider.valueChanged.connect(lambda _v: self._apply())
        self.span = QLabel()
        box.addWidget(QLabel("black / white level"))
        box.addWidget(self.range_slider)
        box.addWidget(self.span)
        box.addWidget(QLabel("gamma (lower = dim parts brighter)"))
        box.addWidget(self.gamma_slider)

    def attach(self, layer, auto: bool):
        """Show a new block's image: auto levels, or the previous ones within its range."""
        self.layer = None
        data = layer.data
        self.lo, self.hi = int(data.min()), int(max(data.max(), data.min() + 1))
        self.range_slider.setRange(0, self.hi)
        self.span.setText(f"block min {self.lo}, max {self.hi}")
        layer.contrast_limits_range = (0.0, float(self.hi))
        self.layer = layer
        layer.events.contrast_limits.connect(self._from_layer)
        layer.events.gamma.connect(self._from_layer)
        if auto or self.levels is None:
            self.auto()
        else:
            self.set_levels(*self.levels)

    def set_levels(self, low, high):
        low = int(np.clip(round(low), 0, self.range_slider.maximum() - 1))
        high = int(np.clip(round(high), low + 1, self.range_slider.maximum()))
        self.range_slider.setValue((low, high))
        self._apply()

    def _apply(self):
        if self.layer is None:
            return
        low, high = self.range_slider.value()
        self.levels = (low, high)
        limits = (float(low), float(max(high, low + 1)))
        if tuple(self.layer.contrast_limits) != limits:
            self.layer.contrast_limits = limits
        if self.layer.gamma != float(self.gamma_slider.value()):
            self.layer.gamma = float(self.gamma_slider.value())

    def _from_layer(self, _event=None):
        """napari's own layer controls changed the levels: show the numbers here too."""
        if self.layer is None:
            return
        low, high = self.layer.contrast_limits
        for widget, value in ((self.range_slider, (int(round(low)), int(round(high)))),
                              (self.gamma_slider, float(self.layer.gamma))):
            if widget.value() != value:
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
        self.levels = self.range_slider.value()

    def auto(self):
        if self.layer is not None:
            self.set_levels(*auto_levels(self.layer.data))

    def brighten(self, factor):
        low, high = self.range_slider.value()
        self.set_levels(low, low + max((high - low) / factor, 2))


class ReviewApp:
    def __init__(self, session_dir: str, blind: bool):
        no_scientific_notation()
        self.session_dir = session_dir
        self.session = load_session(session_dir)
        # sessions written by sample_blocks since 2026-12-28 ask for blind review
        self.blind = blind or self.session.get("params", {}).get("review_mode") == "blind"
        self.block_ids = [b["block_id"] for b in self.session["blocks"]]
        if not self.block_ids:
            raise SystemExit("Session has no blocks")
        self.default_class = "neuron"       # class of newly drawn boxes
        self.adding = False                 # z / x drawing mode on
        self._redraw_pending = False
        self.cells: list[dict] = []
        self.next_id = 0
        self._syncing = False
        self.gt_layer = self.pred_layer = None
        self.image2_layer = None            # 2nd exposure (reference only)
        self.side_layers: list = []         # side by side only: box, pipeline, GT copies on the 2nd
        self.view_mode = "overlap"          # or "side" (two-exposure blocks)
        self.viewer = napari.Viewer(title=f"3D ground truth - {self.session.get('sample', '')}")
        self._build_panel()
        self._build_contrast()
        self._bind_keys(self.viewer)
        self._text_enter = False
        self._keep_keys_on_canvas()
        self.viewer.mouse_drag_callbacks.append(self._on_right_click)
        self.viewer.dims.events.current_step.connect(lambda event: self._update_overlay())
        self.index = -1
        self.load_block(self._resume_index())
        QTimer.singleShot(0, self._size_docks)

    def _size_docks(self):
        """Contrast dock: just its controls; the Ground truth panel gets the rest of the height."""
        try:
            window = self.viewer.window._qt_window
            window.resizeDocks([self.contrast_dock, self.panel_dock],
                               [self.contrast_dock.widget().sizeHint().height(), 100000], Qt.Vertical)
        except (AttributeError, RuntimeError):
            pass

    def _resume_index(self) -> int:
        """Where to open: the unfinished block worked on last (its review.json "updated" is
        written on every change, on leaving the block and on closing the window); with none
        started, the first unfinished block; with all finished, the first block."""
        reviews = [load_review(self.session_dir, b) for b in self.block_ids]
        started = [(r.get("updated") or r.get("started") or "", i) for i, r in enumerate(reviews)
                   if r.get("status") not in FINISHED and r.get("status") != "todo"]
        if started:
            return max(started)[1]
        return next((i for i, r in enumerate(reviews) if r.get("status") not in FINISHED), 0)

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
        layout.addWidget(self.block_list, stretch=1)   # takes the panel's spare height
        row = QHBoxLayout()
        for text, slot in (("< Prev", lambda: self.step(-1)), ("Next >", lambda: self.step(1))):
            button = QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        save = QPushButton("Save now (block stays unfinished)")
        save.clicked.connect(self.save_now)
        layout.addWidget(save)
        self.saved_label = QLabel()
        layout.addWidget(self.saved_label)
        self.reviewed_button = QPushButton()
        self.reviewed_button.clicked.connect(self.toggle_reviewed)
        layout.addWidget(self.reviewed_button)
        self.skip_button = QPushButton()
        self.skip_button.clicked.connect(self.toggle_skipped)
        layout.addWidget(self.skip_button)
        reset = QPushButton("Reset this block")
        reset.clicked.connect(self.reset_block)
        layout.addWidget(reset)
        draw_row = QHBoxLayout()
        self.draw_buttons = {}
        for name, key in (("neuron", "z"), ("glia", "x")):
            button = QPushButton(f"Draw {name} ({key})")
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, name=name: self.toggle_adding(name))
            draw_row.addWidget(button)
            self.draw_buttons[name] = button
        layout.addLayout(draw_row)
        uncertain = QPushButton("Uncertain on selected boxes (u)")
        uncertain.setToolTip("Selected boxes: uncertain (magenta, label ends in ?, not scored) "
                             "<-> certain. Select with s, then click a box.")
        uncertain.clicked.connect(self.toggle_uncertain)
        layout.addWidget(uncertain)
        self.default_label = QLabel()
        layout.addWidget(self.default_label)
        # a short window scrolls the panel instead of cutting off the buttons at its bottom
        class PanelScroll(QScrollArea):
            def sizeHint(self):   # ask for the panel's full height, so the dock is not squeezed
                return self.widget().sizeHint() if self.widget() is not None else super().sizeHint()

        scroll = PanelScroll()
        scroll.setWidgetResizable(True)   # taller window: the block list takes the spare height
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(panel)
        self.panel_dock = self.viewer.window.add_dock_widget(scroll, name="Ground truth", area="right")

    # ── Keyboard focus ──────────────────────────────────────────────────────
    def _canvas(self):
        return self.viewer.window._qt_viewer.canvas.native

    def _keep_keys_on_canvas(self):
        """Shortcuts reach napari only while the canvas has focus. A number field of a slider
        keeps it after a click (z / x were typed into it), and Return that ends typing in one
        also ran "mark reviewed, next block". So: a press on the image refocuses the canvas,
        focus that lands on a panel widget other than a text field goes back to the canvas,
        and Return from a text field is not a shortcut."""
        from qtpy.QtCore import QEvent, QObject
        from qtpy.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit

        text_types = (QLineEdit, QAbstractSpinBox)
        app = self

        def focus_canvas(_viewer, _event):
            app._canvas().setFocus()

        self.viewer.mouse_drag_callbacks.insert(0, focus_canvas)
        main = self.viewer.window._qt_window

        def refocus_later():
            QTimer.singleShot(0, lambda: main.isActiveWindow() and app._canvas().setFocus())

        def wants_canvas(widget) -> bool:
            return (not isinstance(widget, text_types)
                    and (widget is None or (widget.window() is main and widget is not app._canvas())))

        def on_focus(_old, new):
            # A button that loses focus while pressed drops its click (Qt clears its "down"
            # state), so during a press wait: the release below hands focus back.
            if QApplication.mouseButtons() != Qt.NoButton:
                return
            if wants_canvas(new):
                refocus_later()

        QApplication.instance().focusChanged.connect(on_focus)

        class EnterFilter(QObject):
            def eventFilter(self, obj, event):
                if (event.type() == QEvent.KeyPress and isinstance(obj, text_types)
                        and event.key() in (Qt.Key_Return, Qt.Key_Enter)):
                    app._text_enter = True
                    QTimer.singleShot(0, lambda: setattr(app, "_text_enter", False))
                elif (event.type() == QEvent.MouseButtonRelease
                      and QApplication.focusWidget() is not None
                      and wants_canvas(QApplication.focusWidget())):
                    refocus_later()   # runs after the release reached the widget (click done)
                return False

        self._enter_filter = EnterFilter()
        QApplication.instance().installEventFilter(self._enter_filter)

    def _build_contrast(self):
        """Display only: the block images on disk are never changed."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.contrast = ContrastControl("Contrast")
        self.contrast2 = ContrastControl("Contrast: 2nd exposure (reference)")
        self.auto_check = QCheckBox("Auto contrast on every block")
        self.auto_check.setChecked(True)
        layout.addWidget(self.contrast.group)
        layout.addWidget(self.contrast2.group)
        layout.addWidget(self.auto_check)
        panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)   # no taller than its controls
        self.contrast_dock = self.viewer.window.add_dock_widget(panel, name="Contrast (display only)",
                                                                area="right")

    def _refresh_panel(self):
        self.block_list.blockSignals(True)
        self.block_list.clear()
        for block_id in self.block_ids:
            status = load_review(self.session_dir, block_id).get("status", "todo")
            self.block_list.addItem(f"{STATUS_MARK.get(status, status)} {block_id}")
        self.block_list.setCurrentRow(self.index)
        self.block_list.blockSignals(False)
        # at least 8 rows (fewer if fewer blocks); spare panel height makes it longer
        rows = min(self.block_list.count(), 8)
        row_h = self.block_list.sizeHintForRow(0) if self.block_list.count() else 0
        self.block_list.setMinimumHeight(rows * row_h + 2 * self.block_list.frameWidth() + 4)
        meta, review = self.meta, self.review
        inner = meta["inner"]
        scored_gt = sum(1 for c in self.cells if inside(c, inner) and not c["uncertain"])
        scored_pred = sum(1 for t in self.tracks if scored_track(t, inner))
        self.info.setText(
            f"<b>{self.session.get('sample', '')}</b> - block {self.index + 1}/{len(self.block_ids)}<br>"
            f"{meta['block_id']}<br>channel {meta['channel']}, tile {meta['tile']}, "
            f"stratum {meta.get('stratum')}<br>mode <b>{review.get('mode')}</b>, "
            f"status <b>{review.get('status')}</b>"
            + (f" ({review.get('skip_reason')})" if review.get("status") == "skipped" else "")
            + f"<br>in scoring box: {scored_gt} GT cells, {scored_pred} pipeline tracks"
            + (f"<br>left: <b>{meta['channel']}</b> (annotate), right: "
               f"<b>{meta.get('second_exposure')}</b> (reference)"
               if self.image2_layer is not None and self.view_mode == "side" else "")
            + (f"<br>overlap: <b>{meta['channel']}</b> green, <b>{meta.get('second_exposure')}</b> magenta"
               if self.image2_layer is not None and self.view_mode == "overlap" else ""))
        self.reviewed_button.setText("Mark NOT reviewed" if review.get("status") == "reviewed"
                                     else "Mark reviewed and go to next")
        self.skip_button.setText("Un-skip this block" if review.get("status") == "skipped"
                                 else "Skip block (cannot be judged)")
        self.default_label.setText(
            f"Drawing <b>{self.default_class}</b> boxes ({'z' if self.default_class == 'neuron' else 'x'}"
            " again to stop)" if self.adding else "Drawing off (z = neuron, x = glia)")
        for name, button in self.draw_buttons.items():
            button.setChecked(self.adding and self.default_class == name)
        saved = str(review.get("updated") or review.get("started") or "")
        self.saved_label.setText(
            f"Saved {saved.replace('T', ' ')}, {len(self.cells)} boxes (saved after every change)"
            if saved else "Not saved yet")

    def _update_overlay(self):
        if self.gt_layer is None:
            return
        z = int(self.viewer.dims.current_step[0])
        inner = self.meta["inner"]
        in_depth = inner["z0"] <= z < inner["z1"]
        where = "inside" if in_depth else "OUTSIDE"
        style = BOX_INSIDE if in_depth else BOX_OUTSIDE
        for layer in self.viewer.layers:
            if layer.name.startswith("scoring box") and len(layer.data):
                layer.edge_color = [style["edge_color"]]
                layer.edge_width = [style["edge_width"]]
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
        if unique_cell_ids(cells):
            print(f"[review] {block_id}: repeated cell ids renamed")
            save_gt(self.session_dir, block_id, cells)
        self.cells = cells
        self.next_id = next_cell_number(cells)
        self._build_layers()
        self._refresh_panel()

    def _add_image(self, path: str, name: str, control: ContrastControl):
        image = tifffile.imread(path)
        layer = self.viewer.add_image(image, name=name, colormap="gray")
        control.attach(layer, auto=self.auto_check.isChecked())
        return layer

    def _add_scoring_box(self, name: str, visible: bool = True):
        inner = self.meta["inner"]
        box = self.viewer.add_shapes([np.array([[inner["y0"], inner["x0"]], [inner["y1"], inner["x1"]]])],
                                     shape_type="rectangle", face_color="transparent", name=name,
                                     visible=visible, **BOX_INSIDE)
        box.editable = False
        return box

    def _add_pred(self, name: str, visible: bool):
        pred = self.viewer.add_shapes(
            [rectangle(t["z"], t["x1"], t["y1"], t["x2"], t["y2"]) for t in self.tracks] or None,
            ndim=3, shape_type="rectangle", face_color="transparent", edge_width=1, opacity=0.7,
            edge_color=[COLORS[t["class"]] for t in self.tracks] or "white", name=name, visible=visible)
        pred.editable = False
        return pred

    def _build_layers(self):
        self.gt_layer = self.pred_layer = self.image2_layer = None
        self.side_layers = []
        self.viewer.grid.enabled = False
        self.viewer.layers.clear()
        folder = block_dir(self.session_dir, self.meta["block_id"])
        inner = self.meta["inner"]
        # left panel (layers 0-3)
        self.image_layer = self._add_image(os.path.join(folder, "image.tif"), self.meta["channel"],
                                           self.contrast)
        self.contrast.group.setTitle(f"Contrast: {self.meta['channel']} (annotate)")
        self._add_scoring_box("scoring box")
        self.pred_layer = self._add_pred("pipeline (read-only)", visible=False)

        self._syncing = True
        gt = self.viewer.add_shapes(
            [self._cell_rectangle(c) for c in self.cells] or None, ndim=3, shape_type="rectangle",
            face_color="transparent", edge_width=2, name="ground truth",
            edge_color=[cell_color(c) for c in self.cells] or "white",
            features=self._features(), text={"string": "{label}", "size": 9, "color": "white",
                                             "anchor": "upper_left"})
        self._syncing = False
        self.gt_layer = gt

        # 2nd exposure, same tile and layers: a reference image only
        second = os.path.join(folder, "image2.tif")
        self.contrast2.group.setVisible(os.path.isfile(second))
        if os.path.isfile(second):
            name = self.meta.get("second_exposure") or "2nd exposure"
            self.image2_layer = self._add_image(second, f"{name} (reference)", self.contrast2)
            self.contrast2.group.setTitle(f"Contrast: {name} (reference)")
            self._arrange()

        gt.events.data.connect(self._on_data)
        gt.events.mode.connect(self._on_mode)
        for layer in self.viewer.layers:   # layer keys win over viewer keys: same keys everywhere
            self._bind_keys(layer)
        self.viewer.layers.selection.active = gt
        if self.adding:
            gt.mode = "add_rectangle"
        self.viewer.dims.set_current_step(0, inner["z0"])   # first layer of the scoring depth
        self.viewer.reset_view()
        self._update_overlay()

    def _update_mirror(self):
        """GT boxes -> read-only copy on the 2nd exposure (side by side only)."""
        if not self.side_layers:
            return
        mirror = self.side_layers[2]
        mirror.data = [self._cell_rectangle(c) for c in self.cells]
        mirror.features = self._features()
        if self.cells:
            mirror.edge_color = np.array([cell_color(c) for c in self.cells])
        refresh_text = getattr(mirror, "refresh_text", None)
        if refresh_text:
            refresh_text()
        mirror.refresh()

    def _add_side_layers(self):
        """Display copies for the right panel; napari's grid needs 4 layers in each panel."""
        name = self.meta.get("second_exposure") or "2nd exposure"
        mirror = self.viewer.add_shapes(
            None, ndim=3, shape_type="rectangle", face_color="transparent", edge_width=2,
            name=f"ground truth (copy on {name})",
            features=pd.DataFrame({"cell_id": [], "label": []}, dtype=object),
            text={"string": "{label}", "size": 9, "color": "white", "anchor": "upper_left"})
        mirror.editable = False
        self.side_layers = [self._add_scoring_box(f"scoring box (copy on {name})"),
                            self._add_pred(f"pipeline (copy on {name})", self.pred_layer.visible),
                            mirror]
        for layer in self.side_layers:
            self._bind_keys(layer)
        self._update_mirror()
        self._update_overlay()   # the copied scoring box takes this layer's colour

    def _arrange(self):
        """Overlap: both images under the GT in one view, no copies. Side: grid, 4 layers per panel."""
        image2 = self.image2_layer
        side = self.view_mode == "side"
        if side and not self.side_layers:
            self._add_side_layers()
        elif not side and self.side_layers:
            for layer in self.side_layers:
                self.viewer.layers.remove(layer)
            self.side_layers = []
        top = [l for l in self.viewer.layers
               if l not in (self.image_layer, image2, *self.side_layers)]
        order = ([self.image_layer, *top, image2, *self.side_layers] if side
                 else [self.image_layer, image2, *top])
        for target, layer in enumerate(order):          # every move is backwards
            self.viewer.layers.move(self.viewer.layers.index(layer), target)
        self.image_layer.colormap = "gray" if side else "green"
        image2.colormap = "gray" if side else "magenta"
        image2.blending = "translucent" if side else "additive"
        self.viewer.grid.stride = 4
        self.viewer.grid.shape = (1, 2)
        self.viewer.grid.enabled = side

    def toggle_side_by_side(self):
        if self.image2_layer is None:
            self.viewer.status = "This block has no second exposure"
            return
        self.view_mode = "overlap" if self.view_mode == "side" else "side"
        self._arrange()
        self.viewer.layers.selection.active = self.gt_layer
        self.viewer.reset_view()
        self._refresh_panel()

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
        # a plain click in drawing mode leaves a tiny box: drop it, only drags add cells
        clicked = [c for c in cells if c["cell_id"] not in old
                   and min(c["x2"] - c["x1"], c["y2"] - c["y1"]) < MIN_SIDE]
        self.cells = [c for c in cells if c not in clicked]
        if clicked:
            # the layer still holds it: take it off after napari has finished the drawing
            # event (restyling now would give the layer one feature row too few)
            if not self._redraw_pending:
                self._redraw_pending = True
                QTimer.singleShot(0, self._redraw)
            self._save()
            return
        self._restyle()
        self._save()

    def _redraw(self):
        self._redraw_pending = False
        if self.gt_layer is not None:
            self._restyle(rebuild=True)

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
            self._update_mirror()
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

    def toggle_adding(self, name: str):
        """z / x: draw boxes of this class; the same key again stops (select mode)."""
        if self.gt_layer is None:
            return
        self.adding = not (self.adding and self.default_class == name)
        self.default_class = name
        self.gt_layer.selected_data = set()
        self.viewer.layers.selection.active = self.gt_layer
        self.gt_layer.mode = "add_rectangle" if self.adding else "select"
        self._refresh_panel()

    def _on_mode(self, _event=None):
        """Mode changed from napari's toolbar: keep the panel text honest."""
        adding = str(self.gt_layer.mode) in ("add_rectangle", "Mode.ADD_RECTANGLE")
        if adding != self.adding:
            self.adding = adding
            self._refresh_panel()

    def _on_right_click(self, viewer, event):
        """Right click (no drag) on a GT box of this layer: neuron <-> glia."""
        if event.button != 2 or self.gt_layer is None:
            return
        yield
        moved = False
        while event.type == "mouse_move":
            moved = True
            yield
        if moved:
            return
        self.sync_from_layer()
        z = int(self.viewer.dims.current_step[0])
        y, x = (float(v) for v in self.gt_layer.world_to_data(event.position)[-2:])
        hits = [i for i, c in enumerate(self.cells)
                if c["z"] == z and c["x1"] <= x <= c["x2"] and c["y1"] <= y <= c["y2"]]
        if not hits:
            return
        i = min(hits, key=lambda k: (self.cells[k]["x2"] - self.cells[k]["x1"])
                * (self.cells[k]["y2"] - self.cells[k]["y1"]))   # the smallest = innermost
        cell = self.cells[i]
        cell["class"] = "glia" if cell["class"] == "neuron" else "neuron"
        self.viewer.status = f"box {cell['cell_id']} -> {cell['class']}"
        if not self._redraw_pending:   # else the pending redraw shows the new colour
            self._restyle()
        self._save()

    def save_now(self):
        """Save this block as it is; its status does not change (in progress stays in
        progress, and it is where the UI opens next time)."""
        self.sync_from_layer()
        self._save()
        self.viewer.status = f"Saved {len(self.cells)} boxes; block not marked reviewed"

    def reviewed_next(self):
        """Return: mark this block reviewed (unless it was skipped) and go to the next one."""
        if self._text_enter:   # Return that ended typing a number: not this shortcut
            return
        self.sync_from_layer()
        if self.review.get("status") not in FINISHED:
            self.review["status"] = "reviewed"
            self.review["reviewed"] = now_iso()
            self._save()
        self.step(1)

    def toggle_uncertain(self):
        """u / panel button: selected boxes uncertain <-> certain (uncertain = not scored)."""
        if self.gt_layer is None:
            return
        self.sync_from_layer()
        selected = self._selected()
        if not selected:
            self.viewer.status = ("Uncertain: no box selected. Press s (select mode), click a box "
                                  "(Shift+click for more), then u")
            return
        for i in selected:
            self.cells[i]["uncertain"] = not self.cells[i]["uncertain"]
        self._restyle()
        self._save()
        states = sorted({"uncertain (not scored)" if self.cells[i]["uncertain"] else "certain"
                         for i in selected})
        ids = ", ".join(str(self.cells[i]["cell_id"]) for i in selected)
        self.viewer.status = f"box {ids} -> {' / '.join(states)}"

    def _blind_lock(self) -> bool:
        """Blind blocks keep the pipeline hidden until they are marked reviewed."""
        if self.review.get("mode") == "blind" and self.review.get("status") != "reviewed":
            self.viewer.status = "Blind block: pipeline boxes are shown only after it is marked reviewed"
            return True
        return False

    def copy_prediction(self):
        if self._blind_lock():
            return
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
        if self._blind_lock():
            return
        if self.pred_layer is not None:
            self.pred_layer.visible = not self.pred_layer.visible
            if self.side_layers:
                self.side_layers[1].visible = self.pred_layer.visible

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
        self.review.pop("skip_reason", None)
        self._save()
        self.step(1)

    def toggle_skipped(self):
        """Skip (not scored) / un-skip."""
        self.sync_from_layer()
        if self.review.get("status") == "skipped":
            self.review["status"] = "in_progress"
            self.review.pop("skip_reason", None)
            self._save()
            return
        reason, ok = QInputDialog.getItem(None, "Skip block", SKIP_PROMPT, SKIP_REASONS, 0, True)
        reason = str(reason).strip()
        if not ok or not reason:
            return
        self.skip(reason)
        self.step(1)

    def skip(self, reason: str):
        self.review["status"] = "skipped"
        self.review["skip_reason"] = reason
        self.review["skipped"] = now_iso()
        self._save()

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
        bindings = {"z": lambda: self.toggle_adding("neuron"), "x": lambda: self.toggle_adding("glia"),
                    "Enter": self.reviewed_next,
                    "u": self.toggle_uncertain, "c": self.copy_prediction, "v": self.toggle_predictions,
                    "e": self.toggle_side_by_side,
                    "[": lambda: self.contrast.brighten(1 / 1.25),
                    "]": lambda: self.contrast.brighten(1.25),
                    ",": lambda: self.step(-1), ".": lambda: self.step(1)}
        for key, action in bindings.items():
            target.bind_key(key, lambda _target, action=action: action(), overwrite=True)

    def close(self):
        if self.gt_layer is not None:
            self.sync_from_layer()


LAUNCHER_COLUMNS = ["Sample", "Done", "In progress", "Skipped", "To do", "By channel (done / all)",
                    "Boxes in done blocks", "Last edit"]


def progress_row(progress: dict) -> list[str]:
    """Launcher table cells for one session (see common.session_progress)."""
    status = progress["status"]
    by_channel = ", ".join(f"{ch} {s['reviewed']}/{sum(s.values())}"
                           for ch, s in progress["channels"].items())
    return [progress["sample"], f"{status['reviewed']} / {progress['n_blocks']}",
            str(status["in_progress"]), str(status["skipped"]), str(status["todo"]), by_channel,
            str(progress["n_cells_reviewed"]), progress["last_edit"].replace("T", " ")[:16]]


def choose_session(sessions: list[str], last: str | None = None) -> str | None:
    """Launcher: every sample with its review progress; returns the chosen session folder
    (None when the window is closed)."""
    from napari.qt import get_qapp
    from qtpy.QtWidgets import QAbstractItemView, QDialog, QHeaderView, QTableWidget, QTableWidgetItem

    get_qapp()
    dialog = QDialog()
    dialog.setWindowTitle("3D ground truth - samples")
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Double-click a sample (or select it and press Open). "
                            "Closing the review window brings you back here."))
    table = QTableWidget(len(sessions), len(LAUNCHER_COLUMNS))
    table.setHorizontalHeaderLabels(LAUNCHER_COLUMNS)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.verticalHeader().setVisible(False)
    current = 0
    for row, path in enumerate(sessions):
        try:
            cells = progress_row(session_progress(path))
        except (OSError, ValueError, KeyError) as error:
            cells = [os.path.basename(os.path.normpath(path)), f"cannot read: {error}"] + [""] * 6
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            if col:
                item.setTextAlignment(Qt.AlignCenter)
            item.setToolTip(path)
            table.setItem(row, col, item)
        if last and os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(last)):
            current = row
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.selectRow(current)
    layout.addWidget(table)
    buttons = QHBoxLayout()
    open_button, close_button = QPushButton("Open"), QPushButton("Close")
    open_button.setDefault(True)
    buttons.addStretch(1)
    buttons.addWidget(open_button)
    buttons.addWidget(close_button)
    layout.addLayout(buttons)
    chosen = {}

    def accept(*_):
        rows = table.selectionModel().selectedRows()
        if rows:
            chosen["path"] = sessions[rows[0].row()]
            dialog.accept()

    table.cellDoubleClicked.connect(accept)
    open_button.clicked.connect(accept)
    close_button.clicked.connect(dialog.reject)
    width = table.horizontalHeader().length() + 40
    dialog.resize(min(max(720, width), 1400), min(140 + 32 * len(sessions), 700))
    dialog.exec_()
    return chosen.get("path")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+",
                        help="A session folder written by src.validation.sample_blocks (opens it), "
                             "or folders holding sessions (lists every sample first; see "
                             "common.find_sessions for sessions.txt)")
    parser.add_argument("--blind", action="store_true",
                        help="Blocks not started yet begin empty (draw every cell yourself)")
    args = parser.parse_args(argv)
    if len(args.sessions) == 1 and is_session(args.sessions[0]):
        app = ReviewApp(args.sessions[0], args.blind)
        napari.run()
        app.close()
        return
    sessions = find_sessions(args.sessions)
    if not sessions:
        raise SystemExit(f"No session folders in {args.sessions}")
    last = None
    while True:
        last = choose_session(sessions, last)
        if last is None:
            return
        app = ReviewApp(last, args.blind)
        napari.run()
        app.close()


if __name__ == "__main__":
    main()
