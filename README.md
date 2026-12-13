# brain_detector

A tile-based light-sheet microscopy pipeline for cell detection, channel alignment, 3D Z linking, and multi-channel colocalization. The primary workflow detects cells on raw channel images (`pre_align`) and estimates alignment from detections. [`solve_tile_positions.py`](src/core/solve_tile_positions.py) can also estimate tile positions from cells shared by neighboring tiles, without running TeraStitcher.

In `pre_align`, set `tile_position_params.enabled: true` to solve global tile positions from filtered detections inside the pipeline. The solver exports a frame XML for Stage 3 and one `xml_merging.xml` into each original channel image directory. A structural `xml_import.xml` or existing `xml_merging.xml` is required in each channel directory; the first publication preserves it as `xml_merging.original.xml`.

## Start here

1. Copy [`config_example/detection_config.example.json`](config_example/detection_config.example.json) to `config/config.json` and [`config_example/visualization_config.example.json`](config_example/visualization_config.example.json) to `config/vis_config.json`.
2. Replace the example image, model, and result paths. `config/` is local and ignored by Git; the files in `config_example/` are generic templates. Configuration files accept `//` comments.
3. Set `pipeline_mode: "pre_align"` and `tile_position_params.enabled: true` to solve tile positions from detections. Set `stop_after_step: "tile_positions"` to stop after the XMLs are written.
4. Run detection and inspect the filtered tile results:

```bash
python scripts/run_inference.py --config config/config.json
python src/utils/visualize.py --config config/vis_config.json --mode 2d --2d-source filtered
```

The viewer's `2d` mode with `--2d-source filtered` reads `2_2d_filtered/` with unshifted images. Use `--2d-source aligned_filtered` to read `4_2d_filtered/` with saved channel shifts. It does not load XML.

The expected image layout is a channel directory containing row directories and tile directories, for example `<channel>/305500/305500_319100/*.tif`. Active channel IDs, their types, models, and directory keys are defined in `channels_routing`.

## Processing stages

| Stage | What it does | Main output |
| --- | --- | --- |
| 2 | Detect 2D soma or TF boxes independently in each raw channel and tile | `1_2d_raw/<tile>_<channel>_result.csv` |
| 2.25 | Filter raw per-tile detections before channel alignment in pre_align | `2_2d_filtered/` |
| 2.5 | In `pre_align`, estimate per-tile channel shifts from filtered detections and write shifted CSVs | `3_2d_aligned/<tile>_offsets.json` and aligned CSVs |
| 2.6 | Optionally fuse two exposures of one logical channel, one Z slice at a time | `3_2d_aligned_fusion/` |
| 2.75 | Publish final filtered tile CSVs for Stage 3 | `4_2d_filtered/` |
| 2.8 | Optionally save area and intensity histograms | `1_2d_raw/histograms/` |
| 2.9 | Optionally solve tile positions and publish channel XMLs | Positions in `5_2d_global/tile_positions/`; one `xml_merging.xml` in each channel image directory |
| 3 | Place filtered boxes in global coordinates, link detections across Z, and colocalize channels | `5_2d_global/`, `6_3d_global/`, `7_colocalization/` |
| 4 | Save cell centroids and optional summary statistics | `7_colocalization/cell_centroids/` |

`stop_after_step` selects any named processing boundary or its stage number; `null` runs all steps. For example, `"detection"` (2) stops after raw detection, `"alignment"` (2.5) after saved channel offsets, `"alignment_qc"` (2.55) after optional QC, `"tile_positions"` (2.9) after XML publication, `"z_linking"` (3) after channel stitching/tracking, and `"colocalization"` (3.5) before exports. Disabled optional boundaries are rejected before processing. See [all steps and QC options](docs/alignment_qc.md). Completed CSV and PKL checkpoints are reused only when their provenance manifests match the source files and settings. Keep `runtime_config.json` with the results: it records the original run, later runs, model and code hashes, and coordinate settings.

Filtering has one path and no `stage_2_75_enabled` switch. In `pre_align`, raw detections are filtered once into `2_2d_filtered/` before channel alignment. The aligned single-channel CSVs are copied from `3_2d_aligned/` into `4_2d_filtered/` without a second filter; fused double-exposure CSVs are filtered when published. In `post_align`, raw detections are filtered directly into `4_2d_filtered/`.

Runs automatically validate and reuse completed checkpoints; `start_from_stage` is obsolete. Set `stop_after_step` to `null` or a later boundary to resume beyond a previous stop.

## Four-channel alignment in `pre_align`

The typical four-channel sample has two soma channels (`GFP`, `RFP`) and two TF channels (`Sox9`, `Olig2`). Stage 2.5 first Z-links each channel's detections within a tile, then estimates an integer `(dx, dy, dz)` shift for each channel. A positive shift is added to the filtered tile detection coordinates and to the displayed image placement. The shifts are saved per tile, so optical drift can vary across the sample.

`pre_align_params.reference_channel` is the **measurement reference** and must be an active soma channel. The non-reference soma channel is matched to it by voxel IoU. Soma-to-TF alignment is scored by nucleus containment inside soma boxes. `pre_align_params.tf_align_mode` controls how TF shifts are estimated:

| Mode | TF alignment |
| --- | --- |
| `chain` | Align additional TF channels to the first TF by voxel IoU, align that first TF to the reference soma by containment, then add the shifts. |
| `direct` | Align each TF channel independently to the reference soma by containment. This avoids relying on overlap between different TF populations. |
| `sequential_joint` | Requires active `GFP`/`RFP` soma and `Sox9`/`Olig2` TF channels, with `GFP` as the measurement reference. Match RFP to GFP first. Evaluate Sox9 against the combined GFP/RFP somata while preserving a better full-data GFP estimate. Evaluate Olig2 using soma, nearest-cell, and Sox9-derived candidates, then select the shift using joint evidence. Previously solved channel shifts stay fixed. |

The implementation is in [`src/core/point_cloud_aligner.py`](src/core/point_cloud_aligner.py). `3_2d_aligned/<tile>_measured_offsets.json` records the shifts in the measurement frame. The per-exposure aligned CSVs and `<tile>_offsets.json` in that directory use the **final frame** selected by `stitching_reference_channel`.

These two references may differ. If the measured raw-to-reference shift for channel `c` is `t_c` and the chosen final frame is `f`, the written shift is:

```text
s_c = t_c - t_f
s_f = (0, 0, 0)
aligned_detection_c = raw_detection_c + s_c
```

For example, the example detection config measures alignment relative to GFP but selects RFP as the final global frame. When the integrated solver is enabled, `stitching_reference_channel` chooses the tile-position and final global frame; it may differ from `pre_align_params.reference_channel`. Stage 2.5 rebases the measured offsets into the tile-position frame. The first active channel in `channels_routing` supplies the tile-enumeration anchor and, when no XML path is explicit, the XML lookup directory; it does not automatically determine either reference.

For a double-exposure channel, Stage 2 detects both exposures. Stage 2.5 gives the second exposure the primary channel's shift, and Stage 2.6 fuses matching 2D detections before filtering. Subsequent stages treat them as one logical channel.

## Solve tile positions from detections

[`src/core/solve_tile_positions.py`](src/core/solve_tile_positions.py) is the global position solver used by optional pipeline Stage 2.9 and standalone runs. It reads filtered, unaligned `2_2d_filtered/` CSVs in pre_align mode, matches detections from the **same channel** across neighboring tile overlaps, and uses those measured seam displacements to solve tile positions. Tile names provide nominal stage-coordinate priors. The default `joint` model fits shared tile positions plus a smooth channel-dependent displacement field. Cross-channel data estimates constant offsets; local per-tile refinement is enabled by default. This geometry step does not use TeraStitcher displacement estimates.

After Stage 2 raw detections exist, run, for example:

```bash
python src/core/solve_tile_positions.py \
    --sample /path/to/brain_sample \
    --config config/config.json \
    --workers 8
```

The default output directory is `<results_dir>/5_2d_global/tile_positions/`:

| File | Contents |
| --- | --- |
| `seams.csv` | Measured neighboring-tile displacements and match quality |
| `tile_positions.csv` | Shared and per-channel tile positions, alignment fields, refinement, and `s_<channel>_<axis>` shifts into the selected frame |
| `solution.json` | Model coefficients, constant-offset provenance, and diagnostics |
| `report.txt` | Human-readable solver summary |

`--ref` chooses the alignment measurement reference; `--frame` chooses the final coordinate frame. By default these come from `pre_align_params.reference_channel` and `stitching_reference_channel`. `--write-aligned` optionally creates pipeline-style aligned CSVs and offsets in a **separate** `3_2d_aligned_solved/` directory; it does not automatically replace Stage 2.5 output. `--write-xml` writes `xml_merging_<channel>.xml` in the report directory. `--xml-into-channel-dirs` also publishes each result as `xml_merging.xml` in its original channel image directory. Standalone XML export requires an XML template; integrated Stage 2.9 generates XML without one.

In integrated mode, Stage 2.9 reads `2_2d_filtered/` and reuses Stage 2.5 offsets. It writes one `xml_merging.xml` into each original channel image directory; `stacks_dir` and `mdata_bin` use the corresponding `Y:/Fengyi/...` path on the shared filesystem. Stage 3 loads the solved reference-channel XML automatically; `paths.pATHXML` is not needed. Cell coordinates combine frame tile positions with rebased channel shifts. Per-channel image XMLs keep seam-derived geometry plus global channel translation; local cell-alignment residuals are not applied to image tiles. Changed geometry is rejected while global checkpoints exist. The summary report is disabled by default; set `generate_analysis_report: true` to write `7_colocalization/global_summary_statistics.csv`. Cell centroids are written regardless of this setting.

## Global coordinates and deduplication

When integrated solving is enabled, Stage 3 loads the generated frame XML automatically. Otherwise, [`scripts/run_inference.py`](scripts/run_inference.py) currently loads the final-frame geometry from `paths.pATHXML`. If that path is unset, it tries `xml_merging.xml` and then `xml_import.xml` in the first active channel's directory. In manual XML mode, set `paths.pATHXML` to the geometry that matches the run; a stale channel XML changes the global coordinates. A named `xml_merging_<channel>.xml` is checked against `stitching_reference_channel`.

For a tile with XML values `ABS_H`, `ABS_V`, and `ABS_D`, the pipeline normalizes positions as follows. Local detection Z is one-based:

```text
P_x = ABS_H - min_tile(ABS_H)
P_y = ABS_V - min_tile(ABS_V)
P_z = max_tile(ABS_D) - ABS_D

x_global = x_raw + s_x + P_x
y_global = y_raw + s_y + P_y
z_global = z_raw + s_z - P_z
```

All four channels' saved global detections use the **same final frame geometry**. The source image channel used for a whole-brain mosaic does not by itself select the detection coordinate frame. For tile viewing, `CoordinateContext` reverses the corresponding frame position: `x_local = x_global - P_x`, `y_local = y_global - P_y`, and `z_local_0based = z_global + P_z - 1`.

Stage 3 performs several distinct kinds of overlap handling:

1. [`combine_predictions()`](src/core/stitcher.py) converts filtered tile detections to global positions. Tile positions alone do not make the two copies of an overlap cell coincide: the residual drifts with Z, differs between channels, and no per-tile translation removes it everywhere. Before Stage 3, [`seam_offsets.py`](src/core/seam_offsets.py) (Stage 2.97) therefore measures, for each channel, seam, and 50-layer Z segment, the offset (dx, dy, dz) between the two tiles' copies. Like channel alignment, it starts from the nominal grid (`pre_align_params.tile_overlap_pct`, default 15 %, z shift 0), takes the overlap volume of the segment, finds the coarse peak of the 3D FFT cross-correlation of the two tiles' box occupancy grids (within ±160 px and ±10 layers; the seam's segments first vote a common centre, then each segment searches ±50 px around it), and refines it at 1 px / 1 layer by maximising the box IoU of the two volumes. A segment counts as measured with at least 20 matched box pairs, a peak at least 6 robust SDs above the correlation background, and no jump of more than 15 px from its neighbouring segments. Other segments fall back to the frame channel's offset plus this channel's constant difference on the seam, then to the nearest measured segment. The table (offset relative to the XML placement, plus the shift from the nominal guess) is written to `5_2d_global/seam_offsets/seam_offsets.csv`. In an overlap, a later tile's box is compared with all of the already stitched neighbour's boxes on that layer, glia and neuron alike, after subtracting that offset. It is a duplicate when IoU > 0.4 or IoMin > 0.6, and the rejected ID, winner ID, and IoU go to the stitch decisions CSV. When a glia box duplicates a kept neuron box, the kept box takes the glia class (glia priority) and keeps its coordinates; this is recorded as `relabelled`. An unmatched overlap box is moved by the same offset into the neighbour's frame, so the slices of one cell stay together for Z-Link. Boxes outside overlaps keep their tile-position coordinates. Set `seam_dedup.enabled: false` for the previous rule (same Z slice, same cell type, IoU > 0.4, no offset); the measurement options are listed in `DEFAULT_PARAMS`.
2. [`run_z_linker()`](src/core/z_linker.py) links same-channel boxes across Z using one-to-one XY IoU matching. A track becomes one 3D cell, with a representative box at the median Z. `z_linker.soma` and `z_linker.tf` provide separate IoU, minimum-layer, maximum-span, and gap settings. With `min_z_layers: 1`, isolated single-slice detections remain.
3. [`match_soma_3d_iou()`](src/core/stitcher.py) matches soma cells across channels using 3D IoU or IoMin. Each matched pair becomes the axis-aligned union of its source 3D bounding boxes (minimum lower and maximum upper X/Y/Z coordinates); its center is recomputed from that union. A later neuron/glia overlap pass gives glia priority. Sox9 and Olig2 nuclei are then assigned independently to the same merged soma geometry. The final `coloc_result.csv` contains soma cells with their marker combinations and channel positivity status.

`6_3d_global/<channel>_3d_tracked.csv` contains one representative row per Z-linked cell; the adjacent PKL holds its per-Z boxes and 3D extent. `7_colocalization/coloc_result.csv` contains the cross-channel soma result.

**Configuration fields to treat carefully:** `ENABLE_Z_LINKER` and `detection_params.cross_tile_iomin_thresh` are present in some configs, but the current Python pipeline does not read them. Setting either one does not change Stage 3 behavior. The current code also does not read the solver's `tile_positions.csv` for global conversion.

Changing alignment references or stitching frame geometry after global checkpoints exist requires a fresh result directory or regeneration of the affected checkpoints. Changes to filtered CSVs or Z-link settings invalidate the Stage 3 and Stage 4 manifests and trigger their rebuild. The exact stitching XML file is hashed in both manifests. Changing model content or detection settings while raw CSVs exist is rejected because those raw boxes must be recomputed first.

## Visualize results

Run `python src/utils/visualize.py` to open the interactive launcher. Select a
sample and click **Choose** to scan its tiles; no sample is scanned on startup.
Select one or more tiles, adjust Z range, annotation/crop paths, and display
options, then click **Open selected tiles**. Tiles retain their zero-based
list numbers in a spatial row/column grid; click grid numbers or list entries to
select multiple tiles. Drag the divider between the sample/tile column and the
settings panel to adjust their widths; the sample and tile panels share one width.
**Start with images only** is enabled by default: Napari opens TIFF layers
visible and all detection, point, and overlap overlays hidden. Turn result
layers on in Napari as needed. In a global view, image layers from every
selected tile appear together in the layer list. Disable this option to
restore the configured initial visibility of overlays.
The **Full config** tab has an editable parameter tree for every setting, including sample paths,
channel routing, colors, and filters. Its JSON page also allows adding or
removing fields; click **Apply JSON** before selecting tiles after changing a
sample path. **Save config as** writes a new JSON file; opening a viewer uses
a temporary config and leaves the source config untouched.

For presentation videos, use the **Video export** dock in any viewer mode.
Switch to 2D XY view, choose visible image channels and detection layers, and
adjust contrast and zoom. Set **Start slice**, **End slice (inclusive)**,
**Slice step** (1 includes every slice), and **Frames / second**, then click
**Export video...** to save MP4 (or AVI if the MP4 encoder is unavailable).
Indices match the zero-based Napari Z slider; they are relative to its loaded
range, while the optional video label shows the displayed world Z coordinate.
For 50 loaded slices, export 0 through 49 at 10 FPS for a five-second movie.
Reverse sweeps are supported by setting start greater than end.
Only the canvas is recorded, preserving visible channels, detection boxes,
colors, contrast, and zoom. Export once with boxes hidden for raw cells, then
again with result layers visible for a matching detection movie. Keep the
view and window size unchanged during export. **Cancel** discards the partial
movie; completion/cancellation restores the original slice. Existing files
are replaced only after a successful export. Resolution follows the canvas
size. Optional config defaults: `"video_export": {"fps": 10,
"output_dir": "exports/videos"}` (paths relative to the working directory).

`src/utils/visualize.py` reads `config/vis_config.json` by default. In
`2d` mode, **2D source** selects the saved pipeline output explicitly:

| Source | Saved directory | Image placement |
| --- | --- | --- |
| `raw` | `1_2d_raw` | Unshifted |
| `filtered` | `2_2d_filtered` | Unshifted |
| `aligned` | `3_2d_aligned` | Saved channel offsets |
| `aligned_filtered` | `4_2d_filtered` | Saved channel offsets |

`raw` and `filtered` work before alignment and do not require offsets.
These source names now follow the numbered pipeline stages: old configs using
`raw` for Stage 3 or `filtered` for Stage 4 should use `aligned` or
`aligned_filtered` respectively. The viewer reads saved CSVs each time it opens;
refiltering Stage 2 does not refresh existing Stage 3 or Stage 4 outputs.
 In
`prealign` mode, the raw and filtered 2D checkboxes independently control
additional overlays and can both be enabled. The launcher shows these controls
only in their applicable modes. To use the original command-line flow, add
`--direct`. Passing `--mode` or `--2d-source` also keeps the command-line
flow.


| Mode | Displays | Geometry |
| --- | --- | --- |
| 2d | Tile-local saved 2D detections and shifted images | No XML needed |
| prealign | Saved tile 2D, stitched 2D, per-channel 3D, and Stage 4 results | Uses runtime_config.json, saved offsets, and the final-frame XML |
| post | Legacy single-tile saved-result view | Uses the XML selected in visualization config |

The prealign view performs no Z linking, channel matching, or detection
filtering. It reads the run's channel order and final coordinate frame from
the result directory's runtime_config.json. Visualization sample paths locate
the TIFFs and results on the current machine. If the final XML is not
available yet, the local view shows saved tile 2D stages only. Missing later
checkpoints are reported and never calculated by the GUI.

Set view_space to local to view each selected tile in final-frame tile
coordinates. Set it to global to place all selected tiles in one viewer on
the final-frame XML axes. The global view loads selected tile images and
result rows intersecting their footprints and displayed Z range.
global_z_start may set the global zero-based first slice; otherwise it is
derived from the first selected tile and z_start.

The saved Stage 3 CSV contains a summary box at the track's representative
Z. Shift-click its layer to load that channel's saved PKL and show the
track's actual per-Z boxes. The PKL is loaded only on demand and may take
time for dense channels. Stage 4 CSV stores only one representative-Z box
per cell. Stage 4 layers show exact marker combinations; each cell appears
in one combination layer. Clicking a Stage 4 box reports its saved row
without inferring a new pairing.

### Per-channel coordinates in colocalization output

New Stage 4 runs write three linked files under `7_colocalization/`:

- `coloc_result.csv`: one row per soma, with a stable `coloc_id`, merged 3D
  `cx,cy,cz,x1_3d,y1_3d,x2_3d,y2_3d,z_min,z_max,bounds_method`, and a
  `source_3d` JSON object keyed by every matched channel ID. For matched soma
  channels, the merged bounds are their 3D bounding-box union, and the legacy
  `x1,y1,x2,y2` display box is its XY projection at the rounded center Z.
  Single-channel somas retain their representative-Z display box. The CSV also
  records `soma_positive_channels`, `tf_positive_channels` (JSON arrays),
  unique-channel counts, and `soma_status`/`tf_status` as `negative`,
  `single_positive`, `double_positive`, or `multi_positive`. TF channels are
  assigned independently; double positive means both markers were assigned to
  the soma, not necessarily that both were seen in the same nucleus. Each
  channel in `source_3d` contains a list so multiple matched TF tracks remain.
- `coloc_source_3d.csv`: one row per matched source track with its original
  Stage 3 center (`cx,cy,cz`) and 3D bounds
  (`x1_3d,y1_3d,x2_3d,y2_3d,z_min,z_max`).
- `coloc_source_boxes.csv`: each source track's exact per-Z 2D boxes and detection IDs.

Join the flat files to the main result on `coloc_id`; join the two source
files on `coloc_id,source_track`. All coordinates use the saved, aligned
global frame. Z values are one-based, as in the pipeline CSV files. These
coordinates are the individual Stage 3 tracks before colocalization; they
are not raw TIFF tile coordinates. On the next pipeline run, a Stage 4 checkpoint lacking these fields is
rebuilt from the saved channel tracks.

### Provenance files and coordinate definitions

| Stage | Files | Key retained information |
| --- | --- | --- |
| Raw detection | `1_2d_raw/<tile>_<channel>_result.csv`, `_inputs.json` | Stable `detection_id`, original TIFF path, raw slice/Z, score and intensity definitions; TIFF size and modification time, output hash, and processed/missing/unreadable status per slice. |
| YOLO / StarDist detail | `1_2d_raw/*_candidates.csv`, `*_instances.csv` | Every post-model YOLO window candidate with patch origin, kept/suppressed decision, winner ID and IoU; StarDist label, mask area, centroid and polygon vertices when supplied by the model. |
| Filtering | `2_2d_filtered/` and `4_2d_filtered/` `*_result.csv`, `*_rejected.csv`, `*_filter_manifest.json` | Accepted IDs are preserved; rejected rows retain their first failing filter step in `rejection_reason`; containment NMS also records winner ID, IoMin, and threshold. Pre-aligned single channels have an empty Stage 2.75 rejection file because their filtering happened earlier. |
| Alignment and fusion | `3_2d_aligned/*_result.csv`, `*_alignment_manifest.json`; `3_2d_aligned_fusion/*_result.csv`, `*_fusion_manifest.json`, `fusion_summary.csv` | Aligned rows retain raw slice/Z and TIFF path. Fusion rows retain both parent IDs, winning source ID, fusion IoU, and the winning source image. |
| Global stitching | `5_2d_global/<channel>_2d_global.csv`, `*_stitch_decisions.csv` | Accepted detection ID and exact source tile/slice; cross-tile overlap rejections with competing ID and IoU. |
| Z linking | `6_3d_global/<channel>_3d_tracked.csv`, `*_track_members.csv`, `*_track_rejections.csv`, `*_stage3_manifest.json` | Track ID, exact member detections, chosen representative Z, observed XY envelope, and tracks rejected by `min_z_layers`. |
| Colocalization | `7_colocalization/coloc_result.csv`, `coloc_source_3d.csv`, `coloc_source_boxes.csv`, `coloc_match_evidence.csv`, `coloc_decisions.csv`, `_provenance_manifest.json` | Stable cell ID, all individual channel tracks and boxes, accepted match measurements, and cross-class/TF exclusion decisions. |

`detection_id` links raw, filtered, aligned, fused, global and track-member rows. A fused row has its own ID; `parent_detection_ids` links to both exposures. `track_id` links track summaries to their member detections. `coloc_id` links the final cell to every participating channel track. `source_3d` is a JSON map from channel ID to a list, preserving multiple matched TF tracks from one channel. Each saved match measurement appears in `coloc_match_evidence.csv`.

YOLO results made before 2026-12-13 contain too many somas in the last 128 px of every tile (right and bottom edge), from a redundant narrow inference window that `src/core/patch_grid.py` no longer creates. `python -m src.core.narrow_patch_fix --config <config>` reports the effect; `--apply` rebuilds the raw YOLO files from the saved candidates without a GPU, archives the old and downstream results, and the pipeline is then rerun with `--require-detection-done`.

Raw boxes and `raw_z` use the original tile image frame. Aligned tile boxes use the stitching-reference tile frame. Global 2D, 3D and colocalization boxes use the final global frame. Pixel coordinates are zero-origin; slice Z is one-based. `source_trace_status` distinguishes an exact center-Z source member, a representative source member, and a merged soma union whose displayed XY box has no single source detection. The exported physical center coordinates use `cx_um = cx * xy_resolution_um`, `cy_um = cy * xy_resolution_um`, and `cz_um = (cz - 1) * z_resolution_um`. They are relative to the global pixel/slice origin, not an anatomical atlas origin. In individual Stage 3/source-track rows, `x1_3d...y2_3d` are the representative-centered matching volume and `observed_x1...y2` are the measured per-Z envelope. In a merged Stage 4 row, `x1_3d...y2_3d` are the union of the source matching volumes.

Manifests are completion markers with input signatures and output SHA256 hashes. Newly written raw, alignment, Stage 3 and Stage 4 checkpoints are validated on resume. Legacy files without the required source fields can be read, but missing TIFF provenance or original track members cannot be reconstructed from a summary box. New Stage 3 runs rebuild legacy global/track checkpoints from available filtered CSVs. Keep all linked files together when moving result directories; absolute paths in manifests reflect their original location.

    python src/utils/visualize.py --config config/vis_config.json --mode prealign

## Channel alignment sensitivity evaluation

The T70 settings are also versioned in `config_example/align_validation.example.json`;
copy that file to `config/EGFR/2/align_validation_t70.json` on a fresh checkout.

Reuse saved detections and offsets; this command runs on CPU and does not rerun
inference or alignment:

```bash
python src/utils/validate_align_shifts.py \
  --sample /rsstu/users/a/agrinba/DeepDesign/Fengyi/EGFR_brain/T70/detection_results3 \
  --eval-config config/EGFR/2/align_validation_t70.json
```

Pass the actual results directory explicitly (`detection_results2`,
`detection_results3`, etc.). The script prefers its `runtime_config.json` and
`3_2d_aligned/_align_settings.json`; `--config` supplies the original inference
config only when the runtime config is missing. Original TIFF directories are
only needed for legacy results without `1_2d_raw/*_inputs.json` slice manifests.
On another machine, the fallback also checks the sibling channel folder
(e.g. `<sample>/640nm`). Missing/unprocessed slices are excluded; Z-downsampled
detections are rejected.

The T70 evaluation config selects 10 random eligible tiles, one 80 µm Z window
per tile (10 slices at 8 µm spacing), and the full common valid XY interior.
Each channel receives its saved final offset; GFP is only the fixed channel
for the three pairwise comparisons. X/Y scans span ±30 px in 2 px steps;
Z spans ±5 slices in single-slice steps. All source detections are available
before cropping, so cells can enter the fixed window during a shift.
The common interior excludes image boundaries that would lack real source
data for any scan point or the unaligned baseline; exact bounds are saved.

Use the same config for every Z window length: set
`sampling.z_size_slices` to the number of slices (10 = 80 um, 30 = 240 um
at 8 um spacing). The example exposes this parameter directly; no separate
center/240 um config is needed.

For all completed tiles with a central 30-slice window, edit that same config:

```json
{
  "sampling": {
    "tile_selection": "all",
    "z_selection": "center",
    "z_size_slices": 30,
    "regions_per_tile": 1,
    "held_out": false,
    "min_cells": 0
  }
}
```

This is a partial settings example; retain the remaining fields in the config.
The center is determined from common valid image-slice support after allowing
for offsets, the whole scan, and the unaligned baseline. Windows are not moved
to find stronger signal. Sparse and empty tiles are kept; both-empty IoU is
undefined, while one-empty IoU is zero. Central sampling may overlap the data
used to solve offsets, so it measures sensitivity rather than independent
held-out accuracy. For held-out evaluation, keep `z_selection="random"`
and `held_out=true`.

Set `output.dir` to a different name when retaining results from another
sampling setup. Per-tile checkpoints under `tile_curves/` and `progress.json`
are written as tiles finish. Aggregated curves report both `n_tiles` and
`n_defined_tiles`.

Set `output.per_tile_plots=true` to also save each tile's channel-by-axis
PNG/PDF under `tile_plots/`; `tile_plots/index.csv` maps tiles to images.
Replot existing tables without repeating the analysis:

```bash
python src/utils/validate_align_shifts.py \
  --sample /rsstu/users/a/agrinba/DeepDesign/Fengyi/EGFR_brain/T70/detection_results3 \
  --eval-config config/EGFR/2/align_validation_t70.json \
  --plot-only --per-tile-plots
```

The unaligned baseline applies GFP's saved offset to both raw channels,
preserving their original relative positions in the final evaluation frame.
The main metric is binary occupancy IoU of z-linked detection boxes using
the alignment rasterizer, including inferred Z extent for single-slice cells.
It is not an image-intensity or instance-segmentation metric. TF containment
is retained as an auxiliary metric in the per-tile summary. Sox9/Olig2 were
optimized with joint references, so their pairwise IoU peak need not be at zero.

Edit `sampling.z_size_slices`, sample size, scan ranges, channels, or output
formats in the evaluation JSON. CLI options override the JSON, for example
`--z-size 30 --n-tiles 5 --workers 2`. For physical-depth input, set
`z_size_slices=null` and provide `z_depth_um`, or use `--z-depth-um 160`.
A non-null `z_size_slices` takes precedence over JSON `z_depth_um`; the CLI
`--z-depth-um` clears that slice override. `--xy-size` selects a smaller square crop. `--no-plots` saves
all tables without importing matplotlib.

By default the complete inverse-mapped scan/baseline source windows must lie
outside the solver's raw Z window plus a cell-span guard and inferred-volume padding. Ineligible tiles are
replaced in deterministic random order. If 10 eligible tiles cannot be found,
partial tables and the sampling manifest are saved and the command exits with
an error. Set `sampling.held_out=false` for in-window sensitivity evaluation,
or explicitly set `insufficient_depth_policy="allow_in_window"` to permit a
marked fallback. No fallback occurs silently.

Outputs default to `<results>/alignment_validation/`:

- `sampling.json`: resolved settings, candidate/selected tiles, rejected reasons,
  exact windows, processed-slice sources and completion status.
- `<sample>_curves.csv`: per-window intersection, union, IoU, baseline and offsets.
- `<sample>_pooled_curves.csv`: sum(intersection)/sum(union), equal-tile mean and SD.
- `<sample>_summary.csv`, `<sample>_pooled_summary.csv`: aligned/unaligned values,
  absolute and relative improvement, peak location and half-widths.
- `<sample>_alignment_sensitivity.png/pdf`: channel rows × X/Y/Z columns;
  thin tile curves, thick pooled curve, zero marker and unaligned baseline.

Relative improvement is a fraction (1 means 100%) and is undefined for a zero
baseline. Empty-union IoU is undefined. Pooled IoU describes the sampled tile
windows; overlapping tiles are not deduplicated into a whole-brain estimate.
Tables are saved before plotting so they remain available if matplotlib fails.


## Code map

- [`scripts/run_inference.py`](scripts/run_inference.py): pipeline orchestration, checkpoints, and global frame selection.
- [`src/core/point_cloud_aligner.py`](src/core/point_cloud_aligner.py): per-tile pre-alignment and four-channel shift modes.
- [`src/core/solve_tile_positions.py`](src/core/solve_tile_positions.py): detection-based seam measurement and global tile position solving.
- [`src/core/stitch_raw_tiles.py`](src/core/stitch_raw_tiles.py): optional raw-image mosaics on a shared channel canvas.
- [`src/core/align_stitched_channels.py`](src/core/align_stitched_channels.py): align previously stitched channel images.
- [`src/core/channel_stage3.py`](src/core/channel_stage3.py): per-channel global 2D construction and Z-link calls.
- [`src/core/seam_offsets.py`](src/core/seam_offsets.py): per-seam, per-Z-segment residual offsets used for overlap deduplication.
- [`src/core/z_linker.py`](src/core/z_linker.py): across-Z tracking.
- [`src/core/stitcher.py`](src/core/stitcher.py): overlap handling, soma matching, and TF annotation.
- [`src/utils/coordinate_context.py`](src/utils/coordinate_context.py): global-to-tile visualization coordinates.
- [`src/utils/visualize.py`](src/utils/visualize.py): napari tile viewer.

Legacy `post_align` and XML comparison tools remain in the repository for older datasets. The workflow above describes the current `pre_align` path and its checked-in integration limits.


## Saved-output pipeline QC

Run the standalone QC without loading models or rebuilding checkpoints:

```bash
python src/utils/pipeline_qc.py --config config/qc_config.json --samples T4 T70
```

Copy [the generic config](config_example/pipeline_qc.example.json) for other samples.
QC reads each result's saved runtime settings, checks detection/filter/stitch/track/source/export
integrity, and writes JSON, Markdown, CSV, and SVG reports under the result's pipeline_qc directory.
The global_qc.py entry point also accepts this config and retains its old single-sample CLI.
Independent annotated ROI evaluation is available in compare_qc_gt.py with
[its config template](config_example/qc_ground_truth.example.json).
See [QC usage and publication validation](docs/pipeline_qc.md) for scope, GT formats,
path mappings, thresholds, and independent test-set design.

## Optional alignment sensitivity QC

Set `qc.alignment.enabled: true` or pass `--alignment-qc` to inference. The QC reads saved channel offsets and held-out detections/images; it writes RFP/soma voxel IoU and Sox9/Olig2 bright-region center sensitivity into `<results>/qc/alignment/`. Run it independently with `python -m src.qc.alignment --sample <results> --qc-config config_example/alignment_qc.example.json`. See [alignment QC and stop controls](docs/alignment_qc.md).

## Seam deduplication QC

After Stage 3 the pipeline runs a read-only check of the tile overlaps ([`stitch_dedup.py`](src/qc/stitch_dedup.py)); it is on by default (`qc.stitch_dedup.enabled: false` turns it off) and needs Stage 2.97 seam offsets. For each channel and seam it counts Z-linked cells whose members come mostly from one tile that coincide with a cell mostly from the other tile (centre within 5 px for nuclei, 10 px for soma, overlapping z ranges), minus a null count with one side moved by 30 px, as a percentage of the first tile's overlap cells. It also counts same-layer 2D pairs against the duplicates Stage 2.97 measured before deduplication, and the removed/relabelled boxes in the stitch decision CSVs. Results go to `<results>/qc/stitch_dedup/` (`summary.csv`, `seams.csv`, `segments_2d.csv`, `qc_report.md`); the per-channel numbers are also logged. For each channel, `images_per_channel` (default 10) review PNGs in `images/` show randomly sampled seams and z segments (fixed `image_seed`, so the same seams are drawn while the results are unchanged): tile A with tile B moved by the measured offset, the final boxes, and B's removed boxes (`qc_report.md` explains the panels). The tables are reused while the Stage 3 outputs and seam table are unchanged, and existing PNGs are skipped; when Stage 3 results change, the tables and images are rebuilt. Run it on saved results with `python -m src.qc.stitch_dedup <results>` (add `--path-map /rsstu/users/a/agrinba/DeepDesign Y:` on Windows).
