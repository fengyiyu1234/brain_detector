"""Prepare a finished sample for a re-run from Stage 2.5 with nucleus_first alignment.

    python scripts/tsc/prepare_nucleus_first.py config/TSC2/config_TSC_FF6.json ...           # check only
    python scripts/tsc/prepare_nucleus_first.py --apply config/TSC2/config_TSC_FF6.json ...   # do it

Per config:
  1. Check the stitching-frame XML (<frame channel dir>/xml_merging.xml) is the one the
     existing Stage 3 used (its sha256 appears in the stage3 manifests). Tile positions are
     frozen at it, so cell coordinates stay in the frame the atlas registration used.
  2. Back up the config to <name>.before_nucleus_first.json (never overwritten) and edit it:
     pATHXML -> that XML, tile_position_params.enabled false, direct_stitching.enabled false,
     pre_align_params.nucleus_first true, z_linker.tf.nucleus_unit_match true.
  3. Move 3_2d_aligned ... 7_colocalization and qc into old_results_before_nucleus_first/
     (detection in 1_2d_raw / 2_2d_filtered is reused).
Then: sbatch -J <sample> --export=ALL,SAMPLE=<sample>,CONFIG=<config> scripts/tsc/rerun_nucleus_first_cpu.slurm
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.config.loader import load_config  # noqa: E402

DOWNSTREAM = ('3_2d_aligned', '3_2d_aligned_fusion', '4_2d_filtered', '5_2d_global',
              '6_3d_global', '7_colocalization', 'qc')
ARCHIVE = 'old_results_before_nucleus_first'


def _edit(text, xml):
    def sub(pattern, repl, what):
        new, n = re.subn(pattern, repl, text, count=1, flags=re.S)
        if n != 1:
            raise ValueError(f'could not edit {what}')
        return new

    text = sub(r'"pATHXML":\s*null,[^\n]*',
               f'"pATHXML":    "{xml}",   // 2026-12-11: tile positions frozen (nucleus_first re-run)',
               'pATHXML')
    text = sub(r'("tile_position_params":\s*\{\s*"enabled":\s*)true,[^\n]*',
               r'\1false,   // 2026-12-11: keep the solved positions in pATHXML', 'tile_position_params')
    text = sub(r'("direct_stitching":\s*\{\s*"enabled":\s*)true,[^\n]*',
               r'\1false,   // 2026-12-11: positions unchanged, stitched images exist', 'direct_stitching')
    text = sub(r'("n_workers":\s*\d+)',
               '"nucleus_first": true,   // 2026-12-11: Sox9<->Olig2 first, then nuclei->soma; depth-dependent xy\n'
               r'        \1', 'pre_align_params.n_workers')
    text = sub(r'("nucleus_iomin":\s*[0-9.]+,[^\n]*)',
               r'\1\n            "nucleus_unit_match": true, // 2026-12-11: one Sox9/Olig2 nucleus -> one soma',
               'z_linker.tf.nucleus_iomin')
    return text


def prepare(path, apply):
    cfg = load_config(path)
    if cfg.get('pre_align_params', {}).get('nucleus_first'):
        print(f'{path}: already set to nucleus_first, skipped')
        return
    frame = cfg['stitching_reference_channel']
    key = next(ch['dir_key'] for ch in cfg['channels_routing'] if ch['id'] == frame)
    xml = os.path.join(cfg['paths'][key], 'xml_merging.xml')
    result = cfg['paths']['pATHRESULT']
    digest = hashlib.sha256(open(xml, 'rb').read()).hexdigest()
    manifests = glob.glob(os.path.join(result, '6_3d_global', '*_stage3_manifest.json'))
    if not manifests or not all(digest in open(m, encoding='utf-8').read() for m in manifests):
        raise SystemExit(f'{path}: {xml} is not the XML the existing Stage 3 used; stop')
    with open(path, encoding='utf-8') as handle:
        edited = _edit(handle.read(), xml)
    present = [d for d in DOWNSTREAM if os.path.isdir(os.path.join(result, d))]
    print(f'{path}: frame {frame}, XML verified ({len(manifests)} manifests), archive {present}')
    if not apply:
        return
    backup = path.replace('.json', '.before_nucleus_first.json')
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(edited)
    check = load_config(path)
    assert check['pre_align_params']['nucleus_first'] and check['paths']['pATHXML'] == xml
    archive = os.path.join(result, ARCHIVE)
    os.makedirs(archive, exist_ok=False)
    for d in present:
        shutil.move(os.path.join(result, d), os.path.join(archive, d))
    for name in ('runtime_config.json', 'inference.log'):
        if os.path.exists(os.path.join(result, name)):
            shutil.copy2(os.path.join(result, name), archive)
    with open(os.path.join(archive, 'README.txt'), 'w', encoding='utf-8') as handle:
        handle.write('Archived 2026-12-11 before re-running Stage 2.5 onward with '
                     'pre_align_params.nucleus_first and z_linker.tf.nucleus_unit_match.\n'
                     f'Tile positions frozen at {xml} (sha256 {digest}).\n')
    print(f'  done: config backed up to {backup}, outputs moved to {archive}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('configs', nargs='+')
    ap.add_argument('--apply', action='store_true', help='edit configs and move outputs (default: check only)')
    args = ap.parse_args()
    for path in args.configs:
        prepare(path, args.apply)


if __name__ == '__main__':
    main()
