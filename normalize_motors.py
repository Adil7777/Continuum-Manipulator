#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Normalize the motor states ID0..ID3 for training (the same step as `y / 73.8` in the
TensegrityWithLinearlyActuatedStruts notebooks, where 73.8 mm was the actuator stroke).

    python3 normalize_motors.py CombinedMotorStatesPosition.csv
      -> CombinedMotorStatesPosition_norm.csv    every column of the input + ID0_norm … ID3_norm
      -> CombinedMotorStatesPosition_norm.json   the numbers needed to turn model outputs back into degrees

Default (--method range): angle -180…+180 deg -> 0…1
    norm = (deg + 180) / 360            back:  deg = norm * 360 - 180
  The same scale for every motor and every run, and it fits the Sigmoid output (0…1) of their network.
  (The motors stop at ±175 deg; 180 leaves a small margin, so no value sits exactly on 0 or 1.)
Other choices:
    --method minmax    each motor's own min…max in this file -> 0…1 (changes from run to run)
    --method zscore    (deg - mean) / std  (not for a Sigmoid output)
    --xyz              also add X_norm, Y_norm, Z_norm = (x - mean) / std, as their notebooks do for X, Y, Z
Rows whose X, Y, Z are an exact repeat of the row before (OptiTrack had stopped or lost the marker) are dropped;
--keep-all keeps them.

From your own code (e.g. after model.predict):
    from normalize_motors import denormalize
    degrees = denormalize(predictions, 'CombinedMotorStatesPosition_norm.json')
Only the Python standard library is used (works on Python 3.9).
"""
from __future__ import print_function, division

import argparse
import csv
import json
import math
import os
import re
import sys


def motor_columns(cols):
    """ID0_deg … ID3_deg (simple CSV) or id0_meas_deg … (full log / dataset), sorted by motor id"""
    found = []
    for c in cols:
        m = re.match(r'^(?:ID|id)(\d+)(?:_meas)?_deg$', c)
        if m:
            found.append((int(m.group(1)), c))
    return [c for _, c in sorted(found)]


def norm_name(col):
    return re.sub(r'(?:_meas)?_deg$', '', col).upper() + '_norm'


def fit(values, method, limit):
    """-> (offset, scale): norm = (value - offset) / scale,  value = norm * scale + offset"""
    if method == 'range':
        return -limit, 2.0 * limit
    if method == 'minmax':
        lo, hi = min(values), max(values)
        return lo, (hi - lo) or 1.0
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    return mean, std or 1.0


def _params(params):
    if isinstance(params, str):
        with open(params, encoding='utf-8') as fh:
            params = json.load(fh)
    cols = params['motors']
    return [params['columns'][c]['offset'] for c in cols], [params['columns'][c]['scale'] for c in cols]


def normalize(degrees, params):
    """degrees: one row [ID0, ID1, ID2, ID3] or a list of rows -> the same shape, normalized"""
    off, sc = _params(params)
    rows = degrees if degrees and isinstance(degrees[0], (list, tuple)) else [degrees]
    out = [[(float(v) - o) / s for v, o, s in zip(r, off, sc)] for r in rows]
    return out if rows is degrees else out[0]


def denormalize(norms, params):
    """model outputs (one row or a list of rows, also a numpy array) -> degrees"""
    off, sc = _params(params)
    norms = norms.tolist() if hasattr(norms, 'tolist') else norms
    rows = norms if norms and isinstance(norms[0], (list, tuple)) else [norms]
    out = [[float(v) * s + o for v, o, s in zip(r, off, sc)] for r in rows]
    return out if rows is norms else out[0]


def main():
    ap = argparse.ArgumentParser(description='normalize motor states ID0..ID3 (0…1) for training')
    ap.add_argument('csv', help='CSV with ID0_deg … ID3_deg (e.g. CombinedMotorStatesPosition.csv)')
    ap.add_argument('--method', choices=('range', 'minmax', 'zscore'), default='range',
                    help='range: -limit…+limit -> 0…1 (default); minmax: this file min…max -> 0…1; zscore')
    ap.add_argument('--limit', type=float, default=180.0, help='for --method range: ±limit deg -> 0…1 (180)')
    ap.add_argument('--xyz', action='store_true', help='also standardize X, Y, Z (as their notebooks do)')
    ap.add_argument('--keep-all', action='store_true', help='keep rows with frozen X, Y, Z')
    ap.add_argument('--out', default=None, help='output CSV (default: <input>_norm.csv)')
    a = ap.parse_args()

    with open(a.csv, encoding='utf-8-sig') as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        rows = list(rd)
    motors = motor_columns(cols)
    if not motors:
        raise SystemExit('No motor columns (ID0_deg … or id0_meas_deg …) in %s' % a.csv)
    xyz = [c for c in ('X', 'Y', 'Z') if c in cols]
    tcol = next((c for c in ('time_s', 'elapsed', 'unix') if c in cols), None)

    # drop rows with frozen X, Y, Z (an exact repeat of the previous row is not a new measurement)
    dropped = []
    if len(xyz) == 3 and not a.keep_all:
        keep, prev = [], None
        for r in rows:
            cur = tuple(r[c] for c in xyz)
            if prev is not None and cur == prev and all(v.strip() for v in cur):
                dropped.append(r)
            else:
                keep.append(r)
            prev = cur
        rows = keep

    # rows with every motor value present
    good = []
    for r in rows:
        try:
            if all(math.isfinite(float(r[c])) for c in motors):
                good.append(r)
        except (TypeError, ValueError):
            pass
    if not good:
        raise SystemExit('No rows with numbers in %s' % ', '.join(motors))
    bad = len(rows) - len(good)

    params = {'method': a.method, 'motors': motors, 'columns': {},
              'formula': 'norm = (deg - offset) / scale ;  deg = norm * scale + offset',
              'source': os.path.basename(a.csv)}
    if a.method == 'range':
        params['limit_deg'] = a.limit
    new_cols = []
    for c in motors:
        off, sc = fit([float(r[c]) for r in good], a.method, a.limit)
        params['columns'][c] = {'norm_column': norm_name(c), 'offset': off, 'scale': sc}
        new_cols.append((c, norm_name(c), off, sc))
    if a.xyz and len(xyz) == 3:
        for c in xyz:
            vals = [float(r[c]) for r in good if r[c].strip()]
            off, sc = fit(vals, 'zscore', a.limit)
            params['columns'][c] = {'norm_column': c + '_norm', 'offset': off, 'scale': sc}
            new_cols.append((c, c + '_norm', off, sc))

    out = a.out or os.path.splitext(a.csv)[0] + '_norm.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(cols + [n for _, n, _, _ in new_cols])
        for r in good:
            extra = []
            for c, _, off, sc in new_cols:
                v = r[c].strip()
                extra.append('%.6f' % ((float(v) - off) / sc) if v else '')
            w.writerow([r[c] for c in cols] + extra)
    params['rows_in'], params['rows_out'], params['rows_dropped_frozen_xyz'] = \
        len(good) + bad + len(dropped), len(good), len(dropped)
    jpath = os.path.splitext(out)[0] + '.json'
    with open(jpath, 'w', encoding='utf-8') as fh:
        json.dump(params, fh, indent=1)

    how = {'range': '-%g…+%g deg -> 0…1' % (a.limit, a.limit), 'minmax': 'min…max of this file -> 0…1',
           'zscore': '(deg - mean) / std'}[a.method]
    print('Method: %s (%s)' % (a.method, how))
    for c, n, off, sc in new_cols:
        vals = [float(r[c]) for r in good if r[c].strip()]
        lo, hi = min(vals), max(vals)
        unit = 'deg' if c in motors else ''
        print('  %-8s %9.3f … %8.3f %-3s ->  %-8s %7.4f … %.4f' % (c, lo, hi, unit, n, (lo - off) / sc, (hi - off) / sc))
    if dropped:
        when = (' (%s = %s … %s)' % (tcol, dropped[0][tcol], dropped[-1][tcol])) if tcol else ''
        print('Dropped %d rows with frozen X, Y, Z%s: OptiTrack had stopped or lost the marker.' % (len(dropped), when))
    if bad:
        print('Dropped %d rows with empty motor values.' % bad)
    print('Saved: %s (%d rows)  +  %s' % (out, len(good), jpath))
    if a.method == 'range':
        print('Back to degrees:  deg = norm * %g - %g' % (2 * a.limit, a.limit))
    else:
        print('Back to degrees:  deg = norm * scale + offset  (per motor, numbers in the .json)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
