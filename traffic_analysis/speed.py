"""Estimate provisional along-lane speeds for calibrated, fixed-pose crossing tracks.

Results are reported in miles per hour (mph). Input PTS are local to each
clip. A crossing without a usable detector trajectory remains in speeds.csv.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from .measure import ROOT, read_rows, write_rows
except ImportError:  # Preserve direct-script invocation.
    from measure import ROOT, read_rows, write_rows


KM_PER_MILE = 1.609344


def to_mph(value):
    """Convert a published km/h value to mph, preserving missing values."""
    return value if value is None or value == "" else round(float(value) / KM_PER_MILE, 2)


def write_speed_rows(path, rows, fields):
    """Put each primary mph column before its existing km/h compatibility column."""
    speed_keys = {f: f.removesuffix("_kmh") + "_mph" for f in fields if f.endswith("_kmh")}
    columns = []
    for f in fields:
        if f in speed_keys:
            columns.append(speed_keys[f])
        columns.append(f)
    output = [dict(r, **{mph_key: to_mph(r.get(kmh_key, ""))
                         for kmh_key, mph_key in speed_keys.items()}) for r in rows]
    write_rows(path, output, columns)


DIAGNOSTICS = (
    "clip_id session track_id clip_t_s lane vehicle_class provisional_kmh eligibility_reason "
    "n_pts span_s min_y max_y max_gap_s median_score lane_drift_px max_lane_jump_px "
    "p90_residual_m max_residual_m fit_r2 fixed_260_330_kmh timing_method_difference_kmh "
    "anchor5px_span_sensitivity_pct"
).split()


def speed_position(y, model):
    return model["A_m"] + model["B_m_px"] / (y - model["h_px"])


def crossing_time(t, y, gate, max_gap=0.31):
    # Only observed endpoints or unique, short brackets; never extrapolate.
    if min(y) > gate or max(y) < gate:
        return None
    indices = np.flatnonzero((y[:-1] < gate) & (y[1:] >= gate))
    if y[0] == gate and not len(indices):
        return float(t[0])
    if len(indices) != 1:
        return None
    k = indices[0]
    if t[k + 1] - t[k] > max_gap:
        return None
    return float(t[k] + (gate-y[k]) / (y[k+1]-y[k]) * (t[k+1]-t[k]))


def robust_fit(t, s):
    # Median pairwise slope; pairs separated by >=0.25 s suppress frame-level box jitter.
    a, b = np.triu_indices(len(t), k=1)
    dt = t[b] - t[a]
    keep = dt >= 0.25 - 1e-6
    slope = float(np.median((s[b[keep]] - s[a[keep]]) / dt[keep]))
    intercept = np.median(s - slope*t)
    residual = s - (slope*t + intercept)
    denom = np.sum((s - s.mean())**2)
    return slope, residual, 1 - float(np.sum(residual**2)/denom) if denom else 0.0


def estimate(event, hits, pose, cal, geo, x_vp):
    row = {k: event.get(k, "") for k in DIAGNOSTICS[:6]}

    def reject(*reasons):
        row["eligibility_reason"] = "|".join(reasons)
        return row

    if not hits:
        return reject("no_detector_trajectory")
    if event["lane"] not in cal["applicable_lanes"]:
        return reject("outside_calibrated_lanes")
    if pose.get(event["clip_id"]) != "ok":
        return reject("unverified_camera_pose")
    yc = float(event["gate_y"])
    lo, hi = cal["valid_y_px"]
    crossing_t = float(event["clip_t_s"])
    local = sorted((h for h in hits if h["clip_id"] == event["clip_id"] and
                    abs(float(h["clip_t_s"]) - crossing_t) <= 2.0 and
                    lo <= float(h["y2"]) <= hi), key=lambda h: float(h["clip_t_s"]))
    n = len(local)
    row["n_pts"] = n
    if n < 2:
        return reject("insufficient_samples")
    boxes = np.array([[float(h[k]) for k in ("x1", "y1", "x2", "y2")] for h in local])
    t = np.array([float(h["clip_t_s"]) for h in local])
    x = (boxes[:,0] + boxes[:,2])/2
    y = boxes[:,3]
    dt = np.diff(t)
    if np.any(dt <= 0):
        return reject("nonincreasing_pts")
    span = float(t[-1] - t[0])
    score = np.median([float(h["score"]) for h in local])
    row.update(span_s=round(span,4), min_y=round(float(y.min()),2), max_y=round(float(y.max()),2),
               max_gap_s=round(float(dt.max()),4), median_score=round(float(score),3))
    flags = []
    if n < 6:
        flags.append("insufficient_samples")
    if span < 0.50 or np.ptp(y) < 65 or min(y) > yc-20 or max(y) < yc+25:
        flags.append("insufficient_gate_span")
    if max(dt) > 0.31:
        flags.append("temporal_gap")
    if np.any(boxes[:,0] <= 2) or np.any(boxes[:,2] >= geo["width"]-2) or np.any(boxes[:,1] <= 2):
        flags.append("clipped_box")
    if score < 0.22:
        flags.append("low_detection_confidence")
    if n < 3 or span < .25:
        return reject(*(flags or ["insufficient_samples"]))
    # Approximate gate x for a point on a longitudinal lane ray. The centerline controls
    # supply the longitudinal vanishing point; an 8 px edge buffer allows marking wear.
    model = cal["model"]
    x_gate = x_vp + (x-x_vp) * (yc-model["h_px"]) / (y-model["h_px"])
    lane_index = geo["lanes"].index(event["lane"])
    left, right = geo["gate_edges_x"][lane_index:lane_index+2]
    width = right-left
    drift = abs(float(np.median(x_gate[-3:]) - np.median(x_gate[:3])))
    jump = float(np.max(np.abs(np.diff(x_gate))))
    row.update(lane_drift_px=round(drift,2), max_lane_jump_px=round(jump,2))
    if np.any(x_gate < left-8) or np.any(x_gate > right+8) or drift > 0.48*width:
        flags.append("possible_lane_change")
    if jump > 0.42*width or np.min(np.diff(y)) < -7:
        flags.append("possible_track_switch")
    if not (y[0] < yc < y[-1]):
        flags.append("inconsistent_direction")
    if flags:
        return reject(*flags)
    s = speed_position(y, model)
    slope, residual, r2 = robust_fit(t-t[0], s)
    p90 = float(np.quantile(np.abs(residual),0.90))
    maximum = float(max(np.abs(residual)))
    row.update(p90_residual_m=round(p90,3), max_residual_m=round(maximum,3), fit_r2=round(r2,4))
    if slope <= 0 or p90 > 1.8 or maximum > 3 or r2 < 0.94:
        return reject("inconsistent_metric_trajectory")
    speed_kmh = slope*3.6
    ty0,ty1 = (crossing_time(t,y,v) for v in (260,330))
    if ty0 is not None and ty1 is not None and ty1>ty0:
        speed = 3.6*(speed_position(330,model)-speed_position(260,model))/(ty1-ty0)
        row["fixed_260_330_kmh"] = round(float(speed),2)
        row["timing_method_difference_kmh"] = round(abs(float(speed)-slope*3.6),2)
        if abs(speed-speed_kmh) > max(10.0, 0.10*speed_kmh):
            return reject("timing_methods_disagree")
    row.update(eligibility_reason="estimated", provisional_kmh=round(speed_kmh,2))
    # Site/model sensitivity, not a probability or an independently validated accuracy.
    shift_m = 5*abs(model["B_m_px"])*((y[0]-model["h_px"])**-2+(y[-1]-model["h_px"])**-2)
    row["anchor5px_span_sensitivity_pct"] = round(float(100*shift_m/(s[-1]-s[0])),2)
    return row


def manual_comparison(manual, rows, cal):
    model = cal["model"]
    output = []
    for m in manual:
        row = dict(clip_id=m["clip_id"], event_id=m["event_id"], manual_lane=m["lane"],
                   manual_gate_t_s=m["gate_t_sec"], manual_transit_s=m["transit_s"])
        dist = speed_position(float(m["exit_y"]),model)-speed_position(float(m["entry_y"]),model)
        dt = float(m["transit_s"])
        manual_kmh = 3.6*dist/dt
        # The recorded frame difference and PTS supply the actual local seconds/frame.
        dtime=2*float(m["reading_tolerance_frames_per_endpoint"])*dt/float(m["frame_delta"])
        row.update(distance_m=round(dist,3), manual_same_scale_kmh=round(manual_kmh,2),
                   manual_timing_low_kmh=round(3.6*dist/(dt+dtime),2),
                   manual_timing_high_kmh=round(3.6*dist/(dt-dtime),2))
        candidates=[e for e in rows if e["clip_id"]==m["clip_id"] and e["lane"]==m["lane"] and
                    abs(float(e["clip_t_s"])-float(m["gate_t_sec"]))<=0.45]
        if len(candidates)!=1:
            row["match_status"]="no_matching_crossing" if not candidates else "ambiguous_crossings"
        else:
            e=candidates[0]
            row.update(track_id=e["track_id"], automatic_gate_t_s=e["clip_t_s"],
                       match_status=e["eligibility_reason"])
            if e.get("provisional_kmh") is not None:
                row.update(automatic_kmh=e["provisional_kmh"],
                           automatic_minus_manual_kmh=round(e["provisional_kmh"]-manual_kmh,2),
                           automatic_fixed_260_330_kmh=e.get("fixed_260_330_kmh",""))
        output.append(row)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--crossings",type=Path,help="Crossing ledger, including motion-only additions when available")
    parser.add_argument("--camera-dir",type=Path,default=ROOT/"camera_403028")
    parser.add_argument("--manual",type=Path,default=ROOT/"validation"/"manual_transits_001.csv")
    parser.add_argument("--skip-manual",action="store_true",help="No independent hand timings exist for this window")
    args=parser.parse_args()
    cal=json.loads((args.camera_dir/"calibration.json").read_text(encoding="utf-8-sig"))
    geo=json.loads((args.camera_dir/"geometry.json").read_text(encoding="utf-8-sig"))
    controls=cal["video_controls"]
    xcoef=np.polyfit([p["y_px"] for p in controls],[p["x_px"] for p in controls],1)
    x_vp=float(np.polyval(xcoef,cal["model"]["h_px"]))
    observations=defaultdict(list)
    for r in read_rows(args.results/"crossing_tracks.csv.gz"):
        observations[(r["session"],r["track_id"])].append(r)
    pose={r["clip_id"]:r["pose_status"] for r in read_rows(args.results/"pose_checks.csv")}
    events=read_rows(args.crossings or (args.results/"crossings.csv"))
    rows=[estimate(e,observations.get((e["session"],e.get("track_id",""))),pose,cal,geo,x_vp) for e in events]
    write_speed_rows(args.results/"speeds.csv",rows,DIAGNOSTICS)
    if not args.skip_manual:
        compare=manual_comparison(read_rows(args.manual),rows,cal)
        fields="clip_id event_id manual_lane manual_gate_t_s manual_transit_s distance_m manual_same_scale_kmh manual_timing_low_kmh manual_timing_high_kmh match_status track_id automatic_gate_t_s automatic_kmh automatic_minus_manual_kmh automatic_fixed_260_330_kmh".split()
        write_speed_rows(args.results/"speed_manual_comparison.csv",compare,fields)
    summaries=[]
    for label in cal["applicable_lanes"]+["L3+L4"]:
        selected=[e for e in rows if e["lane"]==label or (label=="L3+L4" and e["lane"] in cal["applicable_lanes"])]
        good=[e for e in selected if e["eligibility_reason"]=="estimated"]
        v=np.array([e["provisional_kmh"] for e in good])
        df=np.array([e["timing_method_difference_kmh"] for e in good if "timing_method_difference_kmh" in e])
        px=np.array([e["anchor5px_span_sensitivity_pct"] for e in good])
        summary=dict(lane=label, crossings=len(selected), estimated=len(good),
                     fixed_gate_comparisons=len(df))
        if len(v):
            for key,q in (("min_kmh",0),("p10_kmh",.1),("median_kmh",.5),("p90_kmh",.9),("max_kmh",1)):
                summary[key]=round(float(np.quantile(v,q)),2)
            summary["p90_anchor5px_span_sensitivity_pct"]=round(float(np.quantile(px,.9)),2)
        if len(df):
            summary["median_timing_method_difference_kmh"]=round(float(np.median(df)),2)
            summary["p90_timing_method_difference_kmh"]=round(float(np.quantile(df,.9)),2)
        summaries.append(summary)
    fields="lane crossings estimated min_kmh p10_kmh median_kmh p90_kmh max_kmh fixed_gate_comparisons median_timing_method_difference_kmh p90_timing_method_difference_kmh p90_anchor5px_span_sensitivity_pct".split()
    write_speed_rows(args.results/"speed_summary.csv",summaries,fields)
    for s in summaries:
        print(s["lane"], "eligible", s["estimated"], "/", s["crossings"],
              "median mph", to_mph(s.get("median_kmh")))
    print(Counter(e["eligibility_reason"].split("|")[0] for e in rows))


if __name__=="__main__":
    main()
