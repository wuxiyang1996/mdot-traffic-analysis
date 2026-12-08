"""One bounded MDOT HLS window through the 403028 detector/tracker.

Run in the environment documented in DETECTION.md. A positional video runs the
full local replay with fusion and provisional speed estimates. Camera-pose
review suppresses measurements when the calibrated view cannot be verified.
"""
import argparse
from collections import Counter
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import av
import imageio_ffmpeg

from check_pose import background, check_backgrounds, unmeasured_pose
from measure import CAMERA, ROOT, read_rows, write_rows
from speed import to_mph


CATALOG = "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do"
OFFICIAL = f"https://chart.maryland.gov/Video/GetVideo/{CAMERA}"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def fetch(url):
    # curl uses the native Windows trust store for this public HTTPS feed.
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is required to receive the public HLS feed")
    return subprocess.check_output([curl,"--fail","--silent","--show-error","--location",
                                    "--connect-timeout","5","--max-time","12",url])


def media_segments(text):
    sequence = None
    duration = None
    discont = False
    records = []
    for line in text.splitlines():
        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            sequence=int(line.split(":",1)[1])
        elif line.startswith("#EXTINF:"):
            duration=float(line.split(":",1)[1].split(",")[0])
        elif line=="#EXT-X-DISCONTINUITY":
            discont=True
        elif line and not line.startswith("#") and sequence is not None and duration is not None:
            records.append((sequence,duration,line,discont))
            sequence+=1
            duration=None
            discont=False
    if not records:
        raise ValueError("No live media segments in HLS playlist")
    return records


def capture(folder, seconds, receipt):
    camera=next(x for x in json.loads(fetch(CATALOG))["data"] if x["id"]==CAMERA)
    master=f"https://{camera['cctvIp']}/rtplive/{CAMERA}/playlist.m3u8"
    receipt.update(hls_master=master, official_location=camera["description"])
    primary=fetch(master).decode("utf-8-sig")
    variant=next(x for x in primary.splitlines() if x and not x.startswith("#"))
    variant_url=urljoin(master,variant)
    ts=folder/"window.ts"
    start=time.monotonic()
    total=0.0
    last=None
    seen_hashes=set()
    with ts.open("wb") as target:
        while total+0.02<seconds and time.monotonic()-start<seconds+50:
            entries=media_segments(fetch(variant_url).decode("utf-8-sig"))
            if last is None:
                entries=entries[-1:]  # Start at the newest completed segment.
            else:
                entries=[item for item in entries if item[0]>last]
            for seq,dur,uri,discont in entries:
                if last is not None and (seq!=last+1 or discont):
                    raise RuntimeError("Source segment gap or discontinuity; window rejected")
                data=fetch(urljoin(variant_url,uri))
                digest=hashlib.sha256(data).digest()
                if not data or data[0]!=71 or digest in seen_hashes:
                    raise ValueError("Invalid or repeated HLS segment")
                if last is None:
                    receipt.update(first_media_sequence=seq,first_segment_received_utc=now())
                target.write(data)
                seen_hashes.add(digest)
                total+=dur
                last=seq
                receipt.update(last_media_sequence=seq,last_segment_received_utc=now())
                if total+0.02>=seconds:
                    break
            if total+0.02<seconds:
                time.sleep(1)
    if total+0.02<seconds:
        raise TimeoutError("Live window could not be completed")
    receipt["source_segments"]=len(seen_hashes)
    receipt["playlist_duration_s"]=round(total,4)
    dest=folder/"live_window.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error",
                    "-i",str(ts),"-map","0:v:0","-c:v","copy","-movflags","+faststart",str(dest)],
                   check=True,timeout=30)
    return dest


def inspect_source(source):
    source_hash = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            source_hash.update(chunk)
    digest=source_hash.hexdigest()
    with av.open(str(source)) as reader:
        stream=reader.streams.video[0]
        first=last=None
        count=0
        for frame in reader.decode(stream):
            stamp=frame.pts*frame.time_base
            if first is None:
                first=stamp
            elif stamp<=last:
                raise ValueError("Duplicate or non-monotonic presentation timestamp")
            last=stamp
            count+=1
        if not count or stream.duration is None:
            raise ValueError("Empty or untimed observation window")
        return dict(width=stream.width,height=stream.height,frames=count,
                    duration_s=round(float(stream.duration*stream.time_base),6),
                    first_decoded_pts_s=round(float(first),6),last_decoded_pts_s=round(float(last),6),
                    sha256=digest)


def analyze(args,receipt,folder):
    src=args.input.resolve() if args.input else capture(folder,args.seconds,receipt)
    data=inspect_source(src)
    receipt.update(data)
    geom=json.loads((ROOT/"camera_403028"/"geometry.json").read_text(encoding="utf-8-sig"))
    if (data["width"],data["height"])!=(geom["width"],geom["height"]):
        pose=unmeasured_pose("dimensions_mismatch")
    else:
        index=ROOT.parent/"MDOT_CHART"/"video_index.csv"
        ref=next(x for x in read_rows(index) if x["camera_id"]==CAMERA and x["clip_id"]=="001")
        pose=check_backgrounds(background(index.parent/ref["relative_file"]),background(src))
    receipt["camera_pose"]=pose
    if pose["pose_status"]!="ok":
        receipt["status"]="camera_pose_review"
        return
    manifest=folder/"manifest.csv"
    row=dict(clip_id="window",relative_file=str(src),role="pilot",camera_id=CAMERA,
             received_et=receipt.get("first_segment_received_utc",""),**data)
    write_rows(manifest,[row],list(row))
    subprocess.run([sys.executable,str(ROOT/"infer.py"),"--manifest",str(manifest),"--output",str(folder)],
                   check=True,timeout=240)
    subprocess.run([sys.executable,str(ROOT/"measure.py"),"--manifest",str(manifest),
                    "--detection-dir",str(folder/"detections"),"--frame-dir",str(folder/"frames"),
                    "--output",str(folder)],check=True,timeout=120)
    crossings_file=folder/"track_crossings.csv"
    lane_summary_file=folder/"track_lane_summary.csv"
    if args.fused:
        from fuse import build, publish
        from motion import candidates_for_file
        baseline=read_rows(crossings_file)
        support=read_rows(folder/"partial_track_classes.csv")
        motion=candidates_for_file(src,geom,clip_id=row["clip_id"])
        fused=build(baseline,motion,[row],support)
        publish(fused,[row],folder)
        crossings_file=folder/"crossings.csv"
        lane_summary_file=folder/"lane_summary.csv"
        receipt["fusion"]=dict(baseline_crossings=len(baseline),motion_candidates=len(motion),
                               supporting_partial_tracks=len(support),
                               final_evidence_counts=dict(Counter(e["evidence"] for e in fused)),
                               boundary_note="This independent window has no adjacent source clips. Crossings at its first and last frames may lack enough temporal context.")
    lanes=read_rows(lane_summary_file)
    events=read_rows(crossings_file)
    speeds=[]
    if args.with_speeds:
        pose_row=dict(clip_id="window",**pose)
        write_rows(folder/"pose_checks.csv",[pose_row],list(pose_row))
        subprocess.run([sys.executable,str(ROOT/"speed.py"),"--results",str(folder),
                        "--crossings",str(crossings_file),"--skip-manual"],
                       check=True,timeout=120)
        speeds=read_rows(folder/"speeds.csv")
        if {(s["track_id"],s["lane"]) for s in speeds}!={(e["track_id"],e["lane"]) for e in events}:
            raise ValueError("Speed and event IDs disagree")
        receipt["speed_method"]="Provisional road-marking scale and robust PTS slope on eligible L3/L4 detector tracks; no radar validation."
    decoded=[]
    for lane in lanes:
        details={k:int(lane[k]) for k in ("vehicles","car","truck","bus","motorcycle","uncertain")}
        entry=dict(lane=lane["lane"],**details,flow_veh_h_lane=float(lane["flow_veh_h_lane"]))
        if args.with_speeds:
            tracks=[s for s in speeds if s["lane"]==lane["lane"]]
            if len(tracks)!=details["vehicles"]:
                raise ValueError("Speed and count ledgers disagree in lane "+lane["lane"])
            values=[float(s["provisional_kmh"]) for s in tracks if s["provisional_kmh"]]
            entry["speed"]=dict(estimated=len(values),unavailable=len(tracks)-len(values),
                                median_provisional_kmh=round(statistics.median(values),2) if values else None,
                                eligibility_reasons=dict(Counter(s["eligibility_reason"] for s in tracks)))
        decoded.append(entry)
    if sum(item["vehicles"] for item in decoded)!=len(events) or len({e["track_id"] for e in events})!=len(events):
        raise ValueError("Lane and crossing ledgers disagree")
    if args.fused:
        by_id={s["track_id"]:s for s in speeds}
        window_events=[]
        for e in events:
            item=dict(session=e["session"],clip_id=e["clip_id"],track_id=int(e["track_id"]),
                      t_s=float(e["clip_t_s"]),x_px=float(e["gate_x"]),lane=e["lane"],
                      vehicle_class=e["vehicle_class"],evidence=e["evidence"])
            if args.with_speeds:
                speed=by_id[e["track_id"]]
                item["provisional_kmh"]=float(speed["provisional_kmh"]) if speed["provisional_kmh"] else None
                item["speed_status"]=speed["eligibility_reason"]
            window_events.append(item)
        receipt["events"]=window_events
    inference=json.loads((folder/"inference.json").read_text(encoding="utf-8"))
    receipt.update(status="ok",sampled_frames=inference["clips"][0]["sampled_frames"],
                   detector_weights_sha256=inference["weights_sha256"],
                   observation_vehicles=sum(x["vehicles"] for x in decoded),lanes=decoded)


def set_reported_speed_unit(receipt):
    """Format saved or newly sampled windows without altering source metadata."""
    receipt["speed_unit"] = "mph"
    if not receipt.get("speed_requested"):
        return
    if "speed_method" in receipt:
        receipt["speed_method"] = "Provisional miles per hour (mph) from road-marking scale and robust PTS slope on eligible L3/L4 detector tracks; no radar validation."
    for lane in receipt.get("lanes") or []:
        if "speed" in lane:
            speed = lane["speed"]
            speed["median_provisional_mph"] = to_mph(speed["median_provisional_kmh"])
    for event in receipt.get("events") or []:
        if "provisional_kmh" in event:
            event["provisional_mph"] = to_mph(event["provisional_kmh"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",nargs="?",type=Path,metavar="VIDEO",
                        help="Analyze a local 403028 video with fusion and speeds; default output is VIDEO_STEM.traffic.json beside the video")
    parser.add_argument("--seconds",type=float,default=25,help="Requested live duration; includes whole source segments.")
    parser.add_argument("--input",type=Path,help="Replay an existing 403028 MP4 instead of reading HLS")
    parser.add_argument("--with-speeds",action="store_true",help="Add provisional L3/L4 speed coverage to the receipt")
    parser.add_argument("--fused",action="store_true",help="Run the pilot's detector and roadway-motion fusion")
    parser.add_argument("--output",type=Path,help="JSON destination; legacy --input and live modes default to results/live_fused.json with --fused, otherwise results/live_window.json")
    args=parser.parse_args()
    if args.video is not None:
        if args.input is not None:
            parser.error("Specify either VIDEO or --input, not both.")
        args.input=args.video
        args.fused=True
        args.with_speeds=True
        if args.output is None:
            args.output=args.video.with_suffix(".traffic.json")
    if args.output is None:
        args.output=ROOT/"results"/("live_fused.json" if args.fused else "live_window.json")
    if args.input is not None:
        if args.input.resolve()==args.output.resolve() or (
            args.output.exists() and args.input.exists() and args.input.samefile(args.output)
        ):
            parser.error("The JSON output must be a different file from the input video.")
    if not 10<=args.seconds<=300:
        parser.error("Choose a bounded 10–300 s window")
    receipt=dict(camera_id=CAMERA,camera_name="403028",official_url=OFFICIAL,
                 input_mode="file_replay" if args.input else "live_hls",
                 method=("YOLO11s detector tracks, native-PTS roadway motion, partial-track appearance and cross-source deduplication; fixed near-carriageway gate y=300" if args.fused else "YOLO11s detector-track baseline at 10 Hz, fixed y=300 near carriageway"),
                 started_utc=now(), requested_live_seconds=None if args.input else args.seconds,
                 speed_requested=args.with_speeds,
                 timestamp_basis="HLS receipt times are local host clock in UTC, not camera exposure times. PTS are source relative after remux.",
                 flow_definition="observed crossing count * 3600 / decoded observation duration seconds",
                 lanes=None)
    if args.input:
        receipt["source_filename"]=args.input.name
    failure=None
    try:
        with tempfile.TemporaryDirectory(prefix="mdot_live_window_") as d:
            analyze(args,receipt,Path(d))
    except Exception as err:
        failure=err
        receipt.update(status="unavailable",error=str(err))
    receipt["completed_utc"]=now()
    receipt["host_timing_utc"]={k:receipt.pop(k) for k in
                              ("started_utc","first_segment_received_utc","last_segment_received_utc","completed_utc")
                              if k in receipt}
    receipt["media_timing"]={k:receipt.pop(k) for k in
                            ("playlist_duration_s","first_decoded_pts_s","last_decoded_pts_s")
                            if k in receipt}
    receipt["media_timing"]["observed_duration_s"]=receipt.get("duration_s")
    set_reported_speed_unit(receipt)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",suffix=".tmp",dir=args.output.parent,delete=False) as f:
        json.dump(receipt,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)
    print(receipt["status"],args.output)
    if failure:
        raise SystemExit(1) from failure


if __name__=="__main__":
    main()
