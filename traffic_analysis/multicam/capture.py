"""Collect independent public HLS windows concurrently; preserve per-camera failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

from ..chart_stream import CATALOG, capture, fetch, select_camera, utc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('cameras.json'))
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not 10 <= a.seconds <= 240:
        p.error('Use a bounded 10–240 second window')
    config = json.loads(a.config.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    catalog = fetch(CATALOG)
    cameras = json.loads(catalog)['data']
    started = time.perf_counter()
    report = dict(started_utc=utc(), seconds_requested=a.seconds, config=config, cameras=[])
    with ThreadPoolExecutor(max_workers=len(config['cameras'])) as pool:
        jobs = {pool.submit(capture, select_camera(cameras, c['id']), a.seconds,
                            a.output/c['key'], catalog): c for c in config['cameras']}
        for job in as_completed(jobs):
            c = jobs[job]
            try:
                job.result()
                row = dict(c, status='captured', capture=str((a.output/c['key']/'capture.json').resolve()))
            except Exception as error:
                row = dict(c, status='failed', error=str(error))
            report['cameras'].append(row)
            (a.output/'capture_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    report.update(completed_utc=utc(), wall_seconds=time.perf_counter()-started)
    (a.output/'capture_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if any(c['status'] != 'captured' for c in report['cameras']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
