"""Freeze a source-stratified sample and prepare blind same-scale timing packets."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from .evidence import SourceStore
from .local_review_pipeline import utc
from .prepare import digest
from .trajectory_pair_route import read, save

SEED = 'v10-native-front-timing-v1'
CROP = [100, 180, 500, 410]
PROTOCOL = {
    'task': 'Follow the indicated physical vehicle and bracket its same leading near-road front at source y=260, y=300 and y=330.',
    'identity': 'A box and fixed road point are automatic proposals. Verify continuity; never treat them as identity proof. If they select different vehicles or body parts, explicitly report ambiguous or wrong_target.',
    'anchor': 'Use a consistent visible leading front near the road, not the trailer rear, carried vehicle, changing box corner or headlight reflection. Describe the anchor and its visibility.',
    'timing': 'Cite actual source frame times immediately before/at and at/after each crossing. Keep a wider bracket when occluded; use null if an evidence-bounded crossing cannot be established. Do not extrapolate from automatic tracks or guess a speed.',
    'lane': 'Report the lane at y=300 using gate edges [125,190,250,308,365,420]; keep unknown if not identifiable. Other two y levels use the same physical vehicle, not these fixed x bins.',
    'source': 'Dense sheets are unscaled native source crops x=100:500,y=180:410, sampled at 15 fps. Only title strips and short side ticks are drawn. Blue ticks mark y260, yellow y300, green y330.',
    'extra_evidence': 'You may decode additional original frames from the packet video for these cases only. Save source PTS, timebase, clip time, crop and sheet hashes for every additional view. Do not alter provided evidence or read model results, speed CSVs, primary reference answers or the selection manifest.',
    'output': 'One record for every requested case, including unresolved cases. No mph or metric distance judgments. This is an Astra model timing reference, not human ground truth or independent scale validation.'}


def freeze(package, output):
    assert not output.exists()
    source = Path(read(package / 'candidate_inputs.json')['source_data'])
    store = SourceStore(source)
    speed_file = store.artifact_path('speeds', 'traffic_analysis/results/speeds.csv')
    with speed_file.open(encoding='utf-8-sig') as stream:
        speeds = list(csv.DictReader(stream))
    pool = []
    for row in speeds:
        event_id = f"{row['session']}:{row['clip_id']}:{row['track_id']}"
        event = store.events[event_id]
        t = event['target_time_s']; clip = store.clips[event['clip_id']]
        if (row['lane'] in ('L3', 'L4') and row['vehicle_class'] in ('car', 'truck')
                and event['track_association']['track_id'] and 1.6 <= t < clip['duration_s'] - 1.6):
            pool.append(dict(event_id=event_id, source_lane=row['lane'], source_class=row['vehicle_class'],
                source_eligibility_reason=row['eligibility_reason'], estimated=row['eligibility_reason'] == 'estimated',
                ranking_sha256=hashlib.sha256((SEED + event_id).encode()).hexdigest()))
    selected = []
    for estimated, n in ((True, 2), (False, 1)):
        for lane in ('L3', 'L4'):
            for label in ('car', 'truck'):
                eligible = sorted((r for r in pool if (r['estimated'], r['source_lane'], r['source_class']) ==
                                  (estimated, lane, label)), key=lambda r: r['ranking_sha256'])
                assert len(eligible) >= n
                selected.extend(eligible[:n])
    # Reviewer batches interleave strata; blinded packets do not contain strata.
    selected.sort(key=lambda r: r['ranking_sha256'])
    for i, row in enumerate(selected):
        row.update(case_id=f'timing_{i+1:02d}', reviewer_batch=i % 3 + 1)
    output.mkdir(parents=True)
    (output / 'source.py').write_bytes(Path(__file__).read_bytes())
    save(output / 'selection.json', dict(frozen_utc=utc(), selection_rule='Lowest SHA256(seed+event_id), two estimated and one rejected detector-backed event in each L3/L4 x source car/truck stratum; complete +/-1.6s windows.',
        selection_seed=SEED, source_data=str(source), source_manifest_sha256=digest(source / 'source_events.json'),
        speed_file=str(speed_file), speed_file_sha256=digest(speed_file), code_sha256=digest(Path(__file__)),
        selected=selected, population_strata=dict(Counter(str((r['source_lane'], r['source_class'], r['estimated'])) for r in pool)),
        source_video_sha256=store.clips['live_v10']['sha256'], candidate_type_aggregate_results_seen=True,
        candidate_type_or_pair_answers_used_for_selection=False, new_timing_references_exist=False,
        reference_kind='Astra model reference, not human gold', source_policy='Existing frozen v10 camera eligibility',
        scope='Post-hoc timing diagnostic on a source-stratified subset, not a representative full-fleet speed-accuracy estimate.',
        metric_distance_and_automatic_speeds_withheld=True, protocol=PROTOCOL,
        evaluation='Compare estimated and fixed-gate speeds with model-bracket-derived same-scale intervals; report identity/visibility exclusions and timing differences separately. Retain rejected controls; no threshold fitting or automatic speed promotion.'))
    print('Frozen 12 cases: eight estimated, four rejected controls.')


def prepare(package, output):
    selection = read(output / 'selection.json')
    assert digest(Path(__file__)) == selection['code_sha256'] == digest(output / 'source.py')
    source = Path(selection['source_data'])
    assert digest(source / 'source_events.json') == selection['source_manifest_sha256']
    assert digest(Path(selection['speed_file'])) == selection['speed_file_sha256']
    store = SourceStore(source)
    association_inputs = read(package / 'event_associations/inputs.json')
    association_items = {r['event_id']: r for r in association_inputs['items']}
    cases = []
    for selected in selection['selected']:
        key = selected['event_id']; event = store.events[key]
        folder = output / 'evidence' / selected['case_id']
        folder.mkdir(parents=True, exist_ok=False)
        frames = []
        for i in range(49):
            pixels, meta = store.frame(event['session'], event['session_time_s'] - 1.6 + i / 15)
            assert meta['clip_id'] == 'live_v10'
            meta.update(crop_xyxy=CROP, panel_column=i % 8 % 2, panel_row=i % 8 // 2)
            crop = Image.fromarray(pixels[:, :, ::-1]).crop(CROP)
            frames.append((crop, meta))
        sheets = []
        for start in range(0, len(frames), 8):
            local = frames[start:start+8]
            sheet = Image.new('RGB', (800, 250 * ((len(local)+1)//2)))
            for j, (crop, meta) in enumerate(local):
                x, y = j % 2 * 400, j // 2 * 250
                sheet.paste(crop, (x, y+20))
                draw = ImageDraw.Draw(sheet)
                draw.text((x+2,y+2), f"{meta['clip_time_s']:.3f}s | 260 blue, 300 yellow, 330 green", fill='white')
                for gate, color in ((260, 'cyan'), (300, 'yellow'), (330, 'lime')):
                    yy = y+20+gate-CROP[1]
                    draw.line((x,yy,x+7,yy), fill=color)
                    draw.line((x+392,yy,x+399,yy), fill=color)
            path = folder / f'sheet_{start//8:03d}.png'
            sheet.save(path)
            sheets.append(dict(path=str(path.resolve()),sha256=digest(path),frames=[m for _,m in local]))
        save(folder / 'frames.json', sheets)
        original = association_items[key]
        # Source proposal imagery only; independent association judgments excluded.
        context = {k: original[k] for k in ('initial_contact_sheet','initial_contact_sha256','trajectory_sheet','trajectory_sha256')}
        assert digest(Path(context['initial_contact_sheet'])) == context['initial_contact_sha256']
        assert digest(Path(context['trajectory_sheet'])) == context['trajectory_sha256']
        cases.append(dict(case_id=selected['case_id'],event_id=key,reviewer_batch=selected['reviewer_batch'],
            clip_id='live_v10', video=str(Path(store.clips['live_v10']['video']).resolve()),
            source_video_sha256=selection['source_video_sha256'], target_time_s=event['target_time_s'],
            target_xy=event['target_xy'], automatic_proposal_identity_verified=False, **context, sheets=sheets))
        print(selected['case_id'], len(sheets), flush=True)
    for batch in (1,2,3):
        folder = output / f'batch_{batch}'
        save(folder / 'packet.json',dict(created_utc=utc(),protocol=PROTOCOL,
            automatic_speeds_supplied=False,primary_reference_answers_supplied=False,candidate_answers_supplied=False,
            cases=[{k:v for k,v in c.items() if k!='reviewer_batch'} for c in cases if c['reviewer_batch']==batch],
            output_schema=dict(packet_sha256='sha256 of this packet',reviewer_model='gpt-6.2-astra',
                reviewer_context='disclose earlier related review',automatic_speed_answers_seen=False,
                candidate_model_outputs_seen=False,primary_reference_answers_seen_for_this_task=False,
                items=[dict(case_id='...',event_id='...',identity_status='supported|ambiguous|wrong_target|no_vehicle',
                    lane_at_y300='L1..L5|unknown',front_anchor_description='...',all_sheets_inspected=[],
                    gates={str(g):dict(bracket_s=None,approximate_x_px=None,evidence=[],reason='...') for g in (260,300,330)},
                    extra_evidence=[],occlusion_flags=[],reason='...')])) )
    save(output / 'preparation_receipt.json',dict(completed_utc=utc(),cases=len(cases),
        source_panels=sum(len(s['frames']) for c in cases for s in c['sheets']),
        source_sheets=sum(len(c['sheets']) for c in cases),code_sha256=digest(Path(__file__)),
        selection_sha256=digest(output/'selection.json'),new_candidate_requests=0))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','prepare'));p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    globals()[a.action](a.package,a.output)
