"""Join disjoint blind review windows; never edit model-reference decisions."""
import argparse
import json
from pathlib import Path

from .astra_evaluate import load_reference
from .prepare import digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['reference','associations'])
    p.add_argument('--package',type=Path,default=Path('traffic_analysis/traffic_review_data/astra_live_v3'))
    p.add_argument('--clip',default='live_v3')
    a=p.parse_args();package=a.package;folder=package/a.clip
    policy=json.loads((package/'frozen_policy.json').read_text())
    if a.stage=='reference':
        if (folder/'astra_reference.json').exists():raise ValueError('Preserve the primary reference')
        primary=json.loads((folder/'packet.json').read_text());vehicles=[];segments=[];sheets=set();receipts=[]
        for window in policy['reference_windows']:
            directory=folder/window['id'];packet=json.loads((directory/'packet.json').read_text())
            path=directory/'astra_reference.json';ref=json.loads(path.read_text())
            assert packet['primary_packet_sha256']==digest(folder/'packet.json')
            assert all(ref[k] is False for k in ('detector_proposals_seen','candidate_model_outputs_seen','historical_labels_seen'))
            assert set(ref['all_clip_sheets_inspected'])=={s['path'] for s in packet['contact_sheets']}
            assert all(window['start_s']<=v['crossing_clip_time_s']<window['end_s'] for v in ref['vehicles'])
            vehicles.extend(ref['vehicles']);segments.extend(ref['unresolved_segments']);sheets.update(ref['all_clip_sheets_inspected'])
            receipts.append({'window':window,'annotation_sha256':digest(path),'packet_sha256':digest(directory/'packet.json')})
        assert len({v['reference_id'] for v in vehicles})==len(vehicles)
        assert sheets=={s['path'] for s in primary['contact_sheets']}
        # Preserve uncertainties. Intersecting window uncertainties need an
        # explicit reference adjudication, not automatic summation/deduplication.
        ordered=sorted(segments,key=lambda s:s['start_s'])
        if any(a['end_s']>=b['start_s'] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Overlapping boundary uncertainties require explicit adjudication')
        combined={'clip_id':a.clip,'reviewer_model':'gpt-6.2-astra','reference_kind':'model_reference_not_human_gold',
                  'reviewer_context':'Three reused Astra reviewers; disjoint temporal windows; no current candidate answers.',
                  'detector_proposals_seen':False,'candidate_model_outputs_seen':False,'historical_labels_seen':False,
                  'all_clip_sheets_inspected':sorted(sheets),'vehicles':sorted(vehicles,key=lambda v:v['crossing_clip_time_s']),
                  'unresolved_segments':ordered,'window_provenance':receipts}
        (folder/'astra_reference.json').write_text(json.dumps(combined,indent=2)+'\n')
        endpoint=json.loads((folder/'part_3/endpoint_audit.json').read_text())
        (folder/'endpoint_audit.json').write_text(json.dumps(endpoint,indent=2)+'\n')
        _,_,confirmed,unresolved,_=load_reference(package)
        print(json.dumps({'confirmed':len(confirmed),'unresolved':unresolved}))
    else:
        packet=json.loads((folder/'associations/inputs.json').read_text());items=[];receipts=[]
        for window in policy['reference_windows']:
            path=folder/window['id']/'astra_associations.json';ref=json.loads(path.read_text())
            assert ref['candidate_model_outputs_seen'] is False and ref['historical_labels_seen'] is False
            items.extend(ref['items']);receipts.append({'window':window['id'],'annotation_sha256':digest(path)})
        expected={i['event_id'] for i in packet['items']}
        assert len(items)==len({i['event_id'] for i in items})==len(expected)
        assert {i['event_id'] for i in items}==expected
        combined={'clip_id':a.clip,'reference_kind':'astra_source_event_association','reviewer_model':'gpt-6.2-astra',
                  'candidate_model_outputs_seen':False,'historical_labels_seen':False,'detector_proposals_seen':True,
                  'items':items,'window_provenance':receipts}
        path=folder/'astra_associations.json'
        if path.exists():raise ValueError('Preserve existing source associations')
        path.write_text(json.dumps(combined,indent=2)+'\n');print(json.dumps({'associations':len(items)}))


if __name__=='__main__':main()
