"""Fixed illumination-normalized camera-pose bridge with unchanged motion limits."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .local_review_pipeline import utc,verify
from .prepare import digest,read_csv
from .trajectory_pair_route import read,save

sys.path.insert(0,str(Path(__file__).parent.parent))
from check_pose import background,check_backgrounds


def compare(reference,bridge,current):
    direct=check_backgrounds(reference,current)
    # Photometric only: no geometric resampling or gate-coordinate changes.
    normal=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    a,b,c=[normal.apply(x) for x in (reference,bridge,current)]
    links=dict(reference_to_bridge=check_backgrounds(a,b),bridge_to_current=check_backgrounds(b,c),
        current_to_bridge=check_backgrounds(c,b))
    supported=all(r['pose_status']=='ok' for r in links.values())
    bound=(links['reference_to_bridge']['max_control_shift_px']+
           max(links['bridge_to_current']['max_control_shift_px'],links['current_to_bridge']['max_control_shift_px'])+.002) if supported else None
    # Allow the original direct acceptance. Otherwise require both bridge
    # directions, the original >=20-inlier/spatial tests, and total shift <=3px.
    accepted=direct['pose_status']=='ok' or supported and bound<=3.
    selected=direct if direct['pose_status']=='ok' else links['bridge_to_current']
    pose=dict(selected,pose_status='ok' if accepted else 'review',
        method='original_direct' if direct['pose_status']=='ok' else 'CLAHE_fixed_bridge_bidirectional',
        max_control_shift_px=direct['max_control_shift_px'] if direct['pose_status']=='ok' else bound,
        reason='accepted' if accepted else 'bridge_support_or_total_shift_failed')
    return dict(pose=pose,direct=direct,normalized_links=links,total_control_shift_bound_px=bound,
        normalization=dict(algorithm='CLAHE',clip_limit=2.,tile_grid_size=[8,8],geometric_resampling=False),
        unchanged_limits=dict(min_inliers=20,min_span_x_exclusive=220,min_span_y_exclusive=100,max_total_control_shift_px=3.))


def freeze(output):
    assert not output.exists()
    folder=Path('traffic_analysis/traffic_review_data/pose_diagnostic_v9')
    receipt=read(folder/'receipt.json');records={r['name']:r for r in receipt['backgrounds']}
    images={k:cv2.imread(records[k]['background'],cv2.IMREAD_GRAYSCALE) for k in records}
    for r in records.values():assert digest(Path(r['background']))==r['background_sha256']
    checks={'known_v8':compare(images['archive'],images['v8'],images['v8']),
        'new_lighting_v9':compare(images['archive'],images['v8'],images['v9'])}
    assert all(r['pose']['pose_status']=='ok' for r in checks.values())
    shifted={}
    for dx,dy in ((4,0),(-4,0),(0,4),(0,-4),(5,5)):
        transform=np.float32([[1,0,dx],[0,1,dy]])
        image=cv2.warpAffine(images['v9'],transform,(640,480),borderMode=cv2.BORDER_REFLECT)
        shifted[f'{dx}_{dy}']=compare(images['archive'],images['v8'],image)
    assert all(r['pose']['pose_status']=='review' for r in shifted.values()),'Injected camera shift was accepted'
    bad=compare(images['archive'],images['v8'],np.zeros_like(images['v9']))
    assert bad['pose']['pose_status']=='review'
    code=Path(__file__);legacy=code.parent.parent/'check_pose.py'
    save(output/'policy.json',dict(frozen_utc=utc(),scope='Source eligibility adaptation selected from static lighting diagnosis; no vehicle or candidate labels used.',
        reference=records['archive'],fixed_bridge=records['v8'],diagnostic_only_not_heldout=records['v9'],
        code_sha256={str(p):digest(p) for p in (code,legacy)},accepted_real_backgrounds=checks,
        rejected_injected_shifts=shifted,rejected_blank=bad,original_v9_eligibility_failure_preserved=True,
        geometry_changes=False,matching_thresholds_relaxed=False,new_independent_acquisition_required=True))
    for p in (code,legacy):
        target=output/'source'/p.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    print(dict(real_background_checks=2,rejected_injected_shifts=5,rejected_blank=True))


def verify_bridge(path):
    policy=read(path)
    for name,sha in policy['code_sha256'].items():
        assert digest(Path(name))==digest(path.parent/'source'/Path(name).name)==sha
    for key in ('reference','fixed_bridge'):
        r=policy[key]
        assert digest(Path(r['video']))==r['video_sha256'] and digest(Path(r['background']))==r['background_sha256']
    return policy


def preplan(pose_policy,policy,package,capture,clip):
    from .local_holdout_setup import preplan as original
    verify_bridge(pose_policy);verify(policy)
    original(policy,package,capture,clip)
    path=package/'pre_acquisition_plan.json';value=read(path)
    value.update(source_pose_policy=str(pose_policy),source_pose_policy_sha256=digest(pose_policy),
        source_eligibility='Original fixed-geometry gate or predeclared bidirectional CLAHE bridge, with unchanged inlier/span limits and <=3px combined control shift.',
        prior_ineligible_acquisition='live_holdout_v9',prior_ineligible_sample_used_for_static_pose_development_only=True)
    import json
    path.write_text(json.dumps(value,indent=2)+'\n')


def index(package):
    from .. import measure
    plan=read(package/'pre_acquisition_plan.json');policy=Path(plan['selection_policy']);verify(policy)
    pose_policy=Path(plan['source_pose_policy']);bridge=verify_bridge(pose_policy)
    capture=Path(plan['capture_output']);receipt=read(capture/'capture.json')
    assert digest(policy)==plan['selection_policy_sha256'] and digest(pose_policy)==plan['source_pose_policy_sha256']
    assert bridge['frozen_utc']<=plan['created_utc']<receipt['started_utc'] and receipt['status']=='captured_unviewed'
    assert receipt['code_sha256']==plan['capture_code_sha256']
    assert digest(capture/'window.mp4')==receipt['video_metadata']['sha256']
    for prior in capture.parent.glob('live_holdout_v*/capture.json'):
        if prior.parent==capture:continue
        old=read(prior)
        assert old.get('video_metadata',{}).get('sha256')!=receipt['video_metadata']['sha256']
        assert not ({s['sha256'] for s in old['segments']}&{s['sha256'] for s in receipt['segments']})
    ref=cv2.imread(bridge['reference']['background'],cv2.IMREAD_GRAYSCALE)
    mid=cv2.imread(bridge['fixed_bridge']['background'],cv2.IMREAD_GRAYSCALE)
    checked=compare(ref,mid,background(capture/'window.mp4'))
    save(capture/'pose_receipt.json',dict(source_video_sha256=receipt['video_metadata']['sha256'],
        reference_video_sha256=bridge['reference']['video_sha256'],pose=checked['pose'],diagnostics=checked,
        pose_code_sha256=digest(Path(__file__)),source_pose_policy_sha256=digest(pose_policy),
        manual_vehicle_inspection=False,candidate_policy_frozen=True,prior_segment_overlap=False))
    assert checked['pose']['pose_status']=='ok','Frozen bridge also rejects this acquisition; do not bypass it'
    row=dict(clip_id=plan['clip_id'],role='pilot',camera_id=measure.CAMERA,relative_file='window.mp4',
        received_et=receipt['started_utc'],**receipt['video_metadata'])
    measure.write_rows(capture/'video_index.csv',[row],list(row))
    (capture/'baseline').mkdir();r=dict(clip_id=plan['clip_id'],**checked['pose'])
    measure.write_rows(capture/'baseline/pose_checks.csv',[r],list(r))
    save(package/'source_index_adapter_receipt.json',dict(created_utc=utc(),adapter_code_sha256=digest(Path(__file__)),
        source_pose_policy_sha256=digest(pose_policy),selection_policy_sha256=digest(policy),reference_labels_loaded=False))
    print(checked)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    c=s.add_parser('freeze');c.add_argument('--output',type=Path,required=True)
    c=s.add_parser('preplan');c.add_argument('--pose-policy',type=Path,required=True);c.add_argument('--policy',type=Path,required=True);c.add_argument('--package',type=Path,required=True);c.add_argument('--capture',type=Path,required=True);c.add_argument('--clip',required=True)
    c=s.add_parser('index');c.add_argument('--package',type=Path,required=True)
    a=p.parse_args()
    if a.action=='freeze':freeze(a.output)
    elif a.action=='preplan':preplan(a.pose_policy,a.policy,a.package,a.capture,a.clip)
    else:index(a.package)
