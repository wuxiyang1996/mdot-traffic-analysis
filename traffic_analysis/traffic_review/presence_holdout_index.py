"""Bind the unchanged source indexing checks to the next presence holdout."""
import json
from pathlib import Path

from . import anchor_holdout_setup as shared
from .prepare import digest

BASE=Path('traffic_analysis/traffic_review_data')
POLICY=BASE/'presence_confirmation_policy_v1/frozen_policy.json'
PACKAGE=BASE/'presence_holdout_v7'
CAPTURE=BASE/'live_holdout_v7'


def verify_policy():
    policy=json.loads(POLICY.read_text());code=Path(__file__).parent
    for name,sha in policy['runtime_code_sha256'].items():
        assert digest(code/name)==digest(POLICY.parent/'source'/name)==sha
    assert digest(code.parent/'qwen_client.py')==policy['client_code_sha256']
    assert digest(Path(policy['selection_report']))==policy['selection_report_sha256']
    assert digest(Path(policy['upstream_identity_policy']))==policy['upstream_identity_policy_sha256']
    return policy


def main():
    verify_policy()
    shared.POLICY=POLICY;shared.PACKAGE=PACKAGE;shared.CAPTURE=CAPTURE;shared.CLIP='live_v7'
    shared.verify_policy=verify_policy
    # The shared implementation checks capture timing, raw hashes, overlap with
    # every prior capture, camera pose and indexing. Its source is unchanged.
    shared.index()
    receipt={'adapter_code_sha256':digest(Path(__file__)),
        'shared_source_index_code_sha256':digest(Path(shared.__file__)),
        'selection_policy_sha256':digest(POLICY),
        'method':'Path/clip/policy bindings only; unchanged capture and camera-pose checks.',
        'candidate_inference_performed':False,'reference_labels_loaded':False}
    shared.save(PACKAGE/'source_index_adapter_receipt.json',receipt)


if __name__=='__main__':main()
