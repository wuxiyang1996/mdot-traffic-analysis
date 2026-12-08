"""A base VLM chooses bounded visual tools; an independent pass audits its evidence."""
import hashlib
import json
import time
from dataclasses import asdict

from .tools import EvidenceTools

LABELS = ['passenger_car', 'truck', 'unknown']
CUES = ['passenger_cabin', 'pickup_bed', 'tractor_trailer', 'cargo_body',
        'ambiguous_van', 'lights_only', 'occluded_body', 'unresolved']
POLICY = '''Review the TARGET vehicle, not its neighbour, in nighttime freeway images.
Passenger cars include sedans, SUVs and passenger minivans. Trucks include pickups,
tractors, trailers, car carriers and visibly freight-carrying truck bodies.
Use unknown when body evidence cannot distinguish these types or a van's use is ambiguous.
Headlight spacing, size, lane, colour, or lack of a visible trailer alone do not establish a class.
Keep the same target identity across time. Near traffic moves down and right. A yellow
cross in an original frame is a FIXED crossing location, not a tracker attached to the car.
Useful positive evidence: a continuous enclosed passenger body/roof, with windows when visible; a clearly
open pickup bed; a tractor joined to a trailer; a separate cargo body. Inspect occlusion:
a nearby truck's cab/trailer can hide another vehicle. Brightening or interpolation
does not recover hidden structure. Do not count two crops of one frame as two witnesses.
Return a short, auditable answer. Cite evidence IDs visible to you; describe actual body cues.
When multiple source frames exist, cite at least two to establish the target's identity;
at least one must show the diagnostic body structure. A crop and its original are one frame.
There are no reference labels or expert answers available. Your confidence is not evidence.
Output one JSON action. For finish, choose the body_cue from the observed structure BEFORE
choosing the label. The codes mean: passenger_cabin = an enclosed passenger body/roof;
pickup_bed = an open rear pickup bed; tractor_trailer = a tractor connected to a trailer;
cargo_body = a separate freight-carrying body; ambiguous_van = a van with indeterminate
passenger versus cargo use; lights_only = lights without diagnostic body structure;
occluded_body = relevant body hidden; unresolved = none of the above can be established.
Set identity_clear true only if these images show the requested target, not its neighbour.
Use passenger_car only with passenger_cabin; truck only with pickup_bed, tractor_trailer
or cargo_body; otherwise unknown. Give a concrete visual reason in at most 20 words.
For a tool request, state the missing evidence in at most 12 words.'''


def obj(properties, required=None):
    return {'type': 'object', 'properties': properties, 'required': required or list(properties),
            'additionalProperties': False}


FINAL = obj({'action': {'const': 'finish'},
             'identity_clear': {'type': 'boolean'}, 'body_cue': {'enum': CUES},
             'evidence_ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 4},
             'reason': {'type': 'string', 'maxLength': 180}, 'label': {'enum': LABELS}})
ACTION = {'oneOf': [FINAL,
    obj({'action': {'const': 'inspect_crossing'},
         'reason': {'type': 'string', 'maxLength': 100}}),
    obj({'action': {'const': 'crop'}, 'evidence_id': {'type': 'string'},
         'box_pixels': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}, 'minItems': 4, 'maxItems': 4},
         'reason': {'type': 'string', 'maxLength': 100}}),
    obj({'action': {'const': 'brighten'}, 'evidence_id': {'type': 'string'},
         'gamma': {'type': 'number', 'minimum': 0.4, 'maximum': 1},
         'reason': {'type': 'string', 'maxLength': 100}}),
    obj({'action': {'const': 'sample_video'},
         'offsets': {'type': 'array', 'items': {'type': 'number', 'minimum': -3, 'maximum': 3}, 'minItems': 4, 'maxItems': 4},
         'reason': {'type': 'string', 'maxLength': 100}}),
    obj({'action': {'const': 'show'}, 'evidence_id': {'type': 'string'},
         'reason': {'type': 'string', 'maxLength': 100}})]}


def target_context(case):
    # Deliberately whitelist facts: labels, previous answers and review prose never enter prompts.
    facts = {k: case[k] for k in ('target_time_s', 'target_xy', 'lane', 'image_coordinate_size') if k in case}
    if case.get('target_xy') and case.get('image_coordinate_size'):
        facts['crossing_xy_normalized_0_1000'] = [round(1000*x/s) for x, s in
                                                zip(case['target_xy'], case['image_coordinate_size'])]
    return facts


def policy_hash():
    return hashlib.sha256((POLICY + json.dumps(ACTION, sort_keys=True)).encode()).hexdigest()


def evidence_gate(answer, tools, allowed_ids):
    if answer.get('label') not in LABELS:
        return 'unknown', 'invalid_label'
    ids = answer.get('evidence_ids', [])
    if not ids or any(x not in allowed_ids for x in ids):
        return 'unknown', 'invalid_or_unseen_evidence_citation'
    if answer['label'] == 'unknown':
        return 'unknown', 'model_abstained'
    if not answer.get('identity_clear'):
        return 'unknown', 'target_identity_unclear'
    compatible = {'passenger_car': {'passenger_cabin'},
                  'truck': {'pickup_bed', 'tractor_trailer', 'cargo_body'}}
    if answer.get('body_cue') not in compatible[answer['label']]:
        return 'unknown', 'missing_class_specific_body_cue'
    required = min(2, len({x.source_id for x in tools.items.values()}))
    if len({tools.items[x].source_id for x in ids}) < required:
        return 'unknown', 'only_one_source_frame'
    return answer['label'], 'supported_by_cited_body_evidence'


class ReviewAgent:
    def __init__(self, client, max_tools=3, verify=True):
        self.client = client
        self.max_tools = max_tools
        self.verify = verify
        self.calls = []

    def _call(self, prompt, tools, schema, stage):
        started = time.perf_counter()
        response = self.client.chat(prompt, tools.paths(), max_tokens=256, schema=schema)
        record = {'stage': stage, 'visible_ids': list(tools.visible),
                  'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                  'latency_s': time.perf_counter()-started, 'response': response}
        self.calls.append(record)
        choice = response['choices'][0]
        if choice['finish_reason'] != 'stop':
            raise ValueError('Truncated or incomplete agent response')
        action = json.loads(choice['message']['content'])
        record['parsed'] = action
        return action

    def run(self, case, asset_root, output_dir, mode='fixed_frames', baseline=False):
        started = time.perf_counter()
        self.calls = []
        tools = EvidenceTools(case, asset_root, output_dir, mode=mode)
        trace, final, final_visible = [], None, None
        actions_used = 0
        while actions_used <= (0 if baseline else self.max_tools):
            budget = 0 if baseline else self.max_tools-actions_used
            context = POLICY + '\nTarget facts: ' + json.dumps(target_context(case))
            context += '\nThe attached images, in order: ' + json.dumps(tools.describe(True))
            if trace:
                # Facts about executed tools only; no reference answers or classifier voting.
                compact = [{'request': x['request'],
                            'returned_ids': [o['id'] for o in x.get('observations', [])],
                            **({'error': x['error']} if 'error' in x else {})} for x in trace]
                context += '\nTool history: ' + json.dumps(compact)
            if budget:
                context += (f'\nYou may finish now or choose ONE tool; {budget} tool calls remain. '
                    + ('inspect_crossing: magnify the known crossing neighbourhood in all original frames; '
                    'this avoids guessing crop coordinates and is useful for the first closer inspection. '
                    'It is a fixed scene window, not a track: the target can move out of it. '
                       if case.get('target_xy') else '')
                    +
                    'crop: evidence_id plus box_pixels=[left,top,right,bottom] in ABSOLUTE PIXELS of that image. '
                    'Use the width/height in the image metadata; do not normalise these coordinates. '
                    'brighten: evidence_id and gamma 0.4..1. show: an earlier evidence_id. '
                    + ('sample_video: four chronological offsets relative to target time, within +/-3 seconds. '
                       if mode == 'video_tools' else 'sample_video is disabled: use only the original image pixels. ')
                    + 'Request the view most likely to resolve the missing body cue. Tool actions must name a concrete uncertainty.')
            else:
                context += '\nNo tool calls remain. Return finish with the best supported class or unknown.'
            choices = [s for s in ACTION['oneOf']
                       if not (s['properties']['action']['const'] == 'sample_video' and mode != 'video_tools')
                       and not (s['properties']['action']['const'] == 'inspect_crossing' and not case.get('target_xy'))]
            action = self._call(context, tools, {'oneOf': choices} if budget else FINAL, 'baseline' if baseline else 'agent')
            if action['action'] == 'finish':
                final, final_visible = action, set(tools.visible)
                break
            if not budget:
                raise ValueError('Model requested a tool after budget exhaustion')
            actions_used += 1
            entry = {'request': action}
            try:
                entry['observations'] = tools.execute(action)
            except (ValueError, KeyError) as error:
                entry['error'] = str(error)
            trace.append(entry)
        if final is None:
            raise ValueError('No final decision')
        gated, reason = evidence_gate(final, tools, final_visible)
        verifier = None
        # The audit sees the selected images but not the first model's answer or rationale.
        if self.verify and not baseline and gated != 'unknown':
            prompt = POLICY + '\nIndependently audit the visual evidence and return finish. '
            prompt += 'Check target identity and actual body cues; retain unknown if these do not establish a class.'
            prompt += '\nTarget facts: ' + json.dumps(target_context(case))
            prompt += '\nAttached images, in order: ' + json.dumps(tools.describe(True))
            verifier = self._call(prompt, tools, FINAL, 'independent_evidence_audit')
            audited, audit_reason = evidence_gate(verifier, tools, set(tools.visible))
            if audited != gated:
                gated, reason = 'unknown', 'audit_disagreement: ' + audit_reason
        return {'case_id': case['case_id'], 'mode': 'baseline' if baseline else mode,
                'model': self.client.model, 'policy_sha256': policy_hash(),
                'prediction': final['label'] if baseline else gated,
                'raw_prediction': final['label'], 'gate_reason': reason,
                'answer': final, 'audit': verifier, 'tool_trace': trace,
                'tool_calls': actions_used, 'model_calls': len(self.calls),
                'latency_s': time.perf_counter()-started, 'calls': self.calls,
                'evidence': [asdict(x) for x in tools.items.values()]}
