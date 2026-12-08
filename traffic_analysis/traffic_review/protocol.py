"""Short-prompt task choices and bounded evidence actions for all three backends."""
import hashlib
import json
import time

from .evidence import EventEvidence

CLASS_OPTIONS = [
    ('passenger_car','Passenger car, SUV or passenger minivan with an enclosed passenger body.'),
    ('truck','Truck, including pickup, tractor, tractor-trailer, box truck or car carrier.'),
    ('unknown','Insufficient body detail to distinguish car from truck, or van use is ambiguous.')]


def final_choices(evidence,task,type_options=None):
    if task=='vehicle_class':
        if type_options is None:
            choices=CLASS_OPTIONS
        else:
            from .type_taxonomy import TYPE_TO_LEDGER
            if not type_options or set(type_options)-set(TYPE_TO_LEDGER):
                raise ValueError('Unsupported type taxonomy')
            choices=list(type_options.items())
        return [{'code':label,'description':description} for label,description in choices]
    if task!='event_validity':
        raise ValueError('Unsupported review task')
    options = [
        {'code':'independent_vehicle','description':'A new independently moving vehicle front crosses here; count this vehicle once.'},
        {'code':'false_trigger','description':'Road reflection, light or shadow; no physical vehicle crosses at the target.'},
        {'code':'unknown','description':'Insufficient evidence to determine whether this is an independent vehicle or another trigger.'},
        {'code':'duplicate_unlinked','description':'Another part of a vehicle already observed, but its corresponding event cannot be established.'}]
    options += [{'code':'duplicate:'+alias,'description':f'The target is another part or light of the SAME vehicle as candidate {alias}; count that physical vehicle once.'}
                for alias in evidence.neighbour_aliases]
    return options


def prompt(evidence,task,choices,remaining):
    event = evidence.event
    x,y = event['target_xy']
    text = ('Inspect the supplied nighttime freeway images. Near traffic moves down and right. '
            f'The target crossing is at session t={event["session_time_s"]:.3f}s, original position ({x:g},{y:g}), '
            f'automatic lane {event["automatic_lane"]}. The yellow cross is a FIXED road position, not a vehicle tracker. '
            'Follow the vehicle or feature there at the target time across the supplied images. '
            'Cab, trailer, roof lights and carried cars of a car carrier form ONE traffic unit.\n')
    text += 'Classify the target vehicle body.\n' if task=='vehicle_class' else 'Determine whether this trigger represents a new vehicle front or a duplicate/false observation.\n'
    text += 'Images in order (times share one session clock): '+json.dumps(evidence.describe(),separators=(',',':'))+'\n'
    if task=='event_validity':
        text += 'Nearby automatically recorded events; these are candidates, not verified duplicates:\n'
        text += '\n'.join(f"{alias}: t={e['session_time_s']:.3f}s, gate={e['target_xy']}, automatic lane {e['automatic_lane']}"
                          for alias,e in evidence.neighbour_aliases.items())+'\n'
    if remaining:
        text += (f'You may finish or request evidence; {remaining} retrievals remain. If body/identity evidence is missing, '
                 'choose an earlier/later view or candidate track inspection before deciding unknown. '
                 'Detector track candidates may refer to a neighbouring vehicle; verify identity in the full-frame context.\n')
        text += 'Track candidates: '+json.dumps([{k:t[k] for k in ('alias','box_at_target','automatic_association')}
                                               for t in evidence.tracks],separators=(',',':'))+'\n'
    if evidence.trace:
        text += 'Previously executed tools: '+', '.join(t['action'] for t in evidence.trace)+'\n'
    text += '\n'.join(f'{c["code"]}: {c["description"]}' for c in choices)
    return text


class Reviewer:
    def __init__(self,client,backend,max_tools=2):
        self.client,self.backend,self.max_tools = client,backend,max_tools
        self.call_attempts = 0
        self.calls = []
        self.evidence = None

    def choose(self,text,paths,choices):
        started = time.perf_counter()
        self.call_attempts += 1
        if self.backend=='jev':
            response = self.client.decide(text,paths,[c['description'] for c in choices])
            index = response['choice_index']
        else:
            codes=[c['code'] for c in choices]
            schema = {'type':'object','properties':{'choice':{'type':'string','enum':codes}},
                      'required':['choice'],'additionalProperties':False}
            response = self.client.chat(text+'\nReturn only JSON: {"choice": "exact option code"}.',paths,max_tokens=48,schema=schema)
            choice = response['choices'][0]
            if choice['finish_reason']!='stop':
                raise ValueError('Truncated review decision')
            code = json.loads(choice['message']['content'])['choice']
            if not isinstance(code,str) or code not in codes:
                raise ValueError('Invalid review option')
            index=codes.index(code)
        return choices[index], {'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),
                                'options':choices,'choice_index':index,'latency_s':time.perf_counter()-started,
                                'response':response}

    def run(self,store,case,output,mode='baseline'):
        started = time.perf_counter()
        self.call_attempts = 0
        self.calls = []
        self.evidence = None
        evidence = EventEvidence(store,case['event_id'],output,case,allow_video=mode!='baseline')
        calls, errors, attempted = [],[],0
        self.calls, self.evidence = calls,evidence
        if mode=='context':
            # Required evidence retrieval is an explicit separate condition; it
            # tests extra source information even if a planner never requests it.
            associated = next((t for t in evidence.tracks if t['automatic_association']),None)
            action = 'track:'+associated['alias'] if associated else 'earlier'
            try:
                evidence.execute(action)
            except (ValueError,KeyError) as error:
                errors.append({'action':action,'error':str(error)})
            attempted += 1
        final = final_choices(evidence,case['task'],case.get('options') if case['task']=='vehicle_class' else None)
        for turn in range((self.max_tools if mode=='agent' else 0)+1):
            remaining = self.max_tools-turn if mode=='agent' else 0
            options = list(final)
            if remaining:
                tools = [{'code':'tool:earlier','description':'Inspect four earlier source frames up to 1.2 seconds before the target.'},
                         {'code':'tool:later','description':'Inspect four later source frames up to 1.2 seconds after the target.'}]
                tools += [{'code':'tool:track:'+t['alias'],'description':f"Inspect candidate track {t['alias']}: full crossing context plus magnified body views at source times."}
                          for t in evidence.tracks]
                # The JEV head supports at most 16 choices. Neighbour identities
                # remain fixed throughout the case, regardless of the chosen tool.
                tools += [{'code':'tool:compare:'+alias,'description':f'Inspect source frames around candidate {alias} and the target to compare physical vehicle identity.'}
                          for alias in evidence.neighbour_aliases]
                options += [t for t in tools if t['code'][5:] not in {x['action'] for x in evidence.trace}][:16-len(final)]
            text = prompt(evidence,case['task'],options,remaining)
            if errors:
                text += '\nTool errors: '+json.dumps(errors)
            decision,call = self.choose(text,evidence.paths(),options)
            call['visible_ids'] = list(evidence.visible)
            calls.append(call)
            code = decision['code']
            if code.startswith('tool:'):
                if not remaining:
                    raise ValueError('Tool selected after budget exhaustion')
                action = code[5:]
                attempted += 1
                try:
                    evidence.execute(action)
                except (ValueError,KeyError,StopIteration) as error:
                    errors.append({'action':action,'error':str(error)})
                continue
            parent = None
            label = code
            if code.startswith('duplicate:'):
                label = 'duplicate'
                parent = evidence.neighbour_aliases[code.split(':',1)[1]]['event_id']
            elif code=='duplicate_unlinked':
                label = 'duplicate'
            return {'case_id':case['case_id'],'event_id':case['event_id'],'task':case['task'],
                    'backend':self.backend,'model':'jev-decision' if self.backend=='jev' else self.client.model,
                    'mode':mode,'prediction':label,'same_vehicle_event_id':parent,
                    'prediction_is_validated':False,'calls':calls,'model_calls':len(calls),
                    'tool_attempts':attempted,'tool_calls':len(evidence.trace),'tool_trace':evidence.trace,
                    'tool_errors':errors,'latency_s':time.perf_counter()-started,
                    'evidence':list(evidence.items.values()),'candidate_tracks':evidence.tracks,
                    'candidate_events':{a:e['event_id'] for a,e in evidence.neighbour_aliases.items()}}
        raise ValueError('Review loop ended without a final decision')
