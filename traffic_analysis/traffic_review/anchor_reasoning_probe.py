"""One source-selected protocol probe, separate from the frozen point comparison."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .anchor_point_review import BACKENDS, CONDITIONS, DATA, ordered_options, prompt, read, rows
from .prepare import digest
from .transport import MeteredClient

RUNS=Path('traffic_analysis/traffic_review_runs')
OUTPUT=RUNS/'anchor_reasoning_probe_v1'


def main():
    manifest=read(DATA/'inputs.json')
    # Do not contend with any timed point-comparison request.
    for backend in BACKENDS:
        for condition in CONDITIONS:
            run=RUNS/f'anchor_point_{backend}_{condition}_v1'
            records=rows(run/'results.jsonl')
            assert len(records)==len(manifest['cases'])
            journal=rows(run/'http_journal.jsonl')
            assert sum(r['event']=='started' for r in journal)==sum(r['event']=='finished' for r in journal)
    if OUTPUT.exists():raise ValueError('Preserve the previous probe')
    case=min(manifest['cases'],key=lambda c:hashlib.sha256(c['case_id'].encode()).hexdigest())
    run=RUNS/'anchor_point_qwen_anchor_crop_v1'
    previous=next(r for r in rows(run/'results.jsonl') if r['case_id']==case['case_id'])
    assert not previous.get('error')
    evidence=previous['evidence']
    for f in evidence:assert digest(Path(f['path']))==f['sha256']
    model_dir=Path('.models/JEV-27B-VL');config={
        'frozen_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Protocol and latency capability only; one reused case cannot establish quality.',
        'selection':'Lowest SHA-256 of case_id among all 58 frozen source anchors, without reading references.',
        'case_id':case['case_id'],'manifest_sha256':digest(DATA/'inputs.json'),
        'source_comparison_results_sha256':digest(run/'results.jsonl'),
        'enable_thinking':True,'reasoning_effort':'low','max_tokens':768,'response_format':None,
        'model_config_sha256':digest(model_dir/'config.json'),'chat_template_sha256':digest(model_dir/'chat_template.jinja'),
        'code_sha256':digest(Path(__file__)),'client_sha256':digest(Path('traffic_analysis/qwen_client.py')),
        'transport_sha256':digest(Path(__file__).with_name('transport.py')),'new_astra_tasks':0,'independent_validation':False}
    OUTPUT.mkdir();(OUTPUT/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    client=MeteredClient(qwen=True,timeout=300,audit_file=OUTPUT/'http_journal.jsonl')
    options=ordered_options(case['case_id']);text=prompt(case,options)+'\nIn the final answer, return only JSON: {"label": "one option key"}.'
    content=[{'type':'text','text':text}]+[{'type':'image_url','image_url':{'url':client.image_url(f['path'])}} for f in evidence]
    row={'case_id':case['case_id'],'event_id':case['event_id'],'evidence':evidence,
        'prompt':text,'options':options,'prediction':None,'prediction_is_validated':False,'model_calls':1}
    start=time.perf_counter()
    try:
        response=client.post('/chat/completions',{'model':client.model,'messages':[{'role':'user','content':content}],
            'max_tokens':768,'temperature':0,'chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':'low'}})
        row['response']=response;choice=response['choices'][0];message=choice['message'];value=message['content'].strip()
        row['reasoning_boundary_present']='</think>' in value
        if '</think>' in value:value=value.rsplit('</think>',1)[1].strip()
        if value.startswith('```json') and value.endswith('```'):value=value[7:-3].strip()
        if choice['finish_reason']!='stop':raise ValueError('Probe did not complete within the frozen output budget')
        answer=json.loads(value)
        if set(answer)!={'label'} or answer['label'] not in options:raise ValueError('Invalid final answer')
        row['prediction']=answer['label']
    except Exception as error:row['error']=f'{type(error).__name__}: {error}'
    row.update(http_attempts=client.http_attempts,http_requests=len(client.http_attempts),
        latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat(),
        probe_protocol_completed=not bool(row.get('error')),quality_claim=False)
    (OUTPUT/'results.jsonl').write_text(json.dumps(row)+'\n')
    (OUTPUT/'source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k:row.get(k) for k in ('case_id','prediction','http_requests','latency_s','reasoning_boundary_present','error','quality_claim')}))


if __name__=='__main__':main()
