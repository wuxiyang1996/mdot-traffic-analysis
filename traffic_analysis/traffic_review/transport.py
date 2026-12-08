"""OpenAI-compatible transport with one auditable entry per actual HTTP attempt."""
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..qwen_client import VLMClient


class MeteredClient(VLMClient):
    def __init__(self,*args,audit_file=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.http_attempts = []
        self.audit_file = Path(audit_file) if audit_file else None
        if self.audit_file:self.audit_file.parent.mkdir(parents=True,exist_ok=True)

    def _journal(self,event,record):
        if self.audit_file:
            with self.audit_file.open('a') as stream:
                stream.write(json.dumps(dict(record,event=event))+'\n')
                stream.flush();os.fsync(stream.fileno())

    def post(self,route,body):
        headers = {'Content-Type':'application/json','User-Agent':'mdot-vlm-client/1'}
        if self.api_key: headers['Authorization'] = 'Bearer '+self.api_key
        for attempt in range(4):
            record = {'route':route,'model':body.get('model'),'attempt_in_operation':attempt+1,
                      'started_utc':datetime.now(timezone.utc).isoformat()}
            if self.audit_file:record['attempt_id']=uuid.uuid4().hex
            started = time.perf_counter()
            request = urllib.request.Request(self.base_url+route,data=json.dumps(body).encode(),headers=headers)
            retry_delay = None
            # Persist before dispatch: a killed process leaves an explicit
            # started-but-unfinished attempt, never an invented zero-cost call.
            self._journal('started',record)
            try:
                with urllib.request.urlopen(request,timeout=self.timeout) as response:
                    record['http_status'] = response.status
                    return json.load(response)
            except urllib.error.HTTPError as error:
                record['http_status'] = error.code
                if error.code not in (429,503) or attempt == 3:
                    raise RuntimeError(f'HTTP {error.code}: {error.read().decode(errors="replace")[:1500]}') from error
                retry = error.headers.get('Retry-After','')
                retry_delay = min(float(retry),60) if retry.isdigit() else 2**attempt
                record['retry_delay_s'] = retry_delay
                error.close()
            except Exception as error:
                record['error_type'] = type(error).__name__
                raise
            finally:
                record['latency_s'] = time.perf_counter()-started
                self.http_attempts.append(record)
                self._journal('finished',record)
            if retry_delay is not None: time.sleep(retry_delay)
