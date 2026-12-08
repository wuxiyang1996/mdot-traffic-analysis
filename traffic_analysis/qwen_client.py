"""OpenAI-compatible replacement for the supplied Gemma client's ask() function."""
import base64
import json
import math
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


class VLMClient:
    def __init__(self, base_url=None, model=None, api_key=None, access_file=None,
                 qwen=True, timeout=180):
        config = json.loads(Path(access_file).read_text()) if access_file else {}
        self.base_url = (base_url or config.get('base_url') or
                         os.environ.get('QWEN_BASE_URL', 'http://127.0.0.1:8027/v1')).rstrip('/')
        self.model = model or config.get('model') or os.environ.get('QWEN_MODEL', 'autotrust/JEV-27B-VL')
        self.api_key = api_key or config.get('api_key') or os.environ.get('QWEN_API_KEY', '')
        self.qwen = qwen
        self.timeout = timeout

    @staticmethod
    def image_url(path):
        mime = mimetypes.guess_type(str(path))[0] or 'image/jpeg'
        return f'data:{mime};base64,' + base64.b64encode(Path(path).read_bytes()).decode()

    def post(self, route, body):
        headers = {'Content-Type': 'application/json', 'User-Agent': 'mdot-vlm-client/1'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        for attempt in range(4):
            request = urllib.request.Request(self.base_url + route,
                                             data=json.dumps(body).encode(), headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 503) or attempt == 3:
                    raise RuntimeError(f'HTTP {error.code}: {error.read().decode(errors="replace")[:1500]}') from error
                retry = error.headers.get('Retry-After', '')
                time.sleep(min(float(retry), 60) if retry.isdigit() else 2 ** attempt)

    def chat(self, prompt, image_paths=(), max_tokens=200, schema=None):
        content = [{'type': 'text', 'text': prompt}]
        content += [{'type': 'image_url', 'image_url': {'url': self.image_url(p)}} for p in image_paths]
        body = {'model': self.model, 'messages': [{'role': 'user', 'content': content}],
                'max_tokens': max_tokens, 'temperature': 0}
        if self.qwen:
            body['chat_template_kwargs'] = {'enable_thinking': False}
        if schema:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': schema}}
        return self.post('/chat/completions', body)

    def ask(self, prompt, image_paths=(), max_tokens=200, schema=None):
        return self.chat(prompt, image_paths, max_tokens, schema)['choices'][0]['message']['content']

    def decide(self, prompt, image_paths, options):
        """JEV System 1 via standard vLLM, using the model card's client-side calibration.

        Native A-P labels only. This avoids the upstream /decide wrapper's dependency
        on a different vLLM development server layout. Probabilities are not validated
        confidence estimates for this traffic domain.
        """
        if not 2 <= len(options) <= 16 or any('\n' in x for x in options):
            raise ValueError('Use 2-16 single-line choice options')
        directory = Path(os.environ.get('QWEN_MODEL_DIR',
                         Path(__file__).resolve().parents[1] / '.models/JEV-27B-VL'))
        head = json.loads((directory / 'adapter_vllm/decision_head.json').read_text())
        temperature = json.loads((directory / 'calibration.json').read_text())['per_kind']['choice']
        start = head['slots']['ranges']['choice'][0]
        ids = head['verbalizer_ids'][start:start + len(options)]
        content = [{'type': 'text', 'text': '[kind] choice\n[state] ' + prompt}]
        content += [{'type': 'image_url', 'image_url': {'url': self.image_url(p)}} for p in image_paths]
        content.append({'type': 'text', 'text': '\n[question] Which option best describes the target event?\n[options]\n' +
                        '\n'.join(f'{chr(65+i)}) {x}' for i, x in enumerate(options)) + '\n[decision]:'})
        raw_template = ("{%- for m in messages -%}{%- for c in m['content'] -%}"
                        "{%- if c['type'] == 'text' -%}{{ c['text'] }}{%- else -%}"
                        "<|vision_start|><|image_pad|><|vision_end|>{%- endif -%}{%- endfor -%}{%- endfor -%}")
        response = self.post('/chat/completions', {
            'model': 'jev-decision', 'messages': [{'role': 'user', 'content': content}],
            'chat_template': raw_template, 'add_generation_prompt': False, 'add_special_tokens': False,
            'max_tokens': 1, 'temperature': 1.0, 'top_k': 0, 'top_p': 1.0,
            'min_p': 0.0, 'repetition_penalty': 1.0,
            'logprobs': True, 'top_logprobs': len(options), 'allowed_token_ids': ids,
            'return_tokens_as_token_ids': True})
        tokens = response['choices'][0]['logprobs']['content'][0]['top_logprobs']
        lp = {int(t['token'].split(':')[1]): t['logprob'] for t in tokens}
        if not set(ids) <= lp.keys():
            raise ValueError('Server omitted choice logprobs; cannot calibrate a truncated distribution')
        z = [(lp[t] + head['bias'][start + i]) / temperature for i, t in enumerate(ids)]
        if not all(math.isfinite(x) for x in z):
            raise ValueError('Non-finite decision logits')
        weights = [math.exp(x - max(z)) for x in z]
        probs = [x / sum(weights) for x in weights]
        best = max(range(len(probs)), key=probs.__getitem__)
        return {'kind': 'choice', 'options': options, 'probabilities': probs,
                'choice_index': best, 'choice': options[best], 'model': 'jev-decision',
                'protocol': 'jev27-bare-v1', 'usage': response.get('usage'), 'raw_response': response}


def ask(prompt, image_paths=(), max_tokens=200, schema=None):
    """Same call signature and string return type as cerra-gemma-api-xiyang/client.py."""
    return VLMClient(access_file=os.environ.get('QWEN_ACCESS_FILE')).ask(prompt, image_paths, max_tokens, schema)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompt')
    parser.add_argument('images', nargs='*')
    args = parser.parse_args()
    print(ask(args.prompt, args.images))
