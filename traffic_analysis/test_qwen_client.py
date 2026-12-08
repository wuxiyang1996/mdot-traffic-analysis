"""Protocol tests: run with python -m unittest discover -s traffic_analysis -p test_qwen_client.py."""
import json
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from qwen_client import VLMClient


class ProtocolTests(unittest.TestCase):
    def test_gemma_compatible_signature_preserves_schema_and_images(self):
        schema = {'type': 'object', 'properties': {'label': {'type': 'string'}}}
        response = {'choices': [{'message': {'content': '{"label":"truck"}'}}]}
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'car.jpg'
            image.write_bytes(b'image-bytes')
            client = VLMClient()
            with patch.object(client, 'post', return_value=response) as post:
                self.assertEqual(client.ask('classify', [image], 37, schema), '{"label":"truck"}')
            route, body = post.call_args.args
            self.assertEqual(route, '/chat/completions')
            self.assertEqual(body['max_tokens'], 37)
            self.assertEqual(body['response_format']['json_schema']['schema'], schema)
            self.assertFalse(body['chat_template_kwargs']['enable_thinking'])
            self.assertEqual(body['messages'][0]['content'][1]['image_url']['url'],
                             'data:image/jpeg;base64,aW1hZ2UtYnl0ZXM=')

    def test_gemma_does_not_receive_qwen_template_options(self):
        with tempfile.TemporaryDirectory() as directory:
            access = Path(directory) / 'access.json'
            access.write_text(json.dumps({'model': 'gemma-test', 'api_key': 'test', 'base_url': 'https://example.invalid/v1/'}))
            client = VLMClient(access_file=access, qwen=False)
            with patch.object(client, 'post', return_value={}) as post:
                client.chat('test')
            self.assertEqual(client.base_url, 'https://example.invalid/v1')
            self.assertEqual(post.call_args.args[1]['model'], 'gemma-test')
            self.assertNotIn('chat_template_kwargs', post.call_args.args[1])

    def test_jev_applies_bias_temperature_and_disables_probability_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'adapter_vllm').mkdir()
            (root / 'adapter_vllm/decision_head.json').write_text(json.dumps({
                'slots': {'ranges': {'choice': [0, 2]}}, 'verbalizer_ids': [32, 33], 'bias': [0, 2]}))
            (root / 'calibration.json').write_text('{"per_kind":{"choice":2}}')
            raw = {'choices': [{'logprobs': {'content': [{'top_logprobs': [
                {'token': 'token_id:32', 'logprob': -1}, {'token': 'token_id:33', 'logprob': -1}]}]}}]}
            client = VLMClient()
            with patch.dict(os.environ, QWEN_MODEL_DIR=directory), patch.object(client, 'post', return_value=raw) as post:
                reply = client.decide('target scene', [], ['car', 'truck'])
            route, body = post.call_args.args
            self.assertEqual(route, '/chat/completions')
            self.assertEqual(body['model'], 'jev-decision')
            self.assertEqual(body['top_k'], 0)
            self.assertEqual(body['top_p'], 1)
            self.assertFalse(body['add_generation_prompt'])
            self.assertEqual(reply['choice_index'], 1)
            self.assertAlmostEqual(reply['probabilities'][1], 0.7310585786)
            raw['choices'][0]['logprobs']['content'][0]['top_logprobs'].pop()
            with patch.dict(os.environ, QWEN_MODEL_DIR=directory), patch.object(client, 'post', return_value=raw):
                with self.assertRaisesRegex(ValueError, 'omitted'):
                    client.decide('scene', [], ['car', 'truck'])


if __name__ == '__main__':
    unittest.main()
