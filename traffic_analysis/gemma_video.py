"""Run local Gemma 4 12B on timestamped samples from a captured traffic video.

This is a visual-inference smoke test, not a validated crossing counter. Sampled
visible counts must never be summed into traffic flow. Speed requires calibration.
"""
import argparse
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def sample_frames(video, count, folder):
    import av
    with av.open(str(video)) as reader:
        stream = reader.streams.video[0]
        if stream.duration is None:
            raise ValueError('Input must be a finite video with a known duration')
        duration = float(stream.duration * stream.time_base)
        targets = [duration * (i + .5) / count for i in range(count)]
        selected = []
        first = last = None
        for frame in reader.decode(stream):
            if frame.pts is None:
                raise ValueError('Missing frame presentation timestamp')
            stamp = float(frame.pts * frame.time_base)
            if last is not None and stamp <= last:
                raise ValueError('Non-monotonic frame time')
            last = stamp
            if first is None:
                first = stamp
            relative = stamp - first
            if relative + 1e-6 >= targets[len(selected)]:
                path = folder/f'frame_{len(selected):02d}.jpg'
                frame.to_image().save(path, quality=95)
                selected.append(dict(frame=len(selected), pts_s=stamp, t_sec=relative,
                                     path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if len(selected) == count:
                    break
    if len(selected) != count:
        raise ValueError(f'Only obtained {len(selected)} of {count} requested samples')
    return selected, duration


def prompt_for(task, samples):
    labels = ', '.join(f"frame {s['frame']} at {s['t_sec']:.3f} s" for s in samples)
    fields = '"frame": integer, "visible_vehicle_count": integer or null'
    if task == 'freeway':
        fields += ', "passenger_vehicles": integer or null, "trucks": integer or null, "other_or_uncertain": integer or null'
    return (
        f'These are ordered samples of one {task} traffic camera: {labels}. '
        'Count visible physical vehicles independently in each image; one truck with its trailer is one vehicle. '
        'Use null when occlusion or resolution prevents a defensible count. '
        'Return only JSON: {"scene": "brief description", "frames": [{'+fields+'}], '
        '"limitations": ["brief observed limitations"]}. '
        'Do not sum frame counts: a vehicle may appear repeatedly. Do not infer total passing vehicles, '
        'hourly flow, lane calibration, or speed from these sparse images.'
    )


def validate_output(value, task, count):
    if not isinstance(value, dict) or not isinstance(value.get('frames'), list):
        raise ValueError('Expected an object with a frames list')
    rows = value['frames']
    if len(rows) != count or [r.get('frame') for r in rows if isinstance(r, dict)] != list(range(count)):
        raise ValueError('Missing, repeated, or unordered frame IDs')
    keys = ['visible_vehicle_count']
    if task == 'freeway':
        keys += ['passenger_vehicles', 'trucks', 'other_or_uncertain']
    for row in rows:
        for key in keys:
            if key not in row or (row[key] is not None and (type(row[key]) is not int or row[key] < 0)):
                raise ValueError(f'{key} must be a nonnegative integer or null')
        if task == 'freeway' and all(row[k] is not None for k in keys):
            if row['visible_vehicle_count'] != sum(row[k] for k in keys[1:]):
                raise ValueError('Vehicle class counts do not sum to visible_vehicle_count')


def response_json_text(response):
    return response.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()


def complete_json(response):
    try:
        return isinstance(json.loads(response_json_text(response)), dict)
    except json.JSONDecodeError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[1]/'.models/Gemma-4-12B')
    p.add_argument('--task', choices=['freeway', 'intersection'], default='freeway')
    p.add_argument('--frames', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--gpu-memory-gib', type=int, default=18, help='Weight placement cap per visible GPU')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    a = p.parse_args()
    if not 1 <= a.frames <= 16:
        p.error('--frames must be between 1 and 16')
    a.output.mkdir(parents=True, exist_ok=False)
    record = dict(status='preparing', started_utc=datetime.now(timezone.utc).isoformat(),
                  video=str(a.video.resolve()), model_path=str(a.model.resolve()), task=a.task,
                  validated_traffic_metrics=False, metric_scope='per-frame visible counts only',
                  unique_crossing_count=None, flow_vehicles_per_hour=None, speed_mph=None)
    result_path = a.output/'result.json'

    def save():
        result_path.write_text(json.dumps(record, indent=2)+'\n')

    save()
    try:
        samples, duration = sample_frames(a.video, a.frames, a.output)
        prompt = prompt_for(a.task, samples)
        record.update(samples=samples, video_duration_s=duration, prompt=prompt,
                      video_sha256=hashlib.sha256(a.video.read_bytes()).hexdigest())
        if a.prepare_only:
            record['status'] = 'prepared_only'
            save()
            return
        import torch
        from transformers import (AutoProcessor, Gemma4UnifiedForConditionalGeneration,
                                  StoppingCriteria, StoppingCriteriaList)
        if not torch.cuda.is_available():
            raise RuntimeError('No allocated CUDA GPU; submit gemma_smoke.sbatch through Slurm')
        record['versions'] = {m: importlib.metadata.version(m) for m in ('torch', 'transformers', 'av', 'accelerate')}
        record['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        receipt = a.model/'download_receipt.json'
        if receipt.exists():
            record['checkpoint'] = json.loads(receipt.read_text())
        record['status'] = 'loading_model'
        save()
        started = time.monotonic()
        processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True)
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            str(a.model), local_files_only=True, dtype=torch.bfloat16, device_map='auto',
            max_memory={i: f'{a.gpu_memory_gib}GiB' for i in range(torch.cuda.device_count())},
            attn_implementation='sdpa').eval()
        record['load_seconds'] = time.monotonic() - started
        record['device_map'] = {k: str(v) for k, v in model.hf_device_map.items()}
        if processor.chat_template:
            record['prompt_format'] = 'official_chat_template'
            content = [{'type': 'image', 'url': s['path']} for s in samples]
            content.append({'type': 'text', 'text': prompt})
            inputs = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                                   add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors='pt',
                                                   enable_thinking=False)
        else:
            # The pretrained checkpoint has no chat template: use its native
            # image tokens and plain completion, never borrow the IT template.
            from PIL import Image
            record['prompt_format'] = 'plain_completion_no_chat_template'
            images = [Image.open(s['path']).convert('RGB') for s in samples]
            text = '\n'.join([processor.image_token] * len(images)) + '\n' + prompt + '\nAnswer:\n'
            record['completion_prompt'] = text
            inputs = processor(text=text, images=images, return_tensors='pt')
        inputs = inputs.to(model.device)
        # Match floating visual input dtype while preserving integer token tensors.
        inputs = inputs.to(dtype=torch.bfloat16)
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
        record['status'] = 'inferencing'
        record['max_new_tokens'] = a.max_new_tokens
        record['stop_after_complete_json'] = True
        save()
        started = time.monotonic()

        class StopAtJSON(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                response = processor.decode(input_ids[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
                return complete_json(response)

        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                                       stopping_criteria=StoppingCriteriaList([StopAtJSON()]))
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
        record['inference_seconds'] = time.monotonic() - started
        output_ids = generated[0, inputs['input_ids'].shape[-1]:]
        response = processor.decode(output_ids, skip_special_tokens=True).strip()
        record.update(raw_response=response, input_tokens=inputs['input_ids'].shape[-1],
                      output_tokens=len(output_ids), reached_token_limit=len(output_ids) >= a.max_new_tokens,
                      peak_gpu_allocated_bytes=[
                          torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())])
        # Preserve raw output and flag invalid JSON; never silently invent values.
        text = response_json_text(response)
        try:
            record['model_output'] = json.loads(text)
            validate_output(record['model_output'], a.task, a.frames)
            record['status'] = 'inferred_unvalidated'
        except json.JSONDecodeError:
            record['status'] = 'inferred_invalid_json'
        except ValueError as error:
            record.update(status='inferred_invalid_schema', schema_error=str(error))
        record['completed_utc'] = datetime.now(timezone.utc).isoformat()
    except BaseException as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise
    save()
    print(json.dumps({k: record[k] for k in ('status', 'gpus', 'load_seconds', 'inference_seconds', 'raw_response')}), flush=True)


if __name__ == '__main__':
    main()
