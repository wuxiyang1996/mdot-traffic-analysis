"""Resident Gemma crop review using one forward pass and five declared labels."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Gemma4UnifiedForConditionalGeneration

from .common import save_json, timing

LABELS = dict(A='passenger_vehicle', B='truck', C='bus', D='motorcycle', E='uncertain')
PROMPT = ('Classify the central physical road vehicle in this crop. A truck with a trailer is one truck. '
          'A: passenger car, SUV, minivan or pickup. B: heavy truck, semi, box truck or freight carrier. '
          'C: bus or coach. D: motorcycle. E: not a vehicle or insufficient visible evidence. '
          'Return the single best letter A, B, C, D or E.\nAnswer:')


def sync():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


class GemmaReviewer:
    def __init__(self, model_dir, precision='bf16'):
        self.precision = precision
        self.soft_tokens = 280
        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(str(model_dir),local_files_only=True)
        self.processor.tokenizer.padding_side = 'left'
        kwargs = dict(local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
        if precision == 'nf4':
            kwargs.update(device_map={'':0},quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        else:
            kwargs.update(device_map='auto',max_memory={i:'18GiB' for i in range(torch.cuda.device_count())})
        self.model = Gemma4UnifiedForConditionalGeneration.from_pretrained(str(model_dir),**kwargs).eval()
        tokens = [self.processor.tokenizer.encode(k,add_special_tokens=False) for k in LABELS]
        if any(len(t)!=1 for t in tokens):
            raise ValueError('Label letters are not single tokens in this tokenizer')
        self.label_ids = [t[0] for t in tokens]
        self.load_s = time.perf_counter()-started
        self.checkpoint = json.loads((Path(model_dir)/'download_receipt.json').read_text())

    def prepare(self, events):
        started=time.perf_counter()
        images=[]
        for event in events:
            with Image.open(event['crop']) as im:
                im=im.convert('RGB');im.thumbnail((384,384));images.append([im.copy()])
        text=[self.processor.image_token+'\n'+PROMPT for _ in images]
        inputs=self.processor(text=text,images=images,padding=True,return_tensors='pt',
                              images_kwargs={'max_soft_tokens':self.soft_tokens})
        return inputs,time.perf_counter()-started

    def classify_prepared(self, events, prepared):
        inputs,preprocess_s=prepared
        started=time.perf_counter()
        inputs=inputs.to(self.model.device).to(dtype=torch.bfloat16)
        with torch.inference_mode():
            logits=self.model(**inputs,logits_to_keep=1,use_cache=False).logits[:,-1,self.label_ids]
            scores=torch.softmax(logits.float(),dim=-1).cpu().numpy()
        sync();finished=time.perf_counter()
        results=[]
        for event,score in zip(events,scores):
            choice=int(np.argmax(score))
            results.append(dict(event_id=event['event_id'],camera=event['camera'],
                                gemma_class=list(LABELS.values())[choice],
                                choice_scores={k:float(v) for k,v in zip(LABELS,score)},
                                score_note='Softmax over five forced-choice letters, not calibrated confidence'))
        return results,dict(preprocess_s=preprocess_s,forward_s=finished-started,
                            response_s=preprocess_s+finished-started,batch_size=len(events),
                            padded_input_tokens=int(inputs['input_ids'].shape[-1]))

    def classify(self, events):
        return self.classify_prepared(events,self.prepare(events))

    def classify_many(self, events, batch_size, prefetch=False):
        if not prefetch:
            for index in range(0,len(events),batch_size):
                yield self.classify(events[index:index+batch_size])
            return
        if not events:return
        # Only the CPU processor runs in this thread; model/GPU calls stay on
        # the main thread. At most one next batch is prepared in advance.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(self.prepare,events[:batch_size])
            for index in range(0,len(events),batch_size):
                prepared=future.result()
                batch=events[index:index+batch_size]
                following=events[index+batch_size:index+2*batch_size]
                if following:future=pool.submit(self.prepare,following)
                yield self.classify_prepared(batch,prepared)

    def benchmark(self, events, out, batch_sizes=(1,8), repeats=2, prefetch=False):
        out.mkdir(parents=True,exist_ok=False)
        # One deterministic, identical crop set for every batch/precision.
        events=sorted([e for e in events if 'crop' in e],key=lambda e:(e['t_sec'],e['camera'],e['event_id']))
        if not events:
            raise ValueError('No freeway crossing crops to review')
        self.classify(events[:1])
        reports=[]
        for batch_size in batch_sizes:
            for repeat in range(repeats):
                for i in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(i)
                sync();start=time.perf_counter();responses=[];outputs=[]
                for result,latency in self.classify_many(events,batch_size,prefetch):
                    outputs.extend(result);responses.append(latency)
                sync();wall=time.perf_counter()-start
                row=dict(batch_size=batch_size,repeat=repeat,precision=self.precision,image_soft_tokens=self.soft_tokens,vehicles=len(events),
                         cpu_prefetch=prefetch,latency_definition='CPU preparation plus GPU service; no request queue wait; preprocessing may overlap the prior batch',
                         wall_s=wall,vehicle_reviews_per_minute=len(events)*60/wall,
                         response_latency=timing([r['response_s'] for r in responses]),
                         forward_latency=timing([r['forward_s'] for r in responses]),
                         torch_peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                         torch_peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())])
                reports.append(row)
                save_json(out/f'batch{batch_size}_repeat{repeat}.json',dict(metrics=row,batches=responses,outputs=outputs))
                print(json.dumps(row),flush=True)
        save_json(out/'summary.json',dict(checkpoint=self.checkpoint,precision=self.precision,
            model_load_s=self.load_s,prompt=PROMPT,method='Gemma next-token forced-choice scoring; no autoregressive JSON',
            accuracy_evaluated=False,runs=reports))
        return reports
