"""Overlap identical CPU preparation with unchanged causal GPU prediction.

FoREST still uses its original predictor/CLIP/memory update, strictly in order.
Only images are prefetched for FoREST. ProcVLM and Robometer prepare the same
processor tensors ahead of the forward call; no labels enter this interface.
"""
from concurrent.futures import ThreadPoolExecutor
import math
from .common import sha
from experiments.group5_memoryfps_20261115.backend import Backend as Native
from experiments.group5_memoryfps_20261115.protocol import image_slots
from experiments.group2_nomemory_20261115.protocol import parse_progress


class Backend:
    def __init__(self,info):
        self.native=Native(info);self.name=info['model'];self.audit=self.native.audit
        self.execution_audit=dict(implementation='cpu-prefetch-native-forward-v1',source_sha256=sha(__file__),
            native_initialization=self.audit,cpu_future_depth=3,cpu_prepare_workers=2,
            image_decode_workers=4,batch_unchanged=True,history_unchanged=True)
        self.preparers=ThreadPoolExecutor(max_workers=2)
        self.decoders=ThreadPoolExecutor(max_workers=4)
        self.pending={};self.episode=None;self.batch_size=None

    def drain(self):
        for future in self.pending.values():future.result()
        self.pending.clear()

    def begin(self,episode):
        self.drain();self.native.begin(episode);self.episode=episode;self.batch_size=None

    def rebuild_step(self,i):self.native.rebuild_step(i)

    def prepare(self,steps):
        e=self.episode;n=self.native
        slots=[image_slots(e,i,self.name) for i in steps]
        paths=[e['images'][i][v] for ss in slots for i,v in ss]
        frames=list(self.decoders.map(n.image,paths))
        if self.name=='forest':return None,slots
        if self.name=='robometer-4b':
            assert len(steps)==1,'Preserve validated singleton Robometer inference'
            batch=n.loader.api.progress_batch(n.processor,[(e['task'],frames)])
        else:
            from experiments.soc35_model_caches_20261114.proc_data import chat_prompt
            n.processor.tokenizer.padding_side='left'
            batch=n.processor(text=[chat_prompt(n.processor,e['task'])]*len(steps),images=frames,
                return_tensors='pt',padding=True,min_pixels=4096,max_pixels=65536)
        assert 'labels' not in batch and 'past_key_values' not in batch
        assert batch['image_grid_thw'].shape[0]==len(paths)
        assert batch['input_ids'].shape[1]<=n.cfg['max_length']
        return dict(batch),slots

    def predict_many(self,steps):
        assert steps==list(range(steps[0],steps[-1]+1))
        size=self.batch_size or len(steps);self.batch_size=size
        stop=len(self.episode['images'])
        for start in range(steps[0],min(stop,steps[0]+size*3),size):
            key=tuple(range(start,min(start+size,stop)))
            if key not in self.pending:self.pending[key]=self.preparers.submit(self.prepare,list(key))
        batch,slots=self.pending.pop(tuple(steps)).result()
        if self.name=='forest':return self.native.predict_many(steps)
        return self.forward(batch,slots,steps)

    def forward(self,batch,slots,steps):
        import torch
        n=self.native;e=self.episode
        lengths=batch['attention_mask'].sum(dim=1).tolist()
        batch={k:v.to('cuda') if torch.is_tensor(v) else v for k,v in batch.items()}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            if self.name=='robometer-4b':
                api=n.loader.api;logits=api.current_logits(n.model,batch)
                assert logits.shape==(1,10)
                values=[float(api.progress_values(logits).item())]
                raw=[dict(progress_logits=logits.float().cpu().tolist()[0])]
            else:
                width=batch['input_ids'].shape[1]
                output=n.model.generate(**batch,max_new_tokens=32,do_sample=False,use_cache=True,
                    temperature=None,top_p=None,top_k=None)
                raw=n.processor.tokenizer.batch_decode(output[:,width:],skip_special_tokens=True)
                values=[parse_progress(x) for x in raw]
        return [dict(prediction=p,raw_response=r,input_audit=dict(playback_step=i,playback_position=e['positions'][i],
            input_playback_slots=ss,input_images=len(ss),input_tokens=int(length)))
            for i,ss,length,p,r in zip(steps,slots,lengths,values,raw)]
