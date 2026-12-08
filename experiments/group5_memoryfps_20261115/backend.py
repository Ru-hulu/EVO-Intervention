"""Native causal history; batched windows are used only after numerical testing."""
import hashlib
from .common import sha
from .protocol import image_slots
from experiments.soc_disrupted_eval_20261115.backend import Backend as NativeBackend
from experiments.group2_nomemory_20261115.protocol import parse_progress


class Backend(NativeBackend):
    def __init__(self,info):
        super().__init__(info)
        self.audit.update(backend_sha256=sha(__file__),singleton=self.name=='forest',
            batch_policy='same native windows; require batch/singleton max error <= 0.002',
            frame_rate_experiment=True)

    def predict_many(self,steps):
        if self.name=='forest' or len(steps)==1:
            return [self.predict(i) for i in steps]
        import torch
        e=self.episode
        slots=[image_slots(e,i,self.name) for i in steps]
        paths=[[e['images'][i][v] for i,v in ss] for ss in slots]
        frames=[self.image(p) for row in paths for p in row]
        if self.name=='robometer-4b':
            api=self.loader.api
            batch=dict(api.progress_batch(self.processor,[(e['task'],frames[i*10:(i+1)*10]) for i in range(len(steps))]))
            token=self.processor.tokenizer.convert_tokens_to_ids('<|prog_token|>')
            assert ((batch['input_ids']==token).sum(dim=1)==8).all()
        else:
            from experiments.soc35_model_caches_20261114.proc_data import chat_prompt
            self.processor.tokenizer.padding_side='left'
            batch=dict(self.processor(text=[chat_prompt(self.processor,e['task'])]*len(steps),images=frames,
                return_tensors='pt',padding=True,min_pixels=4096,max_pixels=65536))
        assert 'labels' not in batch and 'past_key_values' not in batch
        assert batch['image_grid_thw'].shape[0]==sum(map(len,slots))
        assert batch['input_ids'].shape[1]<=self.cfg['max_length']
        lengths=batch['attention_mask'].sum(dim=1).tolist()
        batch={k:v.to('cuda') if torch.is_tensor(v) else v for k,v in batch.items()}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            if self.name=='robometer-4b':
                logits=api.current_logits(self.model,batch)
                assert logits.shape==(len(steps),10)
                values=api.progress_values(logits).float().cpu().tolist()
                raw=[dict(progress_logits=x) for x in logits.float().cpu().tolist()]
            else:
                width=batch['input_ids'].shape[1]
                output=self.model.generate(**batch,max_new_tokens=32,do_sample=False,use_cache=True,
                    temperature=None,top_p=None,top_k=None)
                raw=self.processor.tokenizer.batch_decode(output[:,width:],skip_special_tokens=True)
                values=[parse_progress(x) for x in raw]
        return [dict(prediction=value,raw_response=response,input_audit=dict(playback_step=i,
            playback_position=e['positions'][i],input_playback_slots=ss,input_images=len(ss),input_tokens=int(n)))
            for i,ss,n,value,response in zip(steps,slots,lengths,values,raw)]
