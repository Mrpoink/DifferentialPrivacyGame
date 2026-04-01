import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LoadModel:
    
    def __init__(self, model_name, device = "cpu"):
        
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            dtype=torch.bfloat16, 
            device_map=device
        )
        
    def inference(self, prompt, max_output_len=512):
        
        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        
        inputs = self.tokenizer.apply_chat_template(
            prompt, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_output_len,
                # Increase penalty to break the loop
                repetition_penalty=1.5, 
                do_sample=True,
                temperature=0.7, # Lower temperature = less "rambling"
                top_p=0.8,
                # Force the model to stop at the end of a sentence
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response_tokens = outputs[0][len(inputs['input_ids'][0]):]
        response_text = self.tokenizer.decode(response_tokens, skip_special_tokens=True)
        
        
        return response_text.split('\n')[0].strip()
    
    