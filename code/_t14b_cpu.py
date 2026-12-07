"""Can a 4-bit model be prepped on CPU and then moved to GPU (saves ~1.5GB peak)?"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

M = "/home/liyang/agent_idea/_models_dl/models/Qwen2.5-14B-Instruct"
tok = AutoTokenizer.from_pretrained(M)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                           bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(
    M, quantization_config=quant, device_map="cpu", dtype=torch.float16)
print("loaded on cpu", flush=True)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]))
print("prepped on cpu", flush=True)
model = model.to("cuda")
torch.cuda.synchronize()
print("moved to cuda; used MiB =",
      torch.cuda.memory_allocated() // 2**20, flush=True)
ids = torch.tensor([[1] * 512]).cuda()
out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
out.loss.backward()
torch.cuda.synchronize()
print("forward+backward ok; peak MiB =",
      torch.cuda.max_memory_allocated() // 2**20, flush=True)