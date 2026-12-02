"""Device-agnostic loading and prompting for the baseline and probe scripts (CUDA, Apple MPS, or CPU).

The rest of src/ is CUDA-only (and uses cached vision features); these helpers use the plain processor path with the
same image size (224 x 224 -> 64 tokens per frame) so the 3B and 7B models can be run anywhere, including a Mac.
"""
import os
import numpy as np
import torch

MODELS = {'3b': 'Qwen/Qwen2.5-VL-3B-Instruct', '7b': 'Qwen/Qwen2.5-VL-7B-Instruct',
          '32b': 'Qwen/Qwen2.5-VL-32B-Instruct',   # ~66 GB in bf16: one 80 GB A100, or --quant 4bit (~20 GB) on a 40 GB one
          '72b': 'Qwen/Qwen2.5-VL-72B-Instruct'}   # ~146 GB in bf16: --quant 4bit (~42 GB) on an 80 GB A100, or --multi_gpu
HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.dirname(os.path.abspath(__file__))


def pick_device(name='auto'):
    if name != 'auto':
        return name
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def pick_dtype(device, name='auto'):
    if name != 'auto':
        return getattr(torch, name)
    if device == 'cuda':   # T4 / V100 have no native bfloat16: use float16 there (A100, L4, H100: bfloat16)
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return {'mps': torch.float16}.get(device, torch.float32)


def load(model='3b', device='auto', dtype='auto', lora='', quant='none', multi_gpu=False):
    """-> proc, model, device. lora: a LoRA saved by sts.py / self_notebook.py (r=16 on q,k,v,o of every layer; 3B only).
    quant '4bit' / '8bit' (bitsandbytes, CUDA only): the 7B then fits a 16 GB T4 (weights ~5 / ~8 GB). This changes the
    model's numbers slightly, so compare with the 3B loaded the same way.
    multi_gpu: split the layers over every visible GPU (device_map='auto'), e.g. the unquantized 7B on Kaggle's 2x T4."""
    from transformers import AutoProcessor, AutoModelForImageTextToText
    device = pick_device(device)
    mid = MODELS.get(model, model)
    proc = AutoProcessor.from_pretrained(mid, min_pixels=224 * 224, max_pixels=224 * 224)
    proc.tokenizer.padding_side = 'left'
    kw = dict(dtype=pick_dtype(device, dtype), attn_implementation='sdpa')
    if quant != 'none':
        if device != 'cuda':
            raise SystemExit('--quant needs a CUDA GPU (bitsandbytes)')
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                        bnb_4bit_compute_dtype=kw['dtype'], bnb_4bit_use_double_quant=True)
                                     if quant == '4bit' else BitsAndBytesConfig(load_in_8bit=True))
    if quant != 'none' or multi_gpu:
        kw['device_map'] = 'auto' if multi_gpu else {'': 0}
        m = AutoModelForImageTextToText.from_pretrained(mid, **kw)
        device = 'cuda:0'                  # inputs go to the first GPU; accelerate moves activations between GPUs
        if lora:
            raise SystemExit('--lora with --quant / --multi_gpu is not supported (LoRAs here are for the unquantized 3B)')
    else:
        m = AutoModelForImageTextToText.from_pretrained(mid, **kw).to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    if lora:
        from mve_nowrope import LoRALinear
        vals = torch.load(lora, map_location='cpu')
        params = []
        for layer in m.model.language_model.layers:
            at = layer.self_attn
            for nm in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                lo = LoRALinear(getattr(at, nm)).to(device)
                setattr(at, nm, lo); params += [lo.A, lo.B]
        assert len(vals) == len(params), f'LoRA has {len(vals)} tensors, model expects {len(params)} (3B only)'
        for p, v in zip(params, vals):
            assert p.shape == v.shape, (p.shape, v.shape)
            p.data.copy_(v.to(device))
    m.eval()
    return proc, m, device


def chat(proc, n_images, text):
    content = [{'type': 'image'}] * n_images + [{'type': 'text', 'text': text}]
    return proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=False)


def encode(proc, frames_list, texts, device):
    """frames_list: one list of uint8 HxWx3 frames per sequence."""
    from PIL import Image
    imgs = [Image.fromarray(f) for fr in frames_list for f in fr]
    enc = proc(text=[chat(proc, len(fr), t) for fr, t in zip(frames_list, texts)], images=imgs, return_tensors='pt', padding=True)
    return {k: v.to(device) for k, v in enc.items()}


def option_ids(proc, options):
    ids = [proc.tokenizer.encode(o, add_special_tokens=False)[0] for o in options]
    assert ids[0] != ids[1], options
    return ids


def load_scene(split, i):
    z = np.load(os.path.join(HERE, 'sts_data', split, f'{i:05d}.npz'))
    import json
    return dict(frames=z['frames'], **json.loads(str(z['meta'])))
