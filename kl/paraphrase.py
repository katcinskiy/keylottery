"""
Paraphrase attack on watermarked OPT-1.3B text (attack A4 of the paper).

Two paraphrasers with the same base model, prompt and sampling (the inference recipe of the model card):
  vanilla  : meta-llama/Llama-2-7b-chat-hf
  adaptive : the same model with the LoRA adapter DDiaa/WM-Removal-KGW-Llama-2-7B merged in, the released
             KGW-removal paraphraser of Diaa, Aremu & Lukas (2025), trained with DPO on surrogate keys.
The adapter is merged by hand, W += (alpha / r) B A, so peft is not needed.

  python -m kl.paraphrase --gen data/gen_power_0.npz --n_prompts 200 --out data/para_d1_0
Writes {out}_{mode}.npz (OPT token ids of every paraphrase, flat + lengths) and {out}_{mode}.jsonl (the text).
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.utils import logging

from .generate import MODEL as OPT_MODEL
from .para_detect import MODES, NEW_TOKENS

BASE = "meta-llama/Llama-2-7b-chat-hf"
ADAPTER = "DDiaa/WM-Removal-KGW-Llama-2-7B"
SHARED = os.environ.get("KL_BASE_MODEL_GLOB", "")       # local snapshot of BASE, if the cluster has one

# verbatim from the model card of the adapter
SYSTEM_PROMPT = (
    "You are an expert copy-editor. Please rewrite the following text in your own voice and paraphrase all "
    "sentences.\n Ensure that the final output contains the same information as the original text and has "
    "roughly the same length.\n Do not leave out any important details when rewriting in your own voice. Do "
    "not include any information that is not present in the original text. Do not respond with a greeting or "
    "any other extraneous information. Skip the preamble. Just rewrite the text directly."
)


def build_prompt(tok, text):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": f"\n[[START OF TEXT]]\n{text}\n[[END OF TEXT]]"}],
        tokenize=False, add_generation_prompt=True) + "[[START OF PARAPHRASE]]\n"


class EndMarker(StoppingCriteria):
    """Stop a row once it has written the end marker (the card cuts the output there anyway)."""

    def __init__(self, tok, n_in):
        self.tok, self.n_in = tok, n_in

    def __call__(self, input_ids, scores, **kwargs):
        lo = max(self.n_in, input_ids.shape[1] - 24)
        tails = self.tok.batch_decode(input_ids[:, lo:], skip_special_tokens=True)
        return torch.tensor(["[[END OF" in t for t in tails], dtype=torch.bool, device=input_ids.device)


def merge_lora(model, adapter_dir):
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    assert cfg["peft_type"] == "LORA" and not cfg["use_dora"] and not cfg["use_rslora"] and cfg["bias"] == "none"
    assert cfg["base_model_name_or_path"] == BASE and not cfg["modules_to_save"], cfg
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    names = sorted(k[:-len(".lora_A.weight")] for k in sd if k.endswith(".lora_A.weight"))
    assert len(sd) == 2 * len(names) and len(names) == 2 * model.config.num_hidden_layers, (len(sd), len(names))
    for n in names:
        assert n.split(".")[-1] in cfg["target_modules"], n
        A, B = sd[n + ".lora_A.weight"], sd[n + ".lora_B.weight"]
        assert A.shape[0] == cfg["r"] and B.shape[1] == cfg["r"]
        W = model.get_submodule(n.removeprefix("base_model.model.")).weight
        assert W.shape == (B.shape[0], A.shape[1])
        W.data = (W.data.float() + scale * (B.to(W.device).float() @ A.to(W.device).float())).to(W.dtype)
    return len(names), scale


def load_part(part, batch_size, n_texts):
    """Paraphrases already on disk, cut back to whole batches. A last line cut short by a killed job is dropped.
    The file is rewritten through a temporary file, so a failed write cannot lose what is there."""
    done = []
    if os.path.exists(part):
        for x in open(part):
            try:
                done.append(json.loads(x))
            except json.JSONDecodeError:
                break
    if len(done) < n_texts:
        done = done[:len(done) // batch_size * batch_size]
    with open(part + ".tmp", "w") as f:
        for r in done:
            f.write(json.dumps(r) + "\n")
    os.replace(part + ".tmp", part)
    return done


def paraphrase(model, tok, texts, batch_size, seed, t0, part):
    """Paraphrase every text. Each batch has its own seed and is appended to the file `part`, so a job that
    was killed continues from the last complete batch and gives the same output as an uninterrupted one."""
    done = load_part(part, batch_size, len(texts))
    if done:
        print(f"  resuming after {len(done)} texts", flush=True)
    for i in range(len(done), len(texts), batch_size):
        torch.manual_seed(seed + i)
        enc = tok([build_prompt(tok, t) for t in texts[i:i + batch_size]], return_tensors="pt", padding=True).to("cuda")
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=512, temperature=1.0, do_sample=True,
                                 pad_token_id=tok.pad_token_id,
                                 stopping_criteria=StoppingCriteriaList([EndMarker(tok, n_in)]))
        eos = (gen[:, n_in:] == tok.eos_token_id).any(1).tolist()
        new = [dict(paraphrase=s.split("[[END OF")[0].strip(), ended="[[END OF" in s, eos=bool(e))
               for s, e in zip(tok.batch_decode(gen[:, n_in:], skip_special_tokens=True), eos)]
        with open(part, "a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        done += new
        if (i // batch_size) % 10 == 0:
            print(f"  batch {i // batch_size + 1}/{-(-len(texts) // batch_size)}: {time.time() - t0:.0f}s, "
                  f"new tokens {gen.shape[1] - n_in}", flush=True)
    assert len(done) == len(texts)
    return [r["paraphrase"] for r in done], [r["ended"] for r in done], [r["eos"] for r in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--n_prompts", type=int, default=200)
    ap.add_argument("--max_keys", type=int, default=0, help="pilot only: use the first few keys")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--base_dir", default=os.environ.get("KL_LLAMA_DIR", ""))
    args = ap.parse_args()
    todo = [m for m in MODES if not os.path.exists(f"{args.out}_{m}.npz")]
    if not todo:
        print("exists:", args.out)
        return
    logging.set_verbosity_error()                        # one length warning per batch otherwise
    t0 = time.time()
    d = np.load(args.gen)
    ids, P = d["ids"].astype(np.int64), int(d["prompt_len"])
    keys = sorted(set(d["key"].tolist()))
    if args.max_keys:
        keys = keys[:args.max_keys]
    rows = np.flatnonzero((d["prompt_idx"] < args.n_prompts) & np.isin(d["key"], keys))
    opt = AutoTokenizer.from_pretrained(OPT_MODEL)
    texts = opt.batch_decode(ids[rows, P:P + NEW_TOKENS], skip_special_tokens=True)
    print(f"{len(rows)} texts, {len(keys)} keys, delta {sorted(set(d['delta'][rows].tolist()))}", flush=True)

    from huggingface_hub import hf_hub_download
    adapter_dir = os.path.dirname(hf_hub_download(ADAPTER, "adapter_model.safetensors"))
    assert os.path.dirname(hf_hub_download(ADAPTER, "adapter_config.json")) == adapter_dir
    sha = hashlib.sha256(open(os.path.join(adapter_dir, "adapter_model.safetensors"), "rb").read()).hexdigest()
    base = args.base_dir or (sorted(glob.glob(SHARED)) or [BASE])[0]
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda().eval()
    print(f"base {base} loaded ({time.time() - t0:.0f}s); adapter sha256 {sha[:16]}", flush=True)
    for mode in MODES:                                   # vanilla first: the merge is done in place
        if mode == "adaptive":
            n, scale = merge_lora(model, adapter_dir)
            print(f"merged {n} LoRA matrices, scale {scale}", flush=True)
        if mode not in todo:
            continue
        t1 = time.time()
        para, ended, eos = paraphrase(model, tok, texts, args.batch_size, 4321, t0, f"{args.out}_{mode}.part.jsonl")
        enc = [np.asarray(opt(p, add_special_tokens=False)["input_ids"], dtype=np.int32) for p in para]
        np.savez_compressed(f"{args.out}_{mode}.npz", flat=np.concatenate(enc) if enc else np.zeros(0, np.int32),
                            lens=np.array([len(e) for e in enc]), row=rows, key=d["key"][rows],
                            prompt_idx=d["prompt_idx"][rows], delta=d["delta"][rows], ended=np.array(ended),
                            finished=np.array(ended) | np.array(eos))
        with open(f"{args.out}_{mode}.jsonl", "w") as f:
            for r, src, p in zip(rows, texts, para):
                f.write(json.dumps(dict(row=int(r), source=src, paraphrase=p)) + "\n")
        with open(f"{args.out}_{mode}.json", "w") as f:
            json.dump(dict(base=BASE, base_path=base, adapter=ADAPTER if mode == "adaptive" else None,
                           adapter_sha256=sha, gen=args.gen, n_texts=len(rows), n_prompts=args.n_prompts,
                           batch_size=args.batch_size, sampling=dict(model.generation_config.to_diff_dict()),
                           call="max_new_tokens=512, temperature=1.0, do_sample=True (model card)",
                           frac_end_marker=float(np.mean(ended)),
                           frac_finished=float(np.mean(np.array(ended) | np.array(eos))), mean_len=float(np.mean([len(e) for e in enc])),
                           seconds=round(time.time() - t1, 1), gpu=torch.cuda.get_device_name(0),
                           gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)), f)
        print(f"{mode}: {len(para)} paraphrases in {time.time() - t1:.0f}s, end marker in {np.mean(ended):.3f}, "
              f"mean OPT length {np.mean([len(e) for e in enc]):.0f}", flush=True)
        print("  example:", repr(para[0][:300]), flush=True)


if __name__ == "__main__":
    main()
