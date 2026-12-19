"""Single-device Qwen3.5 pilot. All prompts contain the same five action choices."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import subprocess
import time

from permit_tasks import CODES, cases, play, summarize, training_rows
from qwen_snapshot import digest

RELOAD_PROBE = "For the adapter consistency check, choose the letter B from A, B, C, D, E."


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", type=Path, required=True, help="Local model directory")
    common.add_argument("--out", type=Path, required=True, help="New directory, never overwritten")
    common.add_argument("--device", help="Allocated logical index, or cpu for debugging")
    common.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    common.add_argument("--seed", type=int, default=42)
    commands = p.add_subparsers(required=True, dest="mode")
    ev = commands.add_parser("eval", parents=[common])
    ev.add_argument("--split", choices=("smoke", "dev"), required=True)
    ev.add_argument("--style", choices=("direct", "checklist"), default="direct")
    ev.add_argument("--adapter", type=Path, help="Completed training run directory")
    tr = commands.add_parser("train", parents=[common])
    tr.add_argument("--objective", choices=("single", "local", "viable"), required=True)
    tr.add_argument("--steps", type=int, help="Optimizer steps. Default: one complete epoch.")
    tr.add_argument("--accum", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--checkpoint", action="store_true", help="Use gradient checkpointing")
    args = p.parse_args()
    if args.out.exists():
        p.error("--out already exists. Preserve old runs and choose a new path.")
    if not args.model.is_dir() or not any(args.model.glob("*.safetensors")):
        p.error("No local weights. Run qwen_snapshot.py first.")
    if args.mode == "train" and (args.accum < 1 or (args.steps is not None and args.steps < 1)
                                 or not math.isfinite(args.lr) or args.lr <= 0):
        p.error("Specify positive accum, steps and lr.")
    return args


def select_device(index):
    if index == "cpu":
        return torch.device("cpu")
    n = torch.cuda.device_count()
    if not torch.cuda.is_available() or n == 0:
        raise SystemExit("No GPU detected. Run check_metax_env.py --ops in the allocated job.")
    if index is None and n > 1:
        raise SystemExit("Use --device N with the allocated logical GPU index.")
    device = int(index or 0)
    if not 0 <= device < n:
        raise SystemExit("Invalid GPU index.")
    torch.cuda.set_device(device)
    return torch.device("cuda", device)


class Policy:
    def __init__(self, args, device):
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.device = device
        self.tokens = self.longest = 0
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        codes = [self.tok.encode(c, add_special_tokens=False) for c in CODES]
        if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != len(CODES):
            raise ValueError("Requires distinct single-token action codes")
        self.ids = torch.tensor([c[0] for c in codes], dtype=torch.long, device=device)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True, dtype=getattr(torch, args.dtype),
            attn_implementation="eager").to(device)
        self.model.eval()

    def logits(self, text):
        rendered = self.tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        tokens = self.tok(rendered, return_tensors="pt", add_special_tokens=False).input_ids
        length = tokens.shape[-1]
        if length > 512:
            raise ValueError("Pilot prompt exceeds 512 tokens. No truncation allowed.")
        self.longest = max(length, self.longest)
        self.tokens += length
        result = self.model(input_ids=tokens.to(self.device), use_cache=False, logits_to_keep=1)
        scores = result.logits[0, -1].index_select(0, self.ids).float()
        if not torch.isfinite(scores).all().item():
            raise FloatingPointError("Nonfinite action logits")
        return scores

    def choose(self, visible):
        return CODES[int(self.logits(visible).argmax().item())]


def train(policy, args):
    from peft import LoraConfig, TaskType, get_peft_model
    data = training_rows()
    random.Random(args.seed).shuffle(data)
    limit = math.ceil(len(data) / args.accum)
    steps = args.steps or limit
    if steps > limit:
        raise ValueError(f"At most one epoch ({limit} steps)")
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                     lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
    model = policy.model = get_peft_model(policy.model, cfg)
    if args.checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if not trainable or any("lora_" not in k or "language_model" not in k for k in trainable):
        raise ValueError("Expected only text LoRA trainable parameters")
    for param in trainable.values():
        param.data = param.data.float()
    probe = next(v for k, v in trainable.items() if "lora_B" in k)
    before = probe.detach().clone()
    optim = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0, foreach=False, fused=False)
    model.train()
    start = time.perf_counter()
    with (args.out / "updates.jsonl").open("x", encoding="utf-8") as log:
        for step in range(steps):
            batch = data[step * args.accum:(step + 1) * args.accum]
            optim.zero_grad(set_to_none=True)
            loss_value = 0.0
            for text, local, good in batch:
                # Stable single reference without favoring one action or menu slot.
                one = int(hashlib.sha256(text.encode()).hexdigest(), 16) % len(good)
                targets = {"single": (good[one],), "local": local, "viable": good}[args.objective]
                scores = policy.logits(text)
                loss = (scores.logsumexp(0) - scores[list(targets)].logsumexp(0)) / len(batch)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite loss")
                loss.backward()
                loss_value += loss.detach().item()
            grad = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0,
                                                   error_if_nonfinite=True, foreach=False)
            optim.step()
            row = {"step": step + 1, "loss": loss_value, "grad_norm": grad.item()}
            print(json.dumps(row), file=log, flush=True)
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
                print(row, flush=True)
    if policy.device.type == "cuda":
        torch.cuda.synchronize(policy.device)
    elapsed = time.perf_counter() - start
    delta = (probe.detach() - before).abs().max().item()
    if not math.isfinite(delta) or delta == 0:
        raise RuntimeError("First LoRA B tensor did not update correctly")
    result = dict(updates=steps, prefixes=min(steps * args.accum, len(data)),
                  trainable=sum(v.numel() for v in trainable.values()), max_abs_update=delta,
                  seconds=elapsed, tokens_per_second=policy.tokens / elapsed)
    model.eval()
    with torch.inference_mode():
        result["probe_logits"] = policy.logits(RELOAD_PROBE).tolist()
    model.save_pretrained(args.out / "adapter", safe_serialization=True)
    result["adapter_sha256"] = digest(args.out / "adapter" / "adapter_model.safetensors")
    return result


def evaluate(policy, args, meta):
    result = {}
    if args.adapter:
        from peft import PeftModel
        source = json.loads((args.adapter / "summary.json").read_bytes())
        if source["meta"]["mode"] != "train" or any(
                source["meta"][key] != meta[key] for key in ("model_files", "dtype", "code")):
            raise ValueError("Adapter requires the same base model, precision and pilot code")
        path = args.adapter / "adapter"
        if digest(path / "adapter_model.safetensors") != source["adapter_sha256"]:
            raise ValueError("Adapter checksum mismatch")
        policy.model = PeftModel.from_pretrained(policy.model, path, local_files_only=True)
        policy.model.eval()
        with torch.inference_mode():
            actual = policy.logits(RELOAD_PROBE).cpu()
        expected = torch.tensor(source["probe_logits"])
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        if actual.argmax().item() != expected.argmax().item():
            raise ValueError("Reloaded probe changed action")
        result.update(reload_ok=True, adapter_sha256=source["adapter_sha256"],
                      objective=source["meta"]["objective"])
        policy.tokens = policy.longest = 0
    rows = []
    start = time.perf_counter()
    with torch.inference_mode(), (args.out / "episodes.jsonl").open("x", encoding="utf-8") as log:
        for case in cases(args.split):
            row = play(case, policy.choose, args.style)
            print(json.dumps(row), file=log, flush=True)
            rows.append(row)
            if len(rows) % 10 == 0:
                print("Completed", len(rows), flush=True)
    result.update(summarize(rows), seconds=time.perf_counter() - start)
    return result


def main():
    args = parse()
    global torch
    import torch
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(args.seed)
    root = Path(__file__).resolve().parent
    meta = {k: v for k, v in vars(args).items() if k not in ("model", "out", "adapter")}
    meta.update(
        commit=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        code={name: digest(root / name) for name in
              ("run_permit.py", "permit_tasks.py", "decision_sets.py")},
        model_files={p.name: digest(p) for p in args.model.iterdir()
                     if p.suffix in (".json", ".jinja", ".safetensors")},
        packages={k: version(k) for k in ("torch", "peft", "accelerate", "transformers", "tokenizers")},
        device=str(device))
    policy = Policy(args, device)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    result = train(policy, args) if args.mode == "train" else evaluate(policy, args, meta)
    result.update(max_prompt_tokens=policy.longest, truncated=0, meta=meta)
    if device.type == "cuda":
        result.update(peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "meta"}, indent=2))


if __name__ == "__main__":
    main()
