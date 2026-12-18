"""Offline inventory for a MetaX training slot. Python 3.8+, no pip needed.

Default: version and device queries only. --ops opts into tiny GPU tests.
No driver changes or model downloads. Never include raw command logs in JSON.
"""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


def version_of(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return "unknown"


def parse_smi(raw):
    # Extract only specific tokens from the summary, never users, jobs or UUIDs.
    body = re.split(r"(?im)^\s*\|\s*(?:process(?:es)?\b|GPU\s+PID\b)", raw)[0]
    info = {}
    for key, label in (("mx_smi", r"MX-SMI(?:\s+version)?"),
                       ("driver", r"(?:Kernel Mode )?Driver Version"),
                       ("maca", r"MACA Version")):
        match = re.search(r"\b" + label + r"[\s:]+(\d+(?:\.\d+)+)", body, re.I)
        if match:
            info[key] = match.group(1)
    info["model_tokens"] = sorted(set(re.findall(
        r"(?i)\b(?:Mars[- ]?)?(?:MX)?[CXN]\d{3}(?:X|-PL)?\b", body)))
    info["memory_rows_mib"] = [
        {"used": int(used), "total": int(total)}
        for used, total in re.findall(r"(\d+)\s*(?:MiB)?\s*/\s*(\d+)\s*MiB", body)
    ]
    return info


def smi_report():
    exe = shutil.which("mx-smi")
    if not exe and os.access("/opt/mxdriver/bin/mx-smi", os.X_OK):
        exe = "/opt/mxdriver/bin/mx-smi"
    if not exe:
        return {"status": "not_found"}
    try:
        run = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=12, check=False)
        if run.returncode:
            return {"status": "query_failed", "code": run.returncode}
        fields = parse_smi(run.stdout.decode("utf-8", "replace"))
        return dict(status="query_ok", **fields)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": type(exc).__name__}


def inventory():
    result = {"python": platform.python_version(), "system": platform.system(),
              "arch": platform.machine(), "kernel": platform.release()}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name in ("ID", "VERSION_ID"):
                result[name.lower()] = value.strip('"')
    except OSError:
        pass
    result["cwd_free_gib"] = round(shutil.disk_usage(".").free / 2**30, 1)
    result["hints"] = {p: Path(p).exists() for p in
                       ("/dev/mxcd", "/dev/dri", "/opt/maca", "/opt/mxdriver")}
    result["macainfo_in_path"] = bool(shutil.which("macainfo"))
    result["packages"] = {p: version_of(p) for p in
                          ("torch", "transformers", "peft", "accelerate", "safetensors",
                           "tokenizers", "triton", "flash-attn", "vllm")}
    result["smi"] = smi_report()
    return result


def op_check(torch, dtype, dev):
    # Y = X W, d(sum(Y))/dX and d(sum(Y))/dW should all be exactly 64.
    x = torch.ones((64, 64), dtype=dtype, device=dev, requires_grad=True)
    w = torch.ones_like(x, requires_grad=True)
    y = x @ w
    y.float().sum().backward()
    torch.cuda.synchronize(dev)
    if any(t.device != dev or t.dtype != dtype or
           not bool((t.detach().cpu().float() == 64).all().item())
           for t in (y, x.grad, w.grad)):
        return "incorrect_result_or_device"
    return "ok"


def torch_report(index):
    try:
        import torch
    except ModuleNotFoundError as exc:
        return {"status": "not_installed" if exc.name == "torch" else "missing_dependency"}
    except Exception as exc:
        return {"status": "import_failed", "error_type": type(exc).__name__}
    result = {"version": str(torch.__version__), "api": "torch.cuda"}
    try:
        result["available"] = bool(torch.cuda.is_available())
        n = int(torch.cuda.device_count())
        result["visible_count"] = n
        if not n or not result["available"]:
            return dict(result, status="device_unavailable")
        if n > 1 and index is None:
            return dict(result, status="select_allocated_device")
        index = 0 if index is None else index
        if not 0 <= index < n:
            return dict(result, status="invalid_device_index")
        result["index"] = index
        torch.cuda.set_device(index)
        dev = torch.device("cuda", index)
        for key, get in (
            ("name", lambda: torch.cuda.get_device_name(index)),
            ("properties_total_bytes", lambda: int(torch.cuda.get_device_properties(index).total_memory)),
            ("bf16_api", lambda: bool(torch.cuda.is_bf16_supported())),
        ):
            try:
                result[key] = get()
            except Exception as exc:
                result[key + "_error"] = type(exc).__name__
        try:
            free, total = torch.cuda.mem_get_info(index)
            result.update(free_bytes=int(free), total_bytes=int(total))
        except Exception as exc:
            result["mem_info_error"] = type(exc).__name__
        checks = {}
        for name in ("float32", "bfloat16", "float16"):
            try:
                checks[name] = op_check(torch, getattr(torch, name), dev)
            except Exception as exc:
                checks[name] = type(exc).__name__
        result["matmul_backward"] = checks
        result["status"] = "checks_finished"
    except Exception as exc:
        result.update(status="device_query_failed", error_type=type(exc).__name__)
    return result


def run_child(index):
    args = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    if index is not None:
        args.extend(["--device", str(index)])
    try:
        child = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               timeout=120, check=False)
        if child.returncode:
            return {"status": "worker_failed", "code": child.returncode}
        for line in reversed(child.stdout.splitlines()):
            if line.startswith(b"PROBE="):
                return json.loads(line[6:])
        return {"status": "worker_no_result"}
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {"status": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", action="store_true", help="Test tiny GPU forward and backward operations.")
    parser.add_argument("--device", type=int, help="Allocated device index inside this job.")
    parser.add_argument("--out", type=Path, help="New report path. Existing files are preserved.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print("PROBE=" + json.dumps(torch_report(args.device)))
        return
    if args.device is not None and (not args.ops or args.device < 0):
        parser.error("--device requires --ops and a nonnegative index")
    if args.out and args.out.exists():
        parser.error("Output exists. Choose a new filename.")
    report = inventory()
    report["torch_probe"] = run_child(args.device) if args.ops else {"status": "not_requested"}
    data = json.dumps(report, ensure_ascii=True, indent=2)
    print(data)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(data + "\n")


if __name__ == "__main__":
    main()
