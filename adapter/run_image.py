"""Container-aware CLI image generation/edit bridge for Qwen-Image-2512 & Edit-2511."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


_SECRET_SUBSTRINGS = (
    "PASSWORD", "PASSWD", "SECRET", "TOKEN", "API_KEY", "APIKEY",
    "PRIVATE_KEY", "ACCESS_KEY", "CREDENTIAL", "AUTH", "COOKIE",
    "OIDC", "JWT", "SIGNING_KEY",
)
_SAFE_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "TERM", "TZ", "SHELL",
    "TMPDIR", "TEMP", "TMP", "PYTHONPATH", "PYTHONUNBUFFERED",
    "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV",
    "LD_LIBRARY_PATH", "ARCH_NAME",
    "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
    "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "SYSTEMROOT", "COMSPEC", "WINDIR",
})
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "TT_", "TTNN_", "MOATGATE_", "QWEN_")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(s in ku for s in _SECRET_SUBSTRINGS):
            continue
        if k in _SAFE_ENV_EXACT or ku.startswith(_SAFE_ENV_PREFIXES):
            env[k] = v
    if extra:
        env.update(extra)
    return env


def _resolve_model_dir(task: str) -> Path | None:
    paths = [Path(p) for p in os.environ.get("MOATGATE_MODEL_PATHS", "").split(os.pathsep) if p and Path(p).is_dir()]
    for p in paths:
        low = str(p).lower()
        if task == "edit" and "edit" in low:
            return p
        if task != "edit" and "edit" not in low:
            return p
    if paths:
        return paths[0]
    base = Path(os.environ.get("MOATGATE_MODELS_DIR", "/data/models/hf"))
    cand = base / ("Qwen/Qwen-Image-Edit-2511@main" if task == "edit" else "Qwen/Qwen-Image-2512@main")
    return cand if cand.is_dir() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", default=os.environ.get("MOATGATE_REQUEST_JSON", ""))
    ap.add_argument("--output", default=os.environ.get("MOATGATE_OUTPUT_PATH", ""))
    args = ap.parse_args()
    if not args.request or not args.output:
        sys.stderr.write("Usage: run_image.py --request <req.json> --output <out.png>\n")
        return 2

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    task = str(req.get("_task") or ("edit" if req.get("refs") or req.get("image") else "generate"))
    prompt = str(req.get("prompt") or "")
    size = str(req.get("size") or "1344x768")
    extra = req.get("extra") if isinstance(req.get("extra"), dict) else {}
    steps = int(extra.get("steps") or req.get("steps") or 28)
    seed = int(extra.get("seed") if extra.get("seed") is not None else (req.get("seed") or 0))
    cards = os.environ.get("MOATGATE_CARDS") or os.environ.get("TT_VISIBLE_DEVICES") or "0"

    print(f"MOATGATE_PROGRESS 1/4 Preparing Qwen-Image-2512 ({task}) on cards {cards}", flush=True)
    model_dir = _resolve_model_dir(task)
    if model_dir is None:
        sys.stderr.write("Qwen-Image-2512 weights not found in MOATGATE_MODEL_PATHS; download weights first\n")
        return 3

    qi_root = Path(os.environ.get("QWEN_IMAGE_2512_ROOT", str(Path(__file__).resolve().parent.parent / "engine")))
    script = qi_root / ("edit_demo.py" if task == "edit" else "gen.py")
    if not script.is_file():
        sys.stderr.write(f"Qwen-Image-2512 harness script not found at {script}\n")
        return 3

    w, h = 1344, 768
    if "x" in size.lower():
        try:
            ws, hs = size.lower().split("x", 1)
            w, h = int(ws), int(hs)
        except ValueError:
            pass

    tt_home = os.environ.get("TT_METAL_HOME", "/home/container_app_user/tt-metal")
    py_bin = (
        "/home/container_app_user/tt-metal/python_env/bin/python3"
        if Path("/home/container_app_user/tt-metal/python_env/bin/python3").is_file()
        else sys.executable
    )
    env = _clean_env({
        "TT_METAL_HOME": tt_home,
        "ARCH_NAME": "blackhole",
        "TT_VISIBLE_DEVICES": cards,
        "QWEN_IMAGE_MODEL_DIR": str(model_dir),
        "TT_METAL_CACHE": os.environ.get("MOATGATE_CACHE_DIR", "/data/cache/qwen-image-2512"),
        "PYTHONPATH": os.pathsep.join([tt_home, f"{tt_home}/ttnn", str(qi_root)]),
    })

    with tempfile.TemporaryDirectory(prefix="mg_qi2512_") as td:
        td_p = Path(td)
        cmd = [py_bin, "-u", str(script), "--prompt", prompt, "--width", str(w), "--height", str(h),
               "--steps", str(steps), "--seed", str(seed), "--out", args.output]
        if task == "edit":
            refs = req.get("refs") or ([req["image"]] if req.get("image") else [])
            for idx, b64 in enumerate(refs[:4]):
                if isinstance(b64, str) and b64:
                    rp = td_p / f"ref_{idx}.png"
                    rp.write_bytes(base64.b64decode(b64))
                    cmd.extend(["--image", str(rp)])
        print("MOATGATE_PROGRESS 2/4 Running Qwen-Image-2512 DiT on card(s)", flush=True)
        rc = subprocess.call(cmd, cwd=str(qi_root), env=env)
        if rc != 0:
            return rc

    if not Path(args.output).is_file():
        sys.stderr.write(f"Qwen-Image-2512 did not write output PNG to {args.output}\n")
        return 4
    print("MOATGATE_PROGRESS 4/4 Qwen-Image-2512 image ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
