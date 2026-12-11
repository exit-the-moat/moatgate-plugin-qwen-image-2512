"""Real card runner: bridges Moatgate image generation/edit routes to Qwen-Image-2512 & Edit-2511."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    if os.environ.get("MOATGATE_FAKE", "").lower() in ("1", "true", "yes"):
        from adapter import fake_runner

        fake_runner.main()
        return

    from fastapi import Request
    from fastapi.responses import JSONResponse
    from moatgate_runner import Runner
    from moatgate_runner.bridge import CliJobAdapter

    r = Runner("qwen-image-2512", close_marker=os.environ.get("MOATGATE_CLOSE_MARKER_TEXT", "MOATGATE_CLOSED"))
    bridge = CliJobAdapter(
        r,
        modality="image",
        cmd_env_var="MOATGATE_QWEN_IMAGE_2512_CMD",
        script_candidates=[
            PLUGIN_DIR / "harness" / "gen.py",
            PLUGIN_DIR / "adapter" / "run_image.py",
            Path("/opt/qwen-image-2512/harness/gen.py"),
        ],
        default_out_ext="png",
        default_mime="image/png",
    )

    @r.app.post("/v1/images/generations")
    async def generate(request: Request):
        if not r.ready.is_set():
            return JSONResponse({"error": {"message": "not ready", "type": "server_error"}}, status_code=503)
        body = await request.json()
        try:
            return await bridge.execute_job({**body, "_task": "generate"})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    @r.app.post("/v1/images/edits")
    async def edit(request: Request):
        if not r.ready.is_set():
            return JSONResponse({"error": {"message": "not ready", "type": "server_error"}}, status_code=503)
        body = await request.json()
        try:
            return await bridge.execute_job({**body, "_task": "edit"})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    try:
        r.run(bridge.load)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"qwen-image-2512 bridge error: {exc}\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
