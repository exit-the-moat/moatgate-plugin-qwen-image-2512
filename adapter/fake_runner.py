"""Fake runner for MOATGATE_FAKE=1: exposes /v1/images/generations and /v1/images/edits without cards."""

import os

from moatgate_runner import Runner
from moatgate_runner.fakes import build_image, fake_load


def main() -> None:
    r = Runner("qwen-image-2512", close_marker="qwen-image: mesh closed (fake)")
    build_image(r, ["1024x1024", "1920x1088", "1376x768"])
    topo = os.environ.get("MOATGATE_TOPOLOGY", "2card-split")
    r.on_close(lambda: r.log(f"closing qwen-image ({topo})"))
    r.run(lambda rr: fake_load(rr, open_s=0.8, load_s=2.0, warm_s=1.2, cache_s=3.0))


if __name__ == "__main__":
    main()
