"""Real runner: persistent loop around qwen-image-2512-p150x2 (harness/gen.py) and Edit-2511 behind Moatgate.

TODO(phase 1a/2, needs the cards):
- Apply the 22 patches on models/tt_dit (overlay/patches);
- Keep the pipeline loaded with --static-load and serve POST /v1/images/generations & POST /v1/images/edits;
- Warm up every offered resolution (1024x1024, 1920x1088, 1376x768) before /ready;
- On 4 cards, spawn the two rank processes (IV4_CFG_RANK=0/1) for cfg2tp2;
- Close the mesh cleanly on SIGTERM and print the close marker.
"""

import sys


def main() -> None:
    sys.stderr.write("qwen-image-2512: real card adapter is not implemented yet (phase 1a). "
                     "Run Moatgate with MOATGATE_FAKE=1 to use the fake runner.\n")
    sys.exit(2)


if __name__ == "__main__":
    main()
