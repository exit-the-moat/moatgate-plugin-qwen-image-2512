# moatgate-plugin-qwen-image-2512

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **Qwen-Image-2512** (text-to-image) and **Qwen-Image-Edit-2511** (reference image editing) on 1, 2 or 4 Tenstorrent p150a cards.

| Topology | Cards | Model | Measured speed |
|---|---|---|---|
| `1card` | 1 | `qwen-image-2512` | 29.07 img/h (123.8 s) FHD |
| `2card-split` | 2 linked | `qwen-image-2512` | 53.68 img/h (67.1 s) FHD |
| `4card-cfg2tp2` | 4 linked | `qwen-image-2512` | 100.83 img/h (35.7 s) FHD |
| `2card-edit` | 2 linked | `qwen-image-edit-2511` | 55.0 s warm (1 ref) |
| `4card-edit` | 4 linked | `qwen-image-edit-2511` | 28.8 s warm (1 ref) |

Test in fake mode: `pytest -q tests/fake`.
