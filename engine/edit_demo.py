#!/usr/bin/env python3
"""Episode 3 item 8: Qwen-Image-Edit-2511 with the DiT on the cards (tensor split, bf8, frozen levers, zero_cond_t patch).
Stock diffusers QwenImageEditPlusPipeline does everything else on the CPU (vision-language prompt encoder, VAE encode
of the references, scheduler, true CFG with norm rescale, VAE decode); its transformer is replaced by an adapter that
runs each forward on the cards. Writes <QWEN_IMAGE_OUT_DIR>/<name>.png + .json with seconds per stage.
  edit_demo.py --name <n> --images a.png,b.png --prompt "..." [--steps 40] [--seed 0] [--cfg 4.0] [--build-only]"""
import argparse, contextlib, gc, json, math, os, time
from types import SimpleNamespace
import torch, ttnn
from PIL import Image
from common import open_mesh, close_mesh, dram_mb, stamp
from models.tt_dit.models.transformers.transformer_qwenimage import QwenImageCheckpoint
from models.tt_dit.parallel.config import DiTParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
import ep3_levers as EL

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="edit"); ap.add_argument("--images", default=""); ap.add_argument("--prompt", default="")
ap.add_argument("--negative", default=" "); ap.add_argument("--steps", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cfg", type=float, default=4.0); ap.add_argument("--build-only", action="store_true"); ap.add_argument("--jobs", default="", help="json list of {name, images, prompt}"); ap.add_argument("--jobs-file", default="")
a = ap.parse_args()
CK = "qwen-image-edit-2511"
torch.set_num_threads(8)
t_all = time.time()
mesh, fc = open_mesh()
mgr = CCLManager(mesh, num_links=4, topology=ttnn.Topology.Linear)
pc = DiTParallelConfig.from_tuples(cfg=(1, 0), sp=(1, 0), tp=(2, 1))
ck = QwenImageCheckpoint(CK)
model = ck.build(ccl_manager=mgr, parallel_config=pc, is_fsdp=False, weight_dtype=ttnn.bfloat8_b)
t0 = time.time()
ck.load(model, mesh_device=mesh, parallel_config=pc, is_fsdp=False, dtype="bf8")
ttnn.synchronize_device(mesh)
ck._state_dict_cached = None; gc.collect()
print(f"{stamp()} edit DiT on cards in {time.time()-t0:.0f}s, DRAM MB/chip {dram_mb(mesh)}", flush=True)
EL.set_sdpa(model, 384, 256)
EL.set_norm_ccl(model, CCLManager(mesh, num_links=3, topology=ttnn.Topology.Linear))
if a.build_only:
    close_mesh(mesh, fc); print("DONE build-only", flush=True); raise SystemExit

dit_time = [0.0]; dit_calls = [0]


class TTTransformer:
    """Stands in for diffusers' QwenImageTransformer2DModel; every forward runs on the cards."""
    def __init__(self):
        self.config = SimpleNamespace(in_channels=64, guidance_embeds=False, out_channels=16, patch_size=2)
        self.dtype = torch.bfloat16

    def cache_context(self, _name):
        return contextlib.nullcontext()

    def __call__(self, hidden_states, timestep, guidance=None, encoder_hidden_states_mask=None, encoder_hidden_states=None,
                 img_shapes=None, attention_kwargs=None, return_dict=False, **_):
        ts = time.time()
        enc = encoder_hidden_states
        if encoder_hidden_states_mask is not None:
            enc = enc[:, : int(encoder_hidden_states_mask[0].sum())]
        L = enc.shape[1]; S = hidden_states.shape[1]
        n = math.prod(img_shapes[0][0])
        assert n % 32 == 0, n
        sr0, pr0 = ck.pos_embed.forward(img_shapes, [L], "cpu")
        R2 = lambda c: tuple(tensor.from_torch(x, device=mesh) for x in c)
        sr = R2([sr0.real.repeat_interleave(2, dim=-1), sr0.imag.repeat_interleave(2, dim=-1)])
        pr = R2([pr0.real.repeat_interleave(2, dim=-1), pr0.imag.repeat_interleave(2, dim=-1)])
        t = float(timestep.flatten()[0]) * 1000.0
        out = model.forward(spatial=tensor.from_torch(hidden_states.float(), device=mesh), prompt=tensor.from_torch(enc.float(), device=mesh),
                            timestep=tensor.from_torch(torch.full([1, 1], t), dtype=ttnn.float32, device=mesh),
                            spatial_rope=sr, prompt_rope=pr, spatial_sequence_length=S, prompt_sequence_length=L,
                            cond_split=n, timestep_cond=tensor.from_torch(torch.zeros([1, 1]), dtype=ttnn.float32, device=mesh))
        res = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()[:, :S].to(hidden_states.dtype)
        dit_time[0] += time.time() - ts; dit_calls[0] += 1
        return (res,)


from diffusers import QwenImageEditPlusPipeline
t0 = time.time()
pipe = QwenImageEditPlusPipeline.from_pretrained(f"/models/{CK}", transformer=None, torch_dtype=torch.float32)
object.__setattr__(pipe, "transformer", TTTransformer())
print(f"{stamp()} CPU parts loaded in {time.time()-t0:.0f}s", flush=True)
sections = {}
def timed(name, fn):
    def w(*x, **k):
        s = time.time(); r = fn(*x, **k); sections[name] = sections.get(name, 0.0) + time.time() - s; return r
    return w
pipe.encode_prompt = timed("encoder_cpu", pipe.encode_prompt)
pipe.vae.encode = timed("vae_encode_cpu", pipe.vae.encode)
pipe.vae.decode = timed("vae_decode_cpu", pipe.vae.decode)
jobs = json.load(open(a.jobs_file)) if a.jobs_file else json.loads(a.jobs) if a.jobs else [dict(name=a.name, images=a.images, prompt=a.prompt)]
OUT_DIR = os.environ.get("QWEN_IMAGE_OUT_DIR", "./out/edit")
DATA_DIR = os.environ.get("QWEN_IMAGE_DATA_DIR", "./data")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
for J in jobs:
    sections.clear(); dit_time[0] = 0.0; dit_calls[0] = 0
    imgs = [Image.open(p).convert("RGB") for p in J["images"].split(",")]
    t1 = time.time()
    out = pipe(image=imgs if len(imgs) > 1 else imgs[0], prompt=J["prompt"], negative_prompt=a.negative, true_cfg_scale=a.cfg,
               num_inference_steps=a.steps, generator=torch.Generator().manual_seed(a.seed)).images[0]
    total = time.time() - t1
    png = f"{OUT_DIR}/{J['name']}.png"; out.save(png)
    R = dict(name=J["name"], refs=len(imgs), ref_files=J["images"], prompt=J["prompt"], negative=a.negative, steps=a.steps, cfg=a.cfg, seed=a.seed,
             size=list(out.size), seconds_total=round(total, 1), seconds_encoder_cpu=round(sections.get("encoder_cpu", 0), 1),
             seconds_vae_encode_cpu=round(sections.get("vae_encode_cpu", 0), 1), seconds_dit_cards=round(dit_time[0], 1), dit_calls=dit_calls[0],
             seconds_per_dit_call=round(dit_time[0] / max(1, dit_calls[0]), 3), seconds_vae_decode_cpu=round(sections.get("vae_decode_cpu", 0), 1),
             seconds_other=round(total - sum(sections.values()) - dit_time[0], 1), dit="cards: tensor split bf8, SDPA 384x256, 4/3 links, zero_cond_t patch",
             date=time.strftime("%F %T"))
    json.dump(R, open(png[:-4] + ".json", "w"), indent=1)
    with open(f"{DATA_DIR}/edit_runs.jsonl", "a") as f:
        f.write(json.dumps(R) + "\n")
    print(f"{stamp()} EDIT {json.dumps(R)}", flush=True)
close_mesh(mesh, fc)
print(f"DONE total {time.time()-t_all:.0f}s", flush=True)
