import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "qwen-image-2512"
    assert {t.name for t in m.topologies} == {"1card", "2card-split", "4card-cfg2tp2", "2card-edit", "4card-edit"}


def test_image_gen_and_edit(runner):
    base, _ = runner
    r = httpx.post(base + "/v1/images/generations", json={"model": "qwen-image-2512", "prompt": "castle", "size": "1920x1088"}, timeout=10)
    assert r.status_code == 200 and r.json()["data"][0]["b64_json"]
    r2 = httpx.post(base + "/v1/images/edits", json={"model": "qwen-image-edit-2511", "prompt": "relight", "size": "1376x768", "images": ["AAAA"]}, timeout=10)
    assert r2.status_code == 200 and r2.json()["data"][0]["b64_json"]
