"""Micro-mesures de faisabilite (lecture seule sur bench/data, rien n'est ecrit hors bench/runs).
  python bench/micro.py [ocr] [tags] [det] [sdxl]
"""
import os, sys, time, json
import numpy as np, cv2
ICI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(ICI))
import moteur as M
from PIL import Image

DATA = os.path.join(ICI, "data")
quoi = set(sys.argv[1:]) or {"ocr", "tags", "det", "sdxl"}
pages = {f: M.load(os.path.join(DATA, f))[0] for f in sorted(os.listdir(DATA)) if f.endswith(".psd")}
R = {}


def chrono(fn, n=1):
    t = time.perf_counter()
    for _ in range(n):
        r = fn()
    return (time.perf_counter() - t) / n, r


if "det" in quoi:
    import onnxruntime as ort
    b = pages["ranker_04.psd"]
    out = {}
    for th in (0, 6, 12):
        so = ort.SessionOptions()
        if th:
            so.intra_op_num_threads = th
        s = ort.InferenceSession(M.DETECTOR, so, providers=["CPUExecutionProvider"])
        inp = np.zeros((1, 3, 1024, 1024), np.float32); inp[0, :, :, :800] = b[:1024].transpose(2, 0, 1) / 255
        s.run(["blk", "seg"], {"images": inp})
        dt, _ = chrono(lambda: s.run(["blk", "seg"], {"images": inp}), 5)
        out[f"threads_{th or 'defaut'}"] = round(dt, 3)
    R["detecteur_par_tuile_s"] = out; print("detecteur", out, flush=True)

if "ocr" in quoi:
    from rapidocr_onnxruntime import RapidOCR
    o1, o2 = RapidOCR(), RapidOCR()
    crops = []
    for f, b in pages.items():
        for y in range(0, b.shape[0] - 300, 900):
            crops.append(cv2.cvtColor(b[y:y + 300, 100:700], cv2.COLOR_RGB2BGR))
    for c in crops[:3]:
        o1(c); o2(c, use_cls=False)
    t1, r1 = chrono(lambda: [o1(c) for c in crops])
    t2, r2 = chrono(lambda: [o2(c, use_cls=False) for c in crops])
    same = sum(1 for a, b2 in zip(r1, r2) if [x[1] for x in (a[0] or [])] == [x[1] for x in (b2[0] or [])])
    R["ocr"] = {"crops": len(crops), "avec_cls_s": round(t1, 2), "sans_cls_s": round(t2, 2), "textes_identiques": f"{same}/{len(crops)}"}
    print("ocr", R["ocr"], flush=True)

if "tags" in quoi:
    out = {}
    for f, b in pages.items():
        t, (m, n) = chrono(lambda: M.detect_tags(b))
        out[f] = {"s": round(t, 3), "n": n}
    R["tags_actuel"] = out; print("tags", out, flush=True)

if "sdxl" in quoi:
    import torch
    b = pages["indo_03.psd"]
    det = M.detect_text(b)
    z = M.zones(det)[0]
    crop, cm, alpha, pre = M.prepare_zone(b, z)
    bi = Image.fromarray(pre).resize((1024, 1024), Image.LANCZOS); mi = Image.fromarray(cm).resize((1024, 1024))
    pp = M.pipe(); q = M.QUALITES["rapide"]
    kw = dict(prompt=M.DEFAULT_PROMPT, negative_prompt=M.NEG, image=bi, mask_image=mi, strength=0.99,
              num_inference_steps=q["steps"], guidance_scale=q["guidance"])
    pp(generator=torch.Generator("cuda").manual_seed(1), **kw)  # chauffe
    out = {}
    for n in (2, 4):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
        seq = [np.array(pp(generator=torch.Generator("cuda").manual_seed(s), **kw).images[0]) for s in range(1, n + 1)]
        torch.cuda.synchronize(); ts = time.perf_counter() - t; ps = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
        try:
            bat = pp(generator=[torch.Generator("cuda").manual_seed(s) for s in range(1, n + 1)], num_images_per_prompt=n, **kw).images
            torch.cuda.synchronize(); tb = time.perf_counter() - t; pb = torch.cuda.max_memory_allocated() / 2**20
            d = [np.abs(np.array(x).astype(int) - y.astype(int)) for x, y in zip(bat, seq)]
            out[f"{n}_variantes"] = {"sequentiel_s": round(ts, 2), "lot_s": round(tb, 2), "gain_pct": round(100 * (1 - tb / ts), 1),
                                     "vram_pic_seq_mo": round(ps), "vram_pic_lot_mo": round(pb),
                                     "ecart_moyen_vs_seq": [round(float(x.mean()), 3) for x in d], "ecart_max": [int(x.max()) for x in d]}
        except torch.OutOfMemoryError:
            out[f"{n}_variantes"] = {"sequentiel_s": round(ts, 2), "lot": "manque de VRAM"}
        torch.cuda.empty_cache()
        print("sdxl", n, out[f"{n}_variantes"], flush=True)
    # encodage du prompt seul
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5):
        pp.encode_prompt(M.DEFAULT_PROMPT, device="cuda", num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt=M.NEG)
    torch.cuda.synchronize(); out["encode_prompt_s"] = round((time.perf_counter() - t) / 5, 3)
    R["sdxl"] = out; print("sdxl", out, flush=True)

os.makedirs(os.path.join(ICI, "runs"), exist_ok=True)
with open(os.path.join(ICI, "runs", time.strftime("%Y%m%d-%H%M%S") + "_micro.json"), "w") as f:
    json.dump(R, f, indent=1)
