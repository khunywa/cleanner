"""Benchmark "chapitre" : reproduit "Nettoyer toutes les pages" puis "Appliquer a toutes les pages"
sur des COPIES des pages de bench/data (chaque page en N exemplaires), et mesure temps et RAM.

  python bench/bench_chapitre.py --label x [--copies 2] [--anticipation] [--racine CHEMIN_DU_CODE]

--racine : dossier du code a tester (ex. une copie git d'un ancien commit) ; par defaut ce depot.
--anticipation : detection de la page N+1 pendant la generation de la page N (optimisation 2),
  meme algorithme que l'interface. Sans cette option : algorithme sequentiel d'origine.
"""
import argparse, base64, gc, io, json, os, shutil, sys, threading, time
import numpy as np
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--label", default="chapitre")
ap.add_argument("--copies", type=int, default=2)
ap.add_argument("--qualite", default="rapide")
ap.add_argument("--anticipation", action="store_true")
ap.add_argument("--racine", default=os.path.dirname(ICI))
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.racine))
os.environ["CLEAN_NO_BROWSER"] = "1"

import psutil  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import app  # noqa: E402
from psd_tools import PSDImage  # noqa: E402

rss = lambda: round(psutil.Process().memory_info().rss / 2**20)
data = os.path.join(ICI, "data")
out = os.path.join(ICI, "runs", time.strftime("%Y%m%d-%H%M%S") + "_chap_" + a.label)
os.makedirs(out)
pages = []
for k in range(a.copies):
    for f in sorted(x for x in os.listdir(data) if x.endswith(".psd")):
        p = os.path.join(out, f"{k}_{f}"); shutil.copy(os.path.join(data, f), p); pages.append(p)

c = TestClient(app.app)
R = {"label": a.label, "racine": os.path.abspath(a.racine), "anticipation": a.anticipation, "pages": [], "ram_mo": [("debut", rss())]}


def detect(p):
    t = time.perf_counter()
    d = c.post("/api/detect", json={"path": p, "texte": True, "sfx": False, "tags": True}).json()
    return d, time.perf_counter() - t


t0 = time.perf_counter()
jobs = {}
pref = None  # (page, thread, resultat)
for i, p in enumerate(pages):
    nom = os.path.basename(p)
    c.post("/api/open", json={"path": p})
    if pref and pref[0] == p:
        pref[1].join(); d, td = pref[2]["r"]; td_vis = 0.0
    else:
        d, td = detect(p); td_vis = td
    pref = None
    if not d["mask"]:
        continue
    jid = c.post("/api/generate", json={"path": p, "mask": d["mask"], "qualite": a.qualite, "prompt": ""}).json()["job"]
    tg = time.perf_counter()
    if a.anticipation and i + 1 < len(pages):  # detection de la page suivante pendant la generation
        nxt = pages[i + 1]; box = {}
        def run(nxt=nxt, box=box):
            c.post("/api/open", json={"path": nxt}); box["r"] = detect(nxt)
        th = threading.Thread(target=run); th.start(); pref = (nxt, th, box)
    while (j := c.get(f"/api/job/{jid}").json())["state"] == "en cours":
        time.sleep(0.25)
    gen = time.perf_counter() - tg
    jobs[p] = j | {"id": jid}
    R["pages"].append({"page": nom, "detection_s": round(td, 2), "detection_visible_s": round(td_vis, 2), "generation_s": round(gen, 2), "etat": j["state"]})
    gc.collect(); R["ram_mo"].append((f"apres_generation_{nom}", rss()))
    print(f"{nom:20s} det {td:5.1f}s (visible {td_vis:4.1f}s) gen {gen:5.1f}s  RAM {rss()} Mo", flush=True)
R["temps_generation_chapitre_s"] = round(time.perf_counter() - t0, 1)

t1 = time.perf_counter()
for p, j in jobs.items():
    ch = {str(i): z["seeds"][0] for i, z in enumerate(j["zones"])}
    if j.get("nbulles"):
        ch["bulles"] = 1
    c.post("/api/apply", json={"job": j["id"], "choices": ch}).raise_for_status()
    gc.collect(); R["ram_mo"].append((f"apres_application_{os.path.basename(p)}", rss()))
R["temps_application_s"] = round(time.perf_counter() - t1, 1)
R["temps_total_s"] = round(time.perf_counter() - t0, 1)
gc.collect(); R["ram_mo"].append(("fin", rss()))
for p in pages:
    Image.fromarray(np.array(PSDImage.open(p).composite(force=True).convert("RGB"))).save(p[:-4] + "_rendu.png")
    os.remove(p)
    shutil.rmtree(os.path.join(out, "backup"), ignore_errors=True)
with open(os.path.join(out, "resultats.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(f"generation chapitre {R['temps_generation_chapitre_s']}s, application {R['temps_application_s']}s, total {R['temps_total_s']}s")
print("RAM", R["ram_mo"])
print("->", out)
