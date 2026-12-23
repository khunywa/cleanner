"""Benchmark reproductible du pipeline complet, sur COPIES des pages de bench/data/.

Chaque page passe par les memes routes que l'app : ouverture -> detection -> generation -> application
(version 1 partout + bulles, comme "Appliquer a toutes les pages"). Rien n'est ecrit hors de bench/runs/.

  python bench/bench.py --label reference
  python bench/bench.py --label essai --qualite rapide normal --compare bench/runs/<dossier_reference>

Sorties dans bench/runs/<date>_<label>/ : resultats.json, et pour chaque page le masque detecte et le rendu
final (PNG) pour comparer la qualite entre deux versions du code.
"""
import argparse, base64, io, json, os, shutil, sys, time
import numpy as np
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, RACINE)
os.environ["CLEAN_NO_BROWSER"] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--qualite", nargs="+", default=["rapide"])
    ap.add_argument("--pages", nargs="*", help="noms de fichiers dans bench/data (defaut : tous)")
    ap.add_argument("--normal-pages", nargs="*", default=["indo_03.psd"], help="pages aussi testees en qualite normal")
    ap.add_argument("--compare", help="dossier d'un run precedent pour comparer masques et rendus")
    a = ap.parse_args()

    from fastapi.testclient import TestClient
    from psd_tools import PSDImage
    import app, profil
    import torch

    data = os.path.join(ICI, "data")
    pages = a.pages or sorted(f for f in os.listdir(data) if f.lower().endswith(".psd"))
    out = os.path.join(ICI, "runs", time.strftime("%Y%m%d-%H%M%S") + "_" + a.label)
    os.makedirs(out)
    c = TestClient(app.app)
    res = {"label": a.label, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "git": os.popen(f'git -C "{RACINE}" rev-parse --short HEAD').read().strip(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "runs": []}

    def dernier(type_, page):
        h = c.get("/api/perf").json()["historique"]
        return next((x for x in reversed(h) if x["type"] == type_ and x["page"] == page), None)

    t_global = time.perf_counter()
    for q in a.qualite + (["normal"] if "normal" not in a.qualite and a.normal_pages else []):
        for pg in pages:
            if q == "normal" and "normal" not in a.qualite and pg not in a.normal_pages:
                continue
            nom = f"{os.path.splitext(pg)[0]}_{q}"
            p = os.path.join(out, nom + ".psd")
            shutil.copy(os.path.join(data, pg), p)
            app.CACHE.clear()
            r = {"page": pg, "qualite": q, "murs_s": {}}
            t = time.perf_counter(); c.post("/api/open", json={"path": p}).raise_for_status(); r["murs_s"]["ouverture"] = time.perf_counter() - t
            r["profil_ouverture"] = dernier("ouverture", os.path.basename(p))
            t = time.perf_counter()
            d = c.post("/api/detect", json={"path": p, "texte": True, "sfx": False, "tags": True}).json()
            r["murs_s"]["detection"] = time.perf_counter() - t
            r["profil_detection"] = dernier("detection", os.path.basename(p))
            r["blocs"], r["tags"] = d["zones"], d["tags"]
            if not d["mask"]:
                r["note"] = "rien detecte"; res["runs"].append(r); continue
            Image.open(io.BytesIO(base64.b64decode(d["mask"].split(",", 1)[1]))).getchannel("A").save(os.path.join(out, nom + "_masque.png"))
            t = time.perf_counter()
            jid = c.post("/api/generate", json={"path": p, "mask": d["mask"], "qualite": q, "prompt": ""}).json()["job"]
            while (j := c.get(f"/api/job/{jid}").json())["state"] == "en cours":
                time.sleep(0.25)
            r["murs_s"]["generation"] = time.perf_counter() - t
            r["etat"], r["profil_generation"] = j["state"], j.get("perf")
            if j["state"] != "fini":
                r["erreur"] = j["message"]; res["runs"].append(r); continue
            ch = {str(i): z["seeds"][0] for i, z in enumerate(j["zones"])}
            if j.get("nbulles"):
                ch["bulles"] = 1
            t = time.perf_counter()
            c.post("/api/apply", json={"job": jid, "choices": ch}).raise_for_status()
            r["murs_s"]["ecriture"] = time.perf_counter() - t
            r["profil_ecriture"] = dernier("ecriture", os.path.basename(p))
            r["murs_s"]["total_page"] = sum(r["murs_s"].values())
            # coherence : chaque zone traitee une seule fois
            pg_ = r["profil_generation"]; cp = pg_["compteurs"]; n = len(j["zones"])
            nv = app.M.QUALITES[q]["variantes"]
            r["verif"] = {
                "zones_sdxl_ok": cp.get("zones_sdxl", 0) == n,
                "variantes_ok": cp.get("variantes_sdxl", 0) == n * nv,
                "lama_une_fois_par_zone": pg_["etapes"].get("lama", {}).get("appels", 0) == n + cp.get("zones_lama_seul", 0),
            }
            Image.fromarray(np.array(PSDImage.open(p).composite(force=True).convert("RGB"))).save(os.path.join(out, nom + "_rendu.png"))
            r["fichier"] = nom
            res["runs"].append(r)
            print(f"{nom:22s} total {r['murs_s']['total_page']:6.1f}s | ouv {r['murs_s']['ouverture']:.1f} det {r['murs_s']['detection']:.1f} "
                  f"gen {r['murs_s']['generation']:.1f} ecr {r['murs_s']['ecriture']:.1f} | zones IA {n}, bulles {j.get('nbulles', 0)} | {r['verif']}", flush=True)
    res["total_s"] = time.perf_counter() - t_global
    if a.compare:
        res["comparaison"] = compare(out, a.compare)
    with open(os.path.join(out, "resultats.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("->", out)


def compare(new, old):
    """Compare masques (identiques ?) et rendus (ecart moyen / max, % de pixels differents)."""
    out = {}
    for f in sorted(os.listdir(old)):
        if not f.endswith((".png")) or not os.path.exists(os.path.join(new, f)):
            continue
        a = np.array(Image.open(os.path.join(old, f))).astype(np.int16)
        b = np.array(Image.open(os.path.join(new, f))).astype(np.int16)
        if a.shape != b.shape:
            out[f] = {"tailles_differentes": True}; continue
        d = np.abs(a - b)
        d = d.max(2) if d.ndim == 3 else d
        out[f] = {"identique": bool(d.max() == 0), "ecart_moyen": round(float(d.mean()), 4), "ecart_max": int(d.max()),
                  "pct_pixels_diff_sup_8": round(float((d > 8).mean() * 100), 4)}
    for k, v in out.items():
        print(f"  {k:32s} {v}")
    return out


if __name__ == "__main__":
    main()
