"""App web locale de nettoyage de texte. Lancer avec lancer_app.bat puis ouvrir http://127.0.0.1:7860"""
import base64, io, os, threading, time, uuid, webbrowser
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
import uvicorn
import moteur as M
import profil

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "fichiers")  # copies de travail des PSD glisses dans la page
app = FastAPI()
from collections import OrderedDict
CACHE = OrderedDict()   # chemin -> dict(base, mask, mtime), les plus recents a la fin


def _cache_max():
    """Nombre de pages gardees en memoire (environ 40 a 50 Mo chacune). Reglable avec la variable
    d'environnement CLEAN_CACHE_PAGES ; sinon adapte a la RAM disponible (entre 3 et 12)."""
    v = os.environ.get("CLEAN_CACHE_PAGES")
    if v and v.isdigit() and int(v) > 0:
        return int(v)
    try:
        import psutil
        return max(3, min(12, int(psutil.virtual_memory().available / 2**30 / 2)))
    except Exception:
        return 6


CACHE_MAX = _cache_max()
CACHE_LOCK = threading.Lock()
JOBS = {}    # id -> etat de la generation
FILE_LOCK = threading.Lock()


def jpeg(arr, q=90):
    b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=q)
    return Response(b.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def get_doc(path):
    if not os.path.isfile(path):
        raise HTTPException(404, "Fichier introuvable")
    mt = os.path.getmtime(path)
    with CACHE_LOCK:
        d = CACHE.get(path)
        if d and d["mtime"] == mt:
            CACHE.move_to_end(path)
            return d
    p = None
    if profil.courant() is profil._RIEN:  # ouverture seule : profil dedie
        p = profil.Profil("ouverture", path); profil.activer(p)
    try:
        base, mask = M.load(path)
    finally:
        if p:
            profil.desactiver(); p.fin()
    d = dict(base=base, mask=mask, mtime=mt)
    with CACHE_LOCK:
        CACHE[path] = d; CACHE.move_to_end(path)
        # une page retiree du cache reste en memoire tant qu'un traitement en cours l'utilise
        # (reference Python), puis elle sera simplement relue depuis le PSD si on y revient
        while len(CACHE) > CACHE_MAX:
            CACHE.popitem(last=False)
    return d


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/perf")
def perf():
    with profil._hist_lock:
        h = list(profil.HISTORIQUE)
    return {"etapes": profil.ETAPES, "historique": h}


@app.get("/api/info")
def info():
    return {"qualites": M.QUALITES, "gpu": M.torch.cuda.get_device_name(0) if M.torch.cuda.is_available() else None}


@app.get("/api/list")
def list_dir(dir: str):
    if not os.path.isdir(dir):
        raise HTTPException(404, "Dossier introuvable")
    files = sorted(f for f in os.listdir(dir) if f.lower().endswith(".psd"))
    return {"dir": os.path.abspath(dir), "files": [{"name": f, "path": os.path.join(os.path.abspath(dir), f)} for f in files]}


@app.put("/api/upload")
async def upload(name: str, request: Request):
    """Recoit un PSD glisse dans la page et le range dans fichiers/<dossier unique>/<nom>."""
    name = os.path.basename(name)
    if not name.lower().endswith(".psd"):
        raise HTTPException(400, "Seuls les fichiers .psd sont acceptés")
    d = os.path.join(WORK, time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4])
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    with open(path, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    return {"path": path, "name": name}


@app.get("/api/download")
def download(path: str):
    if not path.lower().endswith(".psd") or not os.path.isfile(path):
        raise HTTPException(404, "Fichier introuvable")
    return FileResponse(path, filename=os.path.basename(path), media_type="application/octet-stream")


class OpenReq(BaseModel):
    path: str


@app.post("/api/open")
def open_doc(r: OpenReq):
    d = get_doc(r.path)
    H, W = d["base"].shape[:2]
    mask = None
    if d["mask"] is not None and d["mask"].any():
        mask = mask_png(d["mask"])
    return {"w": W, "h": H, "mask": mask, "v": d["mtime"]}


def mask_png(m):
    H, W = m.shape
    rgba = np.zeros((H, W, 4), np.uint8); rgba[..., 0] = 255; rgba[..., 1] = 40; rgba[..., 2] = 80
    rgba[..., 3] = m
    b = io.BytesIO(); Image.fromarray(rgba).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


@app.get("/api/ignore")
def get_ignore():
    return {"text": M.read_ignore()}


class IgnoreReq(BaseModel):
    text: str


@app.post("/api/ignore")
def set_ignore(r: IgnoreReq):
    with open(M.IGNORE_FILE, "w", encoding="utf-8") as f:
        f.write(r.text)
    return {"ok": True, "n": len(M.ignore_list())}


class DetectReq(BaseModel):
    path: str
    texte: bool = True
    sfx: bool = False
    tags: bool = True
    bulles: bool = False   # ne garder que le texte des bulles blanches


DETECT_LOCK = threading.Lock()   # une seule detection a la fois (CPU : reseau + OCR)
DETECT_CACHE = OrderedDict()     # cle -> resultat ; une page deja detectee n'est pas redetectee
DETECT_CACHE_MAX = 64


def _cle_detection(r):
    """Tout ce qui influence le resultat : fichier (et sa date), options, liste 'ne pas effacer', tags."""
    import hashlib
    h = hashlib.sha1(M.read_ignore().encode("utf-8"))
    if os.path.isdir(M.TAGS_DIR):
        for f in sorted(os.listdir(M.TAGS_DIR)):
            st = os.stat(os.path.join(M.TAGS_DIR, f)); h.update(f"{f}{st.st_size}{st.st_mtime}".encode())
    return (os.path.abspath(r.path), os.path.getmtime(r.path), r.texte, r.sfx, r.tags, r.bulles, h.hexdigest())


@app.post("/api/detect")
def detect(r: DetectReq):
    if not os.path.isfile(r.path):
        raise HTTPException(404, "Fichier introuvable")
    cle = _cle_detection(r)
    with DETECT_LOCK:  # si la meme page est deja en cours de detection, on attend son resultat ici
        if cle in DETECT_CACHE:
            DETECT_CACHE.move_to_end(cle)
            return DETECT_CACHE[cle] | {"cache": True}
        p = profil.Profil("detection", r.path, sfx=r.sfx, tags=r.tags, texte=r.texte, bulles=r.bulles); profil.activer(p)
        try:
            res = _detect(r, p)
        finally:
            profil.desactiver(); p.fin()
        DETECT_CACHE[cle] = res
        while len(DETECT_CACHE) > DETECT_CACHE_MAX:
            DETECT_CACHE.popitem(last=False)
        return res


def _detect(r, p):
    base = get_doc(r.path)["base"]
    H, W = base.shape[:2]
    m = np.zeros((H, W), np.uint8); n = nt = 0
    tg, nt = M.detect_tags(base)
    if r.texte or r.sfx or r.bulles:   # "bulles blanches" suffit a lancer la detection du texte
        t = M.detect_text(base, sfx=r.sfx)
        # le texte qui fait partie d'un tag (ex. "Crescent Moon") depend de la case Tags, pas Texte
        t[M.cv2.dilate(tg, np.ones((31, 31), np.uint8)) > 0] = 0
        if r.bulles:
            t = M.bulles_blanches(base, t)
        if t.any():
            _, n = M.ndimage.label(M.cv2.dilate(t, np.ones((25, 25), np.uint8)))
        m = np.maximum(m, t)
    if r.tags and not r.bulles:   # les tags sont sur le dessin, jamais dans une bulle
        m = np.maximum(m, tg)
    else:
        nt = 0
    p.compte("zones_detectees", int(n)); p.compte("tags", int(nt))
    return {"mask": mask_png(m) if m.any() else None, "zones": int(n), "tags": int(nt), "w": W, "h": H}


@app.get("/api/image")
def image(path: str, v: float = 0):
    return jpeg(get_doc(path)["base"], 92)


class GenReq(BaseModel):
    path: str
    mask: str
    qualite: str = "normal"
    prompt: str = ""


def run_job(jid, path, mask, qualite, prompt):
    j = JOBS[jid]
    p = profil.Profil("generation", path, qualite=qualite); profil.activer(p)
    try:
        if qualite == "bulles":  # bulles blanches seulement : remplissage direct, ni LaMa ni GPU
            base = get_doc(path)["base"]
            fill, A, nb, _ = M.classer_bulles(base, mask, blanches=True)[1]
            b = M.finir_bulles(base, (fill, A, nb, []))
            if not b:
                raise ValueError("Aucune bulle blanche dans le masque.")
            j["bulles"] = b; j["nbulles"] = b["count"]
            j["state"] = "fini"; j["message"] = f"{b['count']} bulle(s) blanche(s) nettoyée(s)"
            return
        with M.GPU_LOCK:
            base = get_doc(path)["base"]
            art, bulles = M.split_bubbles(base, mask)
            if bulles:
                j["bulles"] = bulles
                j["nbulles"] = bulles["count"]
            zs = M.zones(art)
            if not zs and not bulles:
                raise ValueError("Le masque est vide : peins d'abord sur les textes à effacer.")
            if zs:
                j["message"] = "Chargement de l'IA…"
                M.pipe(); M.lama()
            n = M.QUALITES[qualite]["variantes"]
            seeds = list(range(1, n + 1))
            j["total"] = len(zs) * n * M.steps_per_variant(qualite)
            t0 = time.time()

            def tick():
                j["done"] += 1
                el = time.time() - t0
                j["eta"] = el / j["done"] * (j["total"] - j["done"])

            # le processeur prepare (LaMa) les zones suivantes pendant que le GPU genere la zone en cours
            from concurrent.futures import ThreadPoolExecutor
            cpu = ThreadPoolExecutor(1)
            preps = [cpu.submit(profil.lance(M.prepare_zone, p), base, z, zi) for zi, z in enumerate(zs)]
            for zi, z in enumerate(zs):
                j["message"] = f"Zone {zi + 1}/{len(zs)}"
                with profil.etape("attente_cpu", zone=zi):
                    prep = preps[zi].result()
                crop, alpha, res = M.generate_zone(base, z, seeds, qualite, prompt, on_step=tick,
                                                   prep=prep, zi=zi)
                j["data"].append(dict(x=z[0], y=z[1], side=z[2], crop=crop, alpha=alpha, res=res))
                j["zones"].append(dict(x=z[0], y=z[1], side=z[2], seeds=seeds))
            cpu.shutdown(wait=False)
            j["state"] = "fini"; j["message"] = f"Terminé en {time.time() - t0:.0f} s"
    except Exception as e:
        j["state"] = "erreur"; j["message"] = str(e)
    finally:
        profil.desactiver(); j["perf"] = p.fin().resume()


@app.post("/api/generate")
def generate(r: GenReq):
    if r.qualite not in M.QUALITES and r.qualite != "bulles":
        raise HTTPException(400, "Qualité inconnue")
    d = get_doc(r.path)
    H, W = d["base"].shape[:2]
    png = base64.b64decode(r.mask.split(",", 1)[1])
    a = np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3]
    if a.shape != (H, W):
        raise HTTPException(400, "Taille du masque incorrecte")
    mask = ((a > 10) * 255).astype(np.uint8)
    jid = uuid.uuid4().hex[:10]
    # une nouvelle generation de la page remplace les precedentes (terminees) : leurs images ne sont plus
    # accessibles depuis l'interface, on les libere. Une generation encore en cours n'est jamais touchee.
    for k, old in list(JOBS.items()):
        if old.get("path") == r.path and old.get("state") != "en cours":
            _liberer(old)
    JOBS[jid] = dict(state="en cours", message="En attente du GPU…", done=0, total=1, eta=None,
                     zones=[], data=[], path=r.path, bulles=None, nbulles=0)
    threading.Thread(target=run_job, args=(jid, r.path, mask, r.qualite, r.prompt), daemon=True).start()
    return {"job": jid}


def _liberer(j):
    """Libere les images d'une generation (garde l'etat et les mesures)."""
    j["data"] = []; j["bulles"] = None; j["libere"] = True


@app.get("/api/job/{jid}")
def job(jid: str):
    j = JOBS.get(jid) or {}
    if not j:
        raise HTTPException(404)
    out = {k: j[k] for k in ("state", "message", "done", "total", "eta", "zones", "nbulles")}
    if j.get("perf"):
        out["perf"] = j["perf"]
    b = j["bulles"]
    if b:
        out["bulles_box"] = dict(x=b["x"], y=b["y"], w=b["alpha"].shape[1], h=b["alpha"].shape[0])
    return out


@app.get("/api/job/{jid}/bulles.png")
def job_bulles(jid: str):
    j = JOBS.get(jid)
    if not j or not j.get("bulles"):
        raise HTTPException(404, "Résultat introuvable (déjà appliqué ou remplacé)")
    b = j["bulles"]
    rgba = np.dstack([np.clip(b["rgb"], 0, 255).astype(np.uint8), (b["alpha"] * 255).astype(np.uint8)])
    buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/job/{jid}/{zi}/{seed}.jpg")
def job_img(jid: str, zi: int, seed: int):
    j = JOBS.get(jid)
    if not j or j.get("libere") or zi >= len(j["data"]) or (seed and seed not in j["data"][zi]["res"]):
        raise HTTPException(404, "Résultat introuvable (déjà appliqué ou remplacé)")
    z = j["data"][zi]
    return jpeg(z["crop"] if seed == 0 else M.apercu(z["res"][seed], z["crop"], z["alpha"]))


class ApplyReq(BaseModel):
    job: str
    choices: dict  # index de zone -> graine (0 = garder l'original)
    dest: str = ""  # dossier ou copier le PSD termine (facultatif)


@app.get("/api/zip")
def zip_files(paths: str):
    """Zip (sans compression, les PSD ne se compressent presque pas) des PSD demandes."""
    import json, tempfile, zipfile
    lst = [p for p in json.loads(paths) if p.lower().endswith(".psd") and os.path.isfile(p)]
    if not lst:
        raise HTTPException(404, "Aucun fichier")
    tmp = os.path.join(tempfile.gettempdir(), "clean_texte_export.zip")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        used = set()
        for p in lst:
            n = os.path.basename(p); k = 2
            while n in used:
                n = f"{os.path.splitext(os.path.basename(p))[0]} ({k}).psd"; k += 1
            used.add(n); z.write(p, n)
    return FileResponse(tmp, filename="pages_nettoyees.zip", media_type="application/zip")


@app.post("/api/apply")
def apply(r: ApplyReq):
    j = JOBS.get(r.job)
    if not j:
        raise HTTPException(404)
    if j.get("libere"):
        raise HTTPException(410, "Cette génération a déjà été appliquée ou remplacée")
    if j.get("state") != "fini":
        raise HTTPException(409, "La génération n'est pas terminée")
    patches = []
    b = j["bulles"]
    if b and int(r.choices.get("bulles", 0)):
        patches.append((b["x"], b["y"], b["rgb"], b["alpha"]))
    for zi, z in enumerate(j["data"]):
        s = int(r.choices.get(str(zi), 0))
        if s:
            patches.append((z["x"], z["y"], z["res"][s], z["alpha"]))
    if not patches:
        raise HTTPException(400, "Rien à appliquer")
    dest = r.dest.strip().strip('"')
    if dest and not os.path.isdir(dest):
        raise HTTPException(400, f"Dossier de sortie introuvable : {dest}")
    p = profil.Profil("ecriture", j["path"]); profil.activer(p)
    try:
        with FILE_LOCK:  # l'ecriture n'a pas besoin du GPU : elle n'attend plus une generation en cours
            M.apply_patches(j["path"], patches)
    finally:
        profil.desactiver(); p.fin()
    with CACHE_LOCK:
        CACHE.pop(j["path"], None)
    nbulles = j["nbulles"]
    _liberer(j)  # ecrit dans le PSD : les images de cette generation ne servent plus
    copied = None
    if dest:
        import shutil
        copied = os.path.join(dest, os.path.basename(j["path"]))
        if os.path.abspath(copied) != os.path.abspath(j["path"]):
            shutil.copy2(j["path"], copied)
    nz = len(patches) - (1 if b and int(r.choices.get("bulles", 0)) else 0)
    return {"ok": True, "zones": nz, "bulles": nbulles if len(patches) > nz else 0, "copie": copied}


def purge_work(days=7):
    """Supprime les copies de travail de plus de 7 jours (les PSD font 50-80 Mo chacun)."""
    if not os.path.isdir(WORK):
        return
    import shutil
    limit = time.time() - days * 86400
    for d in os.listdir(WORK):
        p = os.path.join(WORK, d)
        if os.path.isdir(p) and os.path.getmtime(p) < limit:
            shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    purge_work()
    threading.Thread(target=M.prechauffer_detection, daemon=True).start()
    if not os.environ.get("CLEAN_NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:7860")).start()
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
