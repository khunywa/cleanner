"""App web locale de nettoyage de texte. Lancer avec lancer_app.bat puis ouvrir http://127.0.0.1:7861"""
import base64, io, json, os, re, shutil, threading, time, uuid, webbrowser
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
from pydantic import BaseModel
import uvicorn
import moteur as M
import profil

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "fichiers")  # PSD glisses dans la page, le temps de les nettoyer (voir purge_work)
A_RECUPERER = "a_recuperer"               # temoin : la copie contient un resultat pas encore enregistre ailleurs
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
REGEN_LOCK = threading.Lock()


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
    return FileResponse(os.path.join(HERE, "static", "index.html"), headers={"Cache-Control": "no-store"})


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


def _copie_de_travail(path):
    """Dossier de travail d'un PSD glisse dans la page (fichiers/<date>-<id>/), None pour tout autre fichier."""
    d = os.path.dirname(os.path.abspath(path))
    if os.path.dirname(d) == os.path.abspath(WORK) and re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", os.path.basename(d)):
        return d
    return None


def _a_recuperer(path, oui):
    d = _copie_de_travail(path)
    if not d or not os.path.isdir(d):
        return
    t = os.path.join(d, A_RECUPERER)
    if oui:
        open(t, "w").close()
    elif os.path.exists(t):
        os.remove(t)


def _oublier(path):
    """Supprime une copie de travail, sauf si elle sert encore (generation, file d'attente) ou si son
    resultat n'a pas ete recupere. Ne touche jamais un fichier hors de fichiers/."""
    d = _copie_de_travail(path)
    if not d or os.path.exists(os.path.join(d, A_RECUPERER)):
        return False
    p = os.path.normcase(os.path.abspath(path))
    meme = lambda q: os.path.normcase(os.path.abspath(q)) == p
    for j in list(JOBS.values()):
        if meme(j.get("path", "")) and (j.get("state") == "en cours" or j.get("regen", {}).get("state") == "en cours"):
            return False
    for e in file_attente().etat():
        if any(meme(pg["path"]) and pg["etat"] not in ("enregistrée", "remplacée", "rien") for pg in e["pages"]):
            return False
    for j in list(JOBS.values()):
        if meme(j.get("path", "")):
            _liberer(j)
    with CACHE_LOCK:
        CACHE.pop(path, None)
    shutil.rmtree(d, ignore_errors=True)
    return True


class CopiesReq(BaseModel):
    paths: list[str]


@app.post("/api/upload/recupere")
def copies_recuperees(r: CopiesReq):
    """Le resultat a bien ete ecrit dans le fichier d'origine."""
    for p in r.paths:
        _a_recuperer(p, False)
    return {"ok": True}


@app.post("/api/upload/fermer")
def fermer_copies(r: CopiesReq):
    """La page se ferme : ses copies de travail ne servent plus."""
    return {"supprimees": sum(_oublier(p) for p in r.paths)}


@app.get("/api/download")
def download(path: str, garder: bool = False):
    if not path.lower().endswith(".psd") or not os.path.isfile(path):
        raise HTTPException(404, "Fichier introuvable")
    if not garder:
        _a_recuperer(path, False)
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


@app.get("/api/image")
def image(path: str, v: float = 0):
    return jpeg(get_doc(path)["base"], 92)


class GenReq(BaseModel):
    path: str
    mask: str
    qualite: str = "normal"
    prompt: str = ""
    prompt_auto: bool = False   # champ Decor vide : decrire le decor de chaque zone


class Annule(Exception):
    pass


def _preparer(base, z, zi, auto, j):
    """Fil processeur : LaMa pre-remplit la zone, puis (si demande) le tagger decrit son decor."""
    prep = M.prepare_zone(base, z, zi)
    leg = None
    if auto and not j.get("annuler"):
        try:
            leg = M.legende_zone(prep[3], prep[1])
        except Exception as e:   # modele non telechargeable (hors ligne...) : on garde le prompt par defaut
            j["avert"] = f"Description automatique du décor indisponible ({e})"
    return prep, leg


def run_job(jid, path, mask, qualite, prompt, prompt_auto=False):
    j = JOBS[jid]
    j["reglages"] = dict(qualite=qualite, prompt=prompt, prompt_auto=prompt_auto)
    p = profil.Profil("generation", path, qualite=qualite); profil.activer(p)
    cpu = None
    try:
        with M.GPU_LOCK:
            base = get_doc(path)["base"]
            zs = M.zones(mask)
            if not zs:
                raise ValueError("Le masque est vide : peins d'abord sur les textes à effacer.")
            j["message"] = "Chargement de l'IA…"
            M.pipe(); M.lama()
            n = M.QUALITES[qualite]["variantes"]
            seeds = list(range(1, n + 1))
            j["total"] = len(zs) * n * M.steps_per_variant(qualite)
            t0 = time.time()

            def tick():
                if j.get("annuler"):
                    raise Annule()
                j["done"] += 1
                el = time.time() - t0
                j["eta"] = el / j["done"] * (j["total"] - j["done"])

            # le processeur prepare (LaMa, description du decor) les zones suivantes pendant que le GPU genere
            # la zone en cours
            auto = prompt_auto and not prompt.strip()
            from concurrent.futures import ThreadPoolExecutor
            cpu = ThreadPoolExecutor(1)
            preps = [cpu.submit(profil.lance(_preparer, p), base, z, zi, auto, j) for zi, z in enumerate(zs)]
            for zi, z in enumerate(zs):
                j["message"] = f"Zone {zi + 1}/{len(zs)}"
                with profil.etape("attente_cpu", zone=zi):
                    prep, leg = preps[zi].result()
                crop, alpha, res = M.generate_zone(base, z, seeds, qualite, leg[0] if leg else prompt,
                                                   on_step=tick, prep=prep, zi=zi)
                j["data"].append(dict(x=z[0], y=z[1], side=z[2], crop=crop, alpha=alpha, res=res))
                j["zones"].append(dict(x=z[0], y=z[1], side=z[2], seeds=seeds, decor=leg[1] if leg else None,
                                       prompt=leg[0] if leg else prompt))
            j["state"] = "fini"; j["message"] = f"Terminé en {time.time() - t0:.0f} s"
    except Annule:
        j["state"] = "erreur"; j["message"] = "Génération annulée"
    except Exception as e:
        j["state"] = "erreur"; j["message"] = str(e)
    finally:
        if cpu is not None:
            cpu.shutdown(wait=False, cancel_futures=True)
        profil.desactiver(); j["perf"] = p.fin().resume()


def masque_de_png(data_url, H, W):
    """Masque (uint8 0/255) depuis le PNG envoye par la page (data URL, rouge sur transparent)."""
    return _masque_png_brut(base64.b64decode(data_url.split(",", 1)[1]), H, W)


def _masque_png_brut(png, H, W):
    a = np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3]
    if a.shape != (H, W):
        raise HTTPException(400, "Taille du masque incorrecte")
    return ((a > 10) * 255).astype(np.uint8)


def creer_job(path, mask, qualite, prompt="", prompt_auto=False, fil=True, sur_id=None):
    """Enregistre une generation et la lance (dans un fil, ou ici meme si fil=False). Renvoie son id.
    sur_id(jid) est appele des que l'id existe (avant la generation, utile si fil=False)."""
    if qualite not in M.QUALITES:
        raise HTTPException(400, "Qualité inconnue")
    jid = uuid.uuid4().hex[:10]
    # une nouvelle generation de la page remplace les precedentes (terminees) : leurs images ne sont plus
    # accessibles depuis l'interface, on les libere. Une generation encore en cours n'est jamais touchee.
    for k, old in list(JOBS.items()):
        if (old.get("path") == path and old.get("state") != "en cours"
                and old.get("regen", {}).get("state") != "en cours"):
            _liberer(old)
    JOBS[jid] = dict(state="en cours", message="En attente du GPU…", done=0, total=1, eta=None,
                     zones=[], data=[], path=path)
    args = (jid, path, mask, qualite, prompt, prompt_auto)
    if sur_id:
        sur_id(jid)
    if fil:
        threading.Thread(target=run_job, args=args, daemon=True).start()
    else:
        run_job(*args)
    return jid


@app.post("/api/generate")
def generate(r: GenReq):
    if r.qualite not in M.QUALITES:
        raise HTTPException(400, "Qualité inconnue")
    H, W = get_doc(r.path)["base"].shape[:2]
    return {"job": creer_job(r.path, masque_de_png(r.mask, H, W), r.qualite, r.prompt, r.prompt_auto)}


# ---------- resultats stockes sur disque ----------
# Une generation lancee par la file d'attente est rangee sur disque des qu'elle est finie (une page = plusieurs
# centaines de Mo de variantes en memoire) : j["data"][zi] ne garde alors que la position et le
# chemin d'un .npz, relu a la demande (vignette, application).

def stocker_job(jid, dossier):
    j = JOBS[jid]
    os.makedirs(dossier, exist_ok=True)
    data = []
    for zi, z in enumerate(j["data"]):
        if "fichier" in z:
            data.append(z)
            continue
        f = os.path.join(dossier, f"zone{zi}.npz")
        np.savez_compressed(f, crop=z["crop"], alpha=z["alpha"], **{f"s{s}": v for s, v in z["res"].items()})
        data.append(dict(x=z["x"], y=z["y"], side=z["side"], seeds=list(z["res"]), fichier=f))
    j["data"], j["dossier"] = data, dossier
    meta = {k: j[k] for k in ("state", "message", "done", "total", "zones", "path", "data")}
    meta["reglages"] = j.get("reglages", {})
    tmp = os.path.join(dossier, "job.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    os.replace(tmp, os.path.join(dossier, "job.json"))


def restaurer_job(jid, dossier):
    """Recharge une generation rangee sur disque (apres un redemarrage de l'app). Faux si elle n'existe plus."""
    try:
        with open(os.path.join(dossier, "job.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return False
    JOBS[jid] = dict(meta, eta=None, dossier=dossier)
    return True


def _zone(j, zi, seeds=()):
    """Donnees d'une zone : crop, alpha et les variantes demandees (toutes si seeds est vide)."""
    z = j["data"][zi]
    if "fichier" not in z:
        return z
    with np.load(z["fichier"]) as d:
        return dict(z, crop=d["crop"], alpha=d["alpha"], res={s: d[f"s{s}"] for s in (seeds or z["seeds"])})


def _graines(j, zi):
    z = j["data"][zi]
    return z["seeds"] if "fichier" in z else list(z["res"])


def _liberer(j):
    """Libere les images d'une generation (garde l'etat et les mesures)."""
    j["data"] = []; j["libere"] = True
    if j.get("dossier"):
        shutil.rmtree(j.pop("dossier"), ignore_errors=True)


@app.get("/api/job/{jid}")
def job(jid: str):
    j = JOBS.get(jid) or {}
    if not j:
        raise HTTPException(404)
    out = {k: j[k] for k in ("state", "message", "done", "total", "eta", "zones")}
    for k in ("perf", "avert", "regen"):
        if j.get(k):
            out[k] = j[k]
    return out


@app.get("/api/job/{jid}/{zi}/{seed}.jpg")
def job_img(jid: str, zi: int, seed: int):
    j = JOBS.get(jid)
    if not j or j.get("libere") or zi >= len(j["data"]) or (seed and seed not in _graines(j, zi)):
        raise HTTPException(404, "Résultat introuvable (déjà appliqué ou remplacé)")
    z = _zone(j, zi, [seed] if seed else [])
    return jpeg(z["crop"] if seed == 0 else M.apercu(z["res"][seed], z["crop"], z["alpha"]))


@app.get("/api/job/{jid}/{zi}/{seed}.png")
def job_patch(jid: str, zi: int, seed: int):
    """Seule la partie nettoyée doit recouvrir les bandes voisines."""
    j = JOBS.get(jid)
    if not j or not 0 <= zi < len(j["data"]) or seed not in _graines(j, zi):
        raise HTTPException(404)
    z = _zone(j, zi, [seed])
    buf = io.BytesIO()
    Image.fromarray(np.dstack((z["res"][seed], np.uint8(z["alpha"] * 255)))).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


class RegenReq(BaseModel):
    index: int   # zone a relancer


def _regenerer(jid, index):
    """Six variantes de plus pour une zone, en qualite Max ; les anciennes sont gardees."""
    j = JOBS[jid]
    r = j["regen"]
    try:
        base = get_doc(j["path"])["base"]
        prompt = j["zones"][index].get("prompt", j.get("reglages", {}).get("prompt", ""))
        old = _zone(j, index)
        cm = (old["alpha"] > 0.02).astype(np.uint8) * 255
        start = max(_graines(j, index), default=0) + 1
        with M.GPU_LOCK:
            r["message"] = "Six versions de plus…"
            _, _, versions = M.generate_zone(base, (old["x"], old["y"], old["side"], cm), list(range(start, start + 6)),
                                             "max", prompt, on_step=lambda: r.update(done=r["done"] + 1))
        with REGEN_LOCK:   # publiees seulement quand elles sont toutes pretes
            z = dict(old, res={**old["res"], **versions})
            z.pop("fichier", None)   # reecrire aussi les nouvelles variantes si le resultat etait sur disque
            j["data"][index] = z
            j["zones"][index]["seeds"] = list(z["res"])
            if j.get("dossier"):
                stocker_job(jid, j["dossier"])
            r.update(state="fini", message="Six nouvelles versions générées")
    except Exception as e:
        r.update(state="erreur", message=str(e))


@app.post("/api/job/{jid}/regenerate")
def regenerer(jid: str, req: RegenReq):
    with REGEN_LOCK:
        j = JOBS.get(jid)
        if not j or j.get("libere"):
            raise HTTPException(404, "Résultat indisponible")
        if j["state"] != "fini" or j.get("regen", {}).get("state") == "en cours":
            raise HTTPException(409, "Une génération est déjà en cours")
        if not 0 <= req.index < len(j["zones"]):
            raise HTTPException(404, "Zone introuvable")
        j["regen"] = dict(state="en cours", done=0, message="En attente du GPU…")
        threading.Thread(target=_regenerer, args=(jid, req.index), daemon=True).start()
    return {"ok": True}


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
    fd, tmp = tempfile.mkstemp(prefix="clean_texte_", suffix=".zip"); os.close(fd)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        used = set()
        for p in lst:
            n = os.path.basename(p); k = 2
            while n in used:
                n = f"{os.path.splitext(os.path.basename(p))[0]} ({k}).psd"; k += 1
            used.add(n); z.write(p, n)
    for p in lst:
        _a_recuperer(p, False)
    return FileResponse(tmp, filename="pages_nettoyees.zip", media_type="application/zip",
                        background=BackgroundTask(os.remove, tmp))   # le zip ne reste pas sur le disque


def choix_par_defaut(jid):
    """Version 1 de chaque zone : ce que la file d'attente applique sans intervention."""
    j = JOBS[jid]
    return {str(zi): z["seeds"][0] for zi, z in enumerate(j["zones"]) if z["seeds"]}


def appliquer_job(jid, choices, dest=""):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404)
    if j.get("libere"):
        raise HTTPException(410, "Cette génération a déjà été appliquée ou remplacée")
    if j.get("state") != "fini" or j.get("regen", {}).get("state") == "en cours":
        raise HTTPException(409, "La génération n'est pas terminée")
    patches = []
    for zi in range(len(j["data"])):
        s = int(choices.get(str(zi), 0))
        if s:
            z = _zone(j, zi, [s])
            patches.append((z["x"], z["y"], z["res"][s], z["alpha"]))
    if not patches:
        raise HTTPException(400, "Rien à appliquer")
    dest = dest.strip().strip('"')
    if dest and not os.path.isdir(dest):
        raise HTTPException(400, f"Dossier de sortie introuvable : {dest}")
    p = profil.Profil("ecriture", j["path"]); profil.activer(p)
    try:
        with FILE_LOCK:  # l'ecriture n'a pas besoin du GPU : elle n'attend plus une generation en cours
            _a_recuperer(j["path"], True)
            M.apply_patches(j["path"], patches)
    finally:
        profil.desactiver(); p.fin()
    with CACHE_LOCK:
        CACHE.pop(j["path"], None)
    _liberer(j)  # ecrit dans le PSD : les images de cette generation ne servent plus
    copied = None
    if dest:
        copied = os.path.join(dest, os.path.basename(j["path"]))
        if os.path.abspath(copied) != os.path.abspath(j["path"]):
            shutil.copy2(j["path"], copied)
        _a_recuperer(j["path"], False)
    return {"ok": True, "zones": len(patches), "copie": copied}


@app.post("/api/apply")
def apply(r: ApplyReq):
    return appliquer_job(r.job, r.choices, r.dest)


# ---------- file d'attente (chapitres traites par le serveur, sans le navigateur) ----------
import file_attente as FA   # noqa: E402

ATTENTE_DIR = os.environ.get("CLEAN_ATTENTE_DIR", os.path.join(HERE, "attente"))
_FILE = None
_FILE_LOCK = threading.Lock()


def _masque_page(path, png=None):
    """Masque d'une page pour la file : celui envoye par la page s'il existe, sinon le calque "masque"
    du PSD. None si vide."""
    d = get_doc(path)
    m = _masque_png_brut(png, *d["base"].shape[:2]) if png else d["mask"]
    return m if m is not None and m.any() else None


def _generer_page(path, mask, r, sur_id):
    return creer_job(path, mask, r.get("qualite", "normal"), r.get("prompt", ""), r.get("prompt_auto", False),
                     fil=False, sur_id=sur_id)


def _annuler_job(jid, liberer=False):
    j = JOBS.get(jid)
    if j is None:
        return
    if liberer:
        if j.get("state") != "en cours":
            _liberer(j)
    else:
        j["annuler"] = True


def file_attente():
    """La file (creee et demarree a la 1re utilisation : les tests peuvent changer CLEAN_ATTENTE_DIR avant)."""
    global _FILE
    with _FILE_LOCK:
        if _FILE is None:
            _FILE = FA.FileAttente(
                ATTENTE_DIR, masque=_masque_page, generer=_generer_page, ranger=stocker_job,
                appliquer=lambda jid, dest: appliquer_job(jid, choix_par_defaut(jid), dest),
                restaurer=restaurer_job, etat_job=JOBS.get, annuler_job=_annuler_job)
            _FILE.demarrer()
        return _FILE


class FileReq(BaseModel):
    paths: list[str]
    masques: dict = {}          # chemin -> masque deja fait (PNG en data URL)
    qualite: str = "normal"
    prompt: str = ""
    prompt_auto: bool = True
    mode: str = "preparer"      # "preparer" (versions a choisir ensuite) ou "appliquer" (version 1 ecrite)
    dest: str = ""
    nom: str = ""


@app.get("/api/file")
def file_etat():
    return {"entrees": file_attente().etat()}


@app.post("/api/file")
def file_ajouter(r: FileReq):
    paths = [p for p in r.paths if p.lower().endswith(".psd") and os.path.isfile(p)]
    if not paths:
        raise HTTPException(400, "Aucun PSD à traiter")
    if r.qualite not in M.QUALITES:
        raise HTTPException(400, "Qualité inconnue")
    if r.mode not in ("preparer", "appliquer"):
        raise HTTPException(400, "Mode inconnu")
    dest = r.dest.strip().strip('"')
    if dest and not os.path.isdir(dest):
        raise HTTPException(400, f"Dossier de sortie introuvable : {dest}")
    masques = {p: base64.b64decode(u.split(",", 1)[1]) for p, u in r.masques.items() if p in paths and u}
    reglages = dict(qualite=r.qualite, prompt=r.prompt, prompt_auto=r.prompt_auto, mode=r.mode, dest=dest)
    return {"id": file_attente().ajouter(paths, reglages, masques, r.nom)}


@app.post("/api/file/{eid}/{action}")
def file_action(eid: str, action: str):
    f = file_attente()
    try:
        if action == "annuler":
            f.annuler(eid)
        elif action == "reprendre":
            f.reprendre(eid)
        else:
            raise HTTPException(404)
    except KeyError:
        raise HTTPException(404, "Chapitre introuvable")
    return {"ok": True}


@app.delete("/api/file/{eid}")
def file_retirer(eid: str):
    try:
        file_attente().retirer(eid)
    except KeyError:
        raise HTTPException(404, "Chapitre introuvable")
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"ok": True}


def purge_work():
    """Au demarrage : supprime les copies de travail qui ne servent plus (voir _oublier)."""
    if not os.path.isdir(WORK):
        return
    for d in os.listdir(WORK):
        d = os.path.join(WORK, d)
        if os.path.isdir(d):
            psd = [f for f in os.listdir(d) if f.lower().endswith(".psd")]
            _oublier(os.path.join(d, psd[0] if psd else "vide.psd"))


if __name__ == "__main__":
    purge_work()
    file_attente()   # reprend les chapitres en attente, recharge les pages preparees
    if not os.environ.get("CLEAN_NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:7861")).start()
    uvicorn.run(app, host="127.0.0.1", port=7861, log_level="warning")
