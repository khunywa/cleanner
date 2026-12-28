"""App web locale de nettoyage de texte. Lancer avec lancer_app.bat puis ouvrir http://127.0.0.1:7860"""
import base64, io, json, os, re, shutil, subprocess, threading, time, uuid, webbrowser
import numpy as np
import cv2
from PIL import Image, ImageOps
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


# ---------- choix de l'IA de dessin ----------
@app.get("/api/ias")
def ias_etat():
    return M.ias.etat()


class CleReq(BaseModel):
    cle: str


@app.post("/api/ias/cle")
def ias_cle(r: CleReq):
    try:
        M.ias.connecter(r.cle)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/ias/{ia}/{action}")
def ias_action(ia: str, action: str):
    if ia not in M.ias.CATALOGUE:
        raise HTTPException(404, "IA inconnue")
    try:
        if action == "telecharger":
            M.ias.telecharger(ia)
        elif action == "annuler":
            M.ias.annuler(ia)
        elif action == "supprimer":
            if not M.GPU_LOCK.acquire(blocking=False):
                raise ValueError("Attends la fin de la génération en cours.")
            try:
                M.oublier_ia(ia)
                M.ias.supprimer(ia)
            finally:
                M.GPU_LOCK.release()
        else:
            raise HTTPException(404, "Action inconnue")
    except (ValueError, OSError) as e:
        raise HTTPException(409, str(e))
    return M.ias.etat()


def _verifier_ia(ia):
    """Refuse tout de suite une IA inconnue ou pas encore telechargee (SDXL se telecharge seul, comme avant)."""
    if ia not in M.ias.CATALOGUE:
        raise HTTPException(400, "IA inconnue")
    if ia != M.ias.SDXL and M.ias.dossier(ia) is None:
        raise HTTPException(409, f"{M.ias.fiche(ia)['nom']} n'est pas téléchargée : clique sur « Changer d'IA ».")


@app.get("/api/info")
def info():
    return {"tout_sdxl": True, "qualites": M.QUALITES, "gpu": M.torch.cuda.get_device_name(0) if M.torch.cuda.is_available() else None}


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
    noms, tags = M.calques(r.path)
    return {"w": W, "h": H, "mask": mask, "v": d["mtime"], "calques": noms, "tags": _tags_json(tags)}


def _tags_json(tags):
    return [{"nom": n, "x": x, "y": y, "w": im.width, "h": im.height, "png": _png_url(im)} for n, im, x, y in tags]


def _png_url(im):
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


# ---------- mes tags : images de la team, toujours a portee de main ----------
MES_TAGS = os.path.join(HERE, "tags_equipe")
TAG_EXT = (".png", ".jpg", ".jpeg", ".webp")


@app.get("/api/mes_tags")
def mes_tags():
    if not os.path.isdir(MES_TAGS):
        return []
    fs = [f for f in os.listdir(MES_TAGS) if f.lower().endswith(TAG_EXT)]
    return [{"nom": os.path.splitext(f)[0], "fichier": f} for f in sorted(fs, key=str.lower)]


@app.get("/api/mes_tags/{fichier}")
def mon_tag(fichier: str):
    if fichier not in [t["fichier"] for t in mes_tags()]:   # jamais un chemin hors du dossier
        raise HTTPException(404, "Tag introuvable")
    return FileResponse(os.path.join(MES_TAGS, fichier), headers={"Cache-Control": "no-cache"})


@app.put("/api/mes_tags")
async def ajouter_tag(nom: str, request: Request):
    """Range une image dans tags_equipe/ ; un nom deja pris recoit un numero (rien n'est ecrase)."""
    corps = await request.body()
    try:
        im = Image.open(io.BytesIO(corps)); im.load()
        ext = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[im.format]
    except Exception:
        raise HTTPException(400, "Seules les images PNG, JPEG et WebP sont acceptées")
    base = re.sub(r'[\x00-\x1f<>:"/\\|?*]', " ", os.path.splitext(nom)[0]).strip(" .")[:60] or "tag"
    os.makedirs(MES_TAGS, exist_ok=True)
    pris = {t["nom"].lower() for t in mes_tags()}; n, i = base, 2
    while n.lower() in pris:
        n, i = f"{base} ({i})", i + 1
    with open(os.path.join(MES_TAGS, n + ext), "wb") as f:
        f.write(corps)
    return {"nom": n, "fichier": n + ext}


class TagEquipe(BaseModel):
    nom: str
    png: str               # image (data URL)
    x: int
    y: int
    w: int                 # taille voulue sur la page
    h: int
    angle: float = 0       # degres, sens des aiguilles d'une montre, autour du centre


class TagsReq(BaseModel):
    path: str
    tags: list[TagEquipe]
    dest: str = ""


@app.post("/api/tags")
def ecrire_tags(r: TagsReq):
    """Ecrit les tags d'equipe poses sur la page, chacun dans son calque (remplace ceux deja dans le PSD)."""
    if not os.path.isfile(r.path):
        raise HTTPException(404, "Fichier introuvable")
    W, H = get_doc(r.path)["base"].shape[1::-1]
    tags = []
    for t in r.tags:
        if not (1 <= t.w <= 4 * W and 1 <= t.h <= 4 * max(W, H)):
            raise HTTPException(400, f"Taille du tag « {t.nom} » impossible")
        a = np.radians(t.angle)
        if not np.isfinite(a):
            raise HTTPException(400, f"Angle du tag « {t.nom} » impossible")
        cx, cy, c, s = t.x + t.w / 2, t.y + t.h / 2, abs(np.cos(a)), abs(np.sin(a))
        dx, dy = (t.w * c + t.h * s) / 2, (t.w * s + t.h * c) / 2       # demi-taille une fois tourne
        if cx - dx >= W or cy - dy >= H or cx + dx <= 0 or cy + dy <= 0:
            continue                                   # entierement hors de la page
        try:
            im = Image.open(io.BytesIO(base64.b64decode(t.png.split(",", 1)[1]))).convert("RGBA")
        except Exception:
            raise HTTPException(400, f"Image du tag « {t.nom} » illisible")
        if im.size != (t.w, t.h):
            im = im.resize((t.w, t.h), Image.LANCZOS)
        x, y = t.x, t.y
        if t.angle % 360:                                  # RGBa : pas de lisere sombre au bord
            if t.angle % 90:                               # marge vide : bords lisses, pas en escalier
                im = ImageOps.expand(im, 2, (0, 0, 0, 0))
            im = im.convert("RGBa").rotate(-t.angle, Image.BICUBIC, expand=True).convert("RGBA")
            x, y = round(cx - im.width / 2), round(cy - im.height / 2)
        tags.append((re.sub(r"[\x00-\x1f]", " ", t.nom).strip()[:60] or "tag", im, x, y))
    dest = _dossier_sortie(r.dest)
    with FILE_LOCK:
        _a_recuperer(r.path, True)
        M.ecrire_tags(r.path, tags)
    with CACHE_LOCK:
        CACHE.pop(r.path, None)
    return {"ok": True, "tags": len(tags), "copie": _copier_sortie(r.path, dest)}


def _dossier_sortie(dest):
    dest = dest.strip().strip('"')
    if dest and not os.path.isdir(dest):
        raise HTTPException(400, f"Dossier de sortie introuvable : {dest}")
    return dest


def _copier_sortie(path, dest):
    if not dest:
        return None
    copie = os.path.join(dest, os.path.basename(path))
    if os.path.abspath(copie) != os.path.abspath(path):
        shutil.copy2(path, copie)
    _a_recuperer(path, False)
    return copie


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
    coreen: bool = False   # effacer aussi les dialogues coreens (japonais, chinois)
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
    return (os.path.abspath(r.path), os.path.getmtime(r.path), r.texte, r.sfx, r.coreen, r.tags, r.bulles, h.hexdigest())


class LettresReq(BaseModel):
    path: str
    x: int                 # position de la zone entouree dans la page
    y: int
    zone: str              # PNG (data URL) de la zone entouree : opaque = dedans


# ---------- emplacements des tags de sites (Asura...) : un tag de la team s'y pose par defaut ----------
PLACES = OrderedDict()           # empreinte de l'image d'origine -> emplacements
PLACES_MAX = 256


def _empreinte(img):
    import hashlib
    return img.shape, hashlib.blake2b(img.tobytes(), digest_size=16).digest()


def _retenir_places(cle, tg):
    _, _, st, _ = M.cv2.connectedComponentsWithStats(tg)
    PLACES[cle] = [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for x, y, w, h, _ in st[1:]]
    while len(PLACES) > PLACES_MAX:
        PLACES.popitem(last=False)
    return PLACES[cle]


class PageReq(BaseModel):
    path: str


@app.post("/api/places_tags")
def places_tags(r: PageReq):
    """Ou etaient les tags de sites, meme une fois nettoyes : le calque d'origine du PSD les a toujours."""
    if not os.path.isfile(r.path):
        raise HTTPException(404, "Fichier introuvable")
    with FILE_LOCK:
        img = M.origine(r.path)
    cle = _empreinte(img)
    with DETECT_LOCK:
        if cle in PLACES:
            return PLACES[cle]
        tg, n = M.detect_tags(img)
        if not n:                # pas un modele connu : par la couleur du cartouche, plus long
            tg, _ = M.tags_par_couleur(img, M.detect_text(img))
        return _retenir_places(cle, tg)


@app.post("/api/page_tags")
def page_tags(r: PageReq):
    """Pour poser un tag sur tout un chapitre sans ouvrir chaque page : taille, tags d'equipe deja la, et
    emplacements des tags de sites (modeles connus, ou detection deja faite : la recherche complete par
    couleur prendrait plusieurs secondes par page)."""
    if not os.path.isfile(r.path):
        raise HTTPException(404, "Fichier introuvable")
    with FILE_LOCK:
        img = M.origine(r.path); tags = M.calques(r.path)[1]
    cle = _empreinte(img)
    places = PLACES.get(cle)   # sans DETECT_LOCK : une detection de texte en cours ne doit pas bloquer tout le chapitre
    if places is None:
        tg, n = M.detect_tags(img)
        places = _retenir_places(cle, tg) if n else []
    return {"w": img.shape[1], "h": img.shape[0], "tags": _tags_json(tags), "places": places}


@app.post("/api/lettres")
def lettres(r: LettresReq):
    """Dans une zone entouree a la main, ne garde que les lettres, avec leur contour et leur lueur."""
    if not os.path.isfile(r.path):
        raise HTTPException(404, "Fichier introuvable")
    base = get_doc(r.path)["base"]; H, W = base.shape[:2]
    try:
        z = np.array(Image.open(io.BytesIO(base64.b64decode(r.zone.split(",", 1)[1]))).convert("RGBA"))[..., 3]
    except Exception:
        raise HTTPException(400, "Zone illisible")
    h, w = z.shape
    if r.x < 0 or r.y < 0 or r.x + w > W or r.y + h > H:
        raise HTTPException(400, "Zone hors de la page")
    page = np.zeros((H, W), np.uint8); page[r.y:r.y + h, r.x:r.x + w] = z
    m, rates = M.affiner(base, page)
    return {"mask": mask_png(m[r.y:r.y + h, r.x:r.x + w]), "rates": rates}


@app.post("/api/detect")
def detect(r: DetectReq):
    if not os.path.isfile(r.path):
        raise HTTPException(404, "Fichier introuvable")
    cle = _cle_detection(r)
    with DETECT_LOCK:  # si la meme page est deja en cours de detection, on attend son resultat ici
        if cle in DETECT_CACHE:
            DETECT_CACHE.move_to_end(cle)
            return DETECT_CACHE[cle] | {"cache": True}
        p = profil.Profil("detection", r.path, sfx=r.sfx, coreen=r.coreen, tags=r.tags, texte=r.texte, bulles=r.bulles); profil.activer(p)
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
    t = None
    if r.texte or r.sfx or r.bulles or r.tags:   # "bulles blanches" suffit a lancer la detection du texte
        t = M.detect_text(base, sfx=r.sfx, coreen=r.coreen)
    if r.tags and not r.bulles and t is not None:
        # tags qu'aucun modele d'image ne reconnait : le texte du site, et tout le cartouche colore autour
        tc, nc = M.tags_par_couleur(base, t, deja=tg)
        tg = np.maximum(tg, tc); nt += nc
        _retenir_places(_empreinte(base), tg)
    if r.texte or r.sfx or r.bulles:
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
    prompt_auto: bool = False   # champ Decor vide : decrire le decor de chaque zone (Florence-2)
    systeme_ia: bool = True
    tout_sdxl: bool = False
    ia: str = "sdxl"


class Annule(Exception):
    pass


def _preparer(base, z, zi, auto, j):
    """Fil processeur : LaMa pre-remplit la zone, puis (si demande) Florence-2 decrit son decor."""
    prep = M.prepare_zone(base, z, zi)
    leg = None
    if auto and not j.get("annuler"):
        try:
            leg = M.legende_zone(prep[3], prep[1])
        except Exception as e:   # modele non telechargeable (hors ligne...) : on garde le prompt par defaut
            j["avert"] = f"Description automatique du décor indisponible ({e})"
    return prep, leg


def run_job(jid, path, mask, qualite, prompt, prompt_auto=False, systeme_ia=True, tout_sdxl=False, ia="sdxl"):
    j = JOBS[jid]
    j["reglages"] = dict(qualite=qualite, prompt=prompt, prompt_auto=prompt_auto, systeme_ia=systeme_ia, ia=ia)
    p = profil.Profil("generation", path, qualite=qualite); profil.activer(p)
    cpu = None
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
            if tout_sdxl:
                art, bulles = mask, None
            else:
                art, etat = M.classer_bulles(base, mask, systeme_ia=systeme_ia)
                bulles = M.finir_bulles(base, etat)
                del etat
            if bulles:
                j["bulles"] = bulles
                j["nbulles"] = bulles["count"]
            zs = M.zones(art)
            if not zs and not bulles:
                raise ValueError("Le masque est vide : peins d'abord sur les textes à effacer.")
            if zs:
                j["message"] = "Chargement de l'IA…"
                M.pipe(ia); M.lama()
            n = M.QUALITES[qualite]["variantes"]
            seeds = list(range(1, n + 1))
            j["total"] = len(zs) * n * M.steps_per_variant(qualite, ia)
            t0 = time.time()

            def tick():
                if j.get("annuler"):
                    raise Annule()
                j["done"] += 1
                el = time.time() - t0
                j["eta"] = el / j["done"] * (j["total"] - j["done"])

            # le processeur prepare (LaMa, description du decor) les zones suivantes pendant que le GPU genere
            # la zone en cours
            auto = prompt_auto and not prompt.strip() and not M.ias.fiche(ia).get("voit")
            from concurrent.futures import ThreadPoolExecutor
            cpu = ThreadPoolExecutor(1)
            preps = [cpu.submit(profil.lance(_preparer, p), base, z, zi, auto, j) for zi, z in enumerate(zs)]
            for zi, z in enumerate(zs):
                j["message"] = f"Zone {zi + 1}/{len(zs)}"
                with profil.etape("attente_cpu", zone=zi):
                    prep, leg = preps[zi].result()
                crop, alpha, res = M.generate_zone(base, z, seeds, qualite, leg[0] if leg else prompt,
                                                   on_step=tick, prep=prep, zi=zi, ia=ia)
                j["data"].append(dict(x=z[0], y=z[1], side=z[2], crop=crop, alpha=alpha, res=res))
                j["zones"].append(dict(x=z[0], y=z[1], side=z[2], seeds=seeds, decor=leg[1] if leg else None,
                                       prompt=leg[0] if leg else prompt, ias=[ia] * len(seeds)))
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


def creer_job(path, mask, qualite, prompt="", prompt_auto=False, fil=True, sur_id=None, systeme_ia=True, tout_sdxl=False, ia="sdxl"):
    """Enregistre une generation et la lance (dans un fil, ou ici meme si fil=False). Renvoie son id.
    sur_id(jid) est appele des que l'id existe (avant la generation, utile si fil=False)."""
    if qualite not in M.QUALITES and qualite != "bulles":
        raise HTTPException(400, "Qualité inconnue")
    jid = uuid.uuid4().hex[:10]
    # une nouvelle generation de la page remplace les precedentes (terminees) : leurs images ne sont plus
    # accessibles depuis l'interface, on les libere. Une generation encore en cours n'est jamais touchee.
    for k, old in list(JOBS.items()):
        if (old.get("path") == path and old.get("state") != "en cours"
                and old.get("regen", {}).get("state") != "en cours"):
            _liberer(old)
    JOBS[jid] = dict(state="en cours", message="En attente du GPU…", done=0, total=1, eta=None,
                     zones=[], data=[], path=path, bulles=None, nbulles=0)
    args = (jid, path, mask, qualite, prompt, prompt_auto, systeme_ia, tout_sdxl, ia)
    if sur_id:
        sur_id(jid)
    if fil:
        threading.Thread(target=run_job, args=args, daemon=True).start()
    else:
        run_job(*args)
    return jid


@app.post("/api/generate")
def generate(r: GenReq):
    if r.qualite not in M.QUALITES and r.qualite != "bulles":
        raise HTTPException(400, "Qualité inconnue")
    if r.qualite != "bulles":
        _verifier_ia(r.ia)
    H, W = get_doc(r.path)["base"].shape[:2]
    return {"job": creer_job(r.path, masque_de_png(r.mask, H, W), r.qualite, r.prompt, r.prompt_auto,
                             systeme_ia=r.systeme_ia, tout_sdxl=r.tout_sdxl, ia=r.ia)}


# ---------- resultats stockes sur disque ----------
# Une generation lancee par la file d'attente est rangee sur disque des qu'elle est finie (une page = plusieurs
# centaines de Mo de variantes en memoire) : j["data"][zi] et j["bulles"] ne gardent alors que la position et le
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
    b = j["bulles"]
    if b and "fichier" not in b:
        f = os.path.join(dossier, "bulles.npz")
        np.savez_compressed(f, rgb=b["rgb"], alpha=b["alpha"])
        b = dict(x=b["x"], y=b["y"], w=b["alpha"].shape[1], h=b["alpha"].shape[0], count=b["count"], fichier=f)
    j["data"], j["bulles"], j["dossier"] = data, b, dossier
    meta = {k: j[k] for k in ("state", "message", "done", "total", "zones", "nbulles", "path", "data", "bulles")}
    meta["forcees"] = j.get("forcees", [])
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


def _bulles(j):
    b = j["bulles"]
    if not b or "fichier" not in b:
        return b
    with np.load(b["fichier"]) as d:
        return dict(b, rgb=d["rgb"], alpha=d["alpha"])


def _boite_bulles(b):
    if "fichier" in b:
        return dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"])
    return dict(x=b["x"], y=b["y"], w=b["alpha"].shape[1], h=b["alpha"].shape[0])


def _regions(j):
    """Regroupe les lettres et lignes proches en nettoyages indépendants."""
    if "_regions" not in j:
        b = _bulles(j)
        if not b:
            return None, []
        a = (b["alpha"] > 0.02).astype(np.uint8)
        dil = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
        regions = []
        for x, y, w, h, area in stats[1:]:
            regions.append(dict(x=int(x), y=int(y), w=int(w), h=int(h)))
        j["_regions"] = labels, regions
    return j["_regions"]


def _region(j, i, b=None):
    labels, regions = _regions(j)
    if labels is None or not 0 <= i < len(regions):
        raise HTTPException(404, "Nettoyage introuvable")
    b = b or _bulles(j); r = regions[i]
    x, y, w, h = (r[k] for k in ("x", "y", "w", "h"))
    a = b["alpha"][y:y+h, x:x+w] * (labels[y:y+h, x:x+w] == i+1)
    return b["x"]+x, b["y"]+y, b["rgb"][y:y+h, x:x+w], a


def _liste_regions(j):
    _, rs = _regions(j)
    if not rs:
        return []
    b = _boite_bulles(j["bulles"])
    return [dict(r, x=r["x"]+b["x"], y=r["y"]+b["y"], ia=i in j.get("forcees", []))
            for i, r in enumerate(rs)]


def _patch_bulles(j, choices):
    """Respecte les choix individuels, avec compatibilité pour le choix global."""
    if not j.get("bulles"):
        return []
    if not any(str(k).startswith("b:") for k in choices):
        if not int(choices.get("bulles", 0)):
            return []
        b = _bulles(j)
        if not j.get("forcees"):
            return [(b["x"], b["y"], b["rgb"], b["alpha"])]
    out = []; b = _bulles(j)
    for i, _ in enumerate(_liste_regions(j)):
        if i not in j.get("forcees", []) and int(choices.get(f"b:{i}", choices.get("bulles", 1))):
            out.append(_region(j, i, b))
    return out


def _liberer(j):
    """Libere les images d'une generation (garde l'etat et les mesures)."""
    j["data"] = []; j["bulles"] = None; j["libere"] = True
    j.pop("_regions", None)
    if j.get("dossier"):
        shutil.rmtree(j.pop("dossier"), ignore_errors=True)


@app.get("/api/job/{jid}")
def job(jid: str):
    j = JOBS.get(jid) or {}
    if not j:
        raise HTTPException(404)
    out = {k: j[k] for k in ("state", "message", "done", "total", "eta", "zones", "nbulles")}
    for k in ("perf", "avert", "regen"):
        if j.get(k):
            out[k] = j[k]
    if j["bulles"]:
        out["bulles_box"] = _boite_bulles(j["bulles"])
        if j["state"] == "fini" and not j.get("libere"):
            out["regions"] = _liste_regions(j)
    return out


@app.get("/api/job/{jid}/bulles.png")
def job_bulles(jid: str):
    j = JOBS.get(jid)
    if not j or not j.get("bulles"):
        raise HTTPException(404, "Résultat introuvable (déjà appliqué ou remplacé)")
    b = _bulles(j)
    rgba = np.dstack([np.clip(b["rgb"], 0, 255).astype(np.uint8), (b["alpha"] * 255).astype(np.uint8)])
    buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/job/{jid}/region/{ri}/{version}.jpg")
def region_image(jid: str, ri: int, version: int):
    j = JOBS.get(jid)
    if not j or not j.get("bulles"):
        raise HTTPException(404)
    x, y, rgb, a = _region(j, ri)
    base = get_doc(j["path"])["base"][y:y+a.shape[0], x:x+a.shape[1]]
    return jpeg(M.apercu(rgb, base, a) if version else base)


@app.get("/api/job/{jid}/bulles_selection.png")
def bulles_selection(jid: str, exclure: str = ""):
    j = JOBS.get(jid)
    if not j or not j.get("bulles"):
        raise HTTPException(404)
    try:
        excluded = {int(i) for i in exclure.split(",") if i}
    except ValueError:
        raise HTTPException(400)
    b = _bulles(j)
    alpha = b["alpha"].copy()
    labels, _ = _regions(j)
    for i in excluded | set(j.get("forcees", [])):
        alpha[labels == i+1] = 0
    rgba = np.dstack([np.clip(b["rgb"], 0, 255).astype(np.uint8), np.uint8(alpha * 255)])
    buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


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
    type: str  # zone ou region
    index: int
    ia: str = ""  # vide = celle de la generation


def _regenerer(jid, type_, index, ia="sdxl"):
    j = JOBS[jid]
    r = j["regen"]
    try:
        base = get_doc(j["path"])["base"]
        prompt = j.get("reglages", {}).get("prompt", "")
        if type_ == "zone":
            info = j["zones"][index]
            prompt = info.get("prompt", prompt)
            old = _zone(j, index)
            x, y, side = old["x"], old["y"], old["side"]
            cm = (old["alpha"] > 0.02).astype(np.uint8) * 255
            zs = [(x, y, side, cm)]
        else:
            x, y, rgb, a = _region(j, index)
            mask = np.zeros(base.shape[:2], np.uint8)
            h, w = a.shape
            mask[y:y+h, x:x+w] = (a > 0.15).astype(np.uint8) * 255
            zs = M.zones(mask)
        if not zs:
            raise ValueError("Aucun masque à régénérer")
        result = []
        with M.GPU_LOCK:
            for z in zs:
                seeds = list(range(1, 7))
                if type_ == "zone":
                    start = max(_graines(j, index), default=0) + 1
                    seeds = list(range(start, start + 6))
                r["message"] = f"Zone {len(result)+1}/{len(zs)}" if M.ia_chargee() == ia else "Chargement de l'IA…"
                crop, alpha, versions = M.generate_zone(base, z, seeds, "max", prompt,
                    on_step=lambda: r.update(done=r["done"] + 1), ia=ia)
                result.append((z, crop, alpha, versions))
        # Publier les variantes seulement quand toutes sont disponibles.
        with REGEN_LOCK:
            if type_ == "zone":
                _, crop, alpha, versions = result[0]
                old.update(res={**old["res"], **versions})
                old.pop("fichier", None)  # réécrire aussi les nouvelles variantes si le résultat était sur disque
                j["data"][index] = old
                info["ias"] = (info.get("ias") or ["sdxl"] * len(info["seeds"])) + [ia] * len(versions)
                info["seeds"] = list(old["res"])
            else:
                for z, crop, alpha, versions in result:
                    x, y, side = z[:3]
                    j["data"].append(dict(x=x, y=y, side=side, crop=crop, alpha=alpha, res=versions))
                    j["zones"].append(dict(x=x, y=y, side=side, seeds=list(versions), decor=None, prompt=prompt,
                                           ias=[ia] * len(versions)))
                j.setdefault("forcees", []).append(index)
            if j.get("dossier"):
                stocker_job(jid, j["dossier"])
            r.update(state="fini", message="Six variantes générées par zone")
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
        if req.type == "zone":
            n = len(j["zones"])
        elif req.type == "region":
            n = len(_liste_regions(j))
        else:
            raise HTTPException(400, "Type inconnu")
        if not 0 <= req.index < n or (req.type == "region" and req.index in j.get("forcees", [])):
            raise HTTPException(404, "Zone introuvable")
        ia = req.ia or j.get("reglages", {}).get("ia", "sdxl")
        _verifier_ia(ia)
        j["regen"] = dict(state="en cours", done=0, message="En attente du GPU…")
        threading.Thread(target=_regenerer, args=(jid, req.type, req.index, ia), daemon=True).start()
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
    """Version 1 de chaque zone, bulles comprises : ce que la file d'attente applique sans intervention."""
    j = JOBS[jid]
    ch = {str(zi): z["seeds"][0] for zi, z in enumerate(j["zones"]) if z["seeds"]}
    if j["bulles"]:
        ch["bulles"] = 1
    return ch


def appliquer_job(jid, choices, dest=""):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404)
    if j.get("libere"):
        raise HTTPException(410, "Cette génération a déjà été appliquée ou remplacée")
    if j.get("state") != "fini" or j.get("regen", {}).get("state") == "en cours":
        raise HTTPException(409, "La génération n'est pas terminée")
    patches = []
    bp = _patch_bulles(j, choices)
    avec_bulles = bool(bp)
    patches.extend(bp)
    for zi in range(len(j["data"])):
        s = int(choices.get(str(zi), 0))
        if s:
            z = _zone(j, zi, [s])
            patches.append((z["x"], z["y"], z["res"][s], z["alpha"]))
    if not patches:
        raise HTTPException(400, "Rien à appliquer")
    dest = _dossier_sortie(dest)
    p = profil.Profil("ecriture", j["path"]); profil.activer(p)
    try:
        with FILE_LOCK:  # l'ecriture n'a pas besoin du GPU : elle n'attend plus une generation en cours
            _a_recuperer(j["path"], True)
            M.apply_patches(j["path"], patches)
    finally:
        profil.desactiver(); p.fin()
    with CACHE_LOCK:
        CACHE.pop(j["path"], None)
    nbulles = j["nbulles"]
    _liberer(j)  # ecrit dans le PSD : les images de cette generation ne servent plus
    copied = _copier_sortie(j["path"], dest)
    nz = len(patches) - len(bp)
    return {"ok": True, "zones": nz, "bulles": nbulles if avec_bulles else 0, "copie": copied}


@app.post("/api/apply")
def apply(r: ApplyReq):
    return appliquer_job(r.job, r.choices, r.dest)


# ---------- file d'attente (chapitres traites par le serveur, sans le navigateur) ----------
import file_attente as FA   # noqa: E402

ATTENTE_DIR = os.environ.get("CLEAN_ATTENTE_DIR", os.path.join(HERE, "attente"))
_FILE = None
_FILE_LOCK = threading.Lock()


def _masque_page(path, opts, png=None):
    """Masque d'une page pour la file : celui envoye par la page s'il existe, sinon la detection automatique
    (options de la file) + le calque "masque" du PSD. None si vide."""
    d = get_doc(path)
    H, W = d["base"].shape[:2]
    if png:
        m = _masque_png_brut(png, H, W)
    else:
        champs = {k: bool(v) for k, v in (opts or {}).items() if k in ("texte", "sfx", "coreen", "tags", "bulles")}
        r = detect(DetectReq(path=path, **champs))
        m = masque_de_png(r["mask"], H, W) if r["mask"] else np.zeros((H, W), np.uint8)
        if d["mask"] is not None:
            m = np.maximum(m, d["mask"])
    return m if m.any() else None


def _generer_page(path, mask, r, sur_id):
    return creer_job(path, mask, r.get("qualite", "normal"), r.get("prompt", ""), r.get("prompt_auto", False),
                     fil=False, sur_id=sur_id, systeme_ia=r.get("systeme_ia", True), tout_sdxl=r.get("tout_sdxl", False),
                     ia=r.get("ia", "sdxl"))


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
                ATTENTE_DIR, detecter=_masque_page, generer=_generer_page, ranger=stocker_job,
                appliquer=lambda jid, dest: appliquer_job(jid, choix_par_defaut(jid), dest),
                restaurer=restaurer_job, etat_job=JOBS.get, annuler_job=_annuler_job)
            _FILE.demarrer()
        return _FILE


class FileReq(BaseModel):
    paths: list[str]
    masques: dict = {}          # chemin -> masque deja fait (PNG en data URL)
    opts: dict = {}             # options de detection (texte, sfx, coreen, tags, bulles) pour les autres pages
    qualite: str = "normal"
    prompt: str = ""
    prompt_auto: bool = True
    systeme_ia: bool = True
    tout_sdxl: bool = False
    ia: str = "sdxl"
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
    if r.qualite not in M.QUALITES and r.qualite != "bulles":
        raise HTTPException(400, "Qualité inconnue")
    if r.qualite != "bulles":
        _verifier_ia(r.ia)
    if r.mode not in ("preparer", "appliquer"):
        raise HTTPException(400, "Mode inconnu")
    dest = r.dest.strip().strip('"')
    if dest and not os.path.isdir(dest):
        raise HTTPException(400, f"Dossier de sortie introuvable : {dest}")
    masques = {p: base64.b64decode(u.split(",", 1)[1]) for p, u in r.masques.items() if p in paths and u}
    reglages = dict(opts=r.opts, qualite=r.qualite, prompt=r.prompt, prompt_auto=r.prompt_auto,
                    systeme_ia=r.systeme_ia, tout_sdxl=r.tout_sdxl, mode=r.mode, dest=dest, ia=r.ia)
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


def _navigateur():
    """Chrome, Edge ou Brave installe sous Windows (celui par defaut d'abord), sinon None."""
    try:
        import winreg
    except ImportError:
        return None
    def lire(racine, cle, nom=None):
        try:
            with winreg.OpenKey(racine, cle) as k:
                return winreg.QueryValueEx(k, nom)[0]
        except OSError:
            return ""
    defaut = lire(winreg.HKEY_CURRENT_USER,
                  r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice", "ProgId").lower()
    choix = [("chrome", "chrome.exe"), ("msedge", "msedge.exe"), ("brave", "brave.exe")]
    for _, exe in sorted(choix, key=lambda c: not defaut.startswith(c[0])):
        for racine in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            p = lire(racine, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths" + "\\" + exe).strip('"')
            if p and os.path.isfile(p):
                return p
    return None


def ouvrir_fenetre(url):
    """Ouvre l'app dans sa propre fenetre, sans onglets : la, le navigateur laisse Ctrl+T a l'app.
    CLEAN_ONGLET=1 : un onglet normal, comme avant."""
    exe = None if os.environ.get("CLEAN_ONGLET") else _navigateur()
    if exe:
        try:
            subprocess.Popen([exe, "--app=" + url])
            return
        except OSError:
            pass
    webbrowser.open(url)


if __name__ == "__main__":
    purge_work()
    file_attente()   # reprend les chapitres en attente, recharge les pages preparees
    threading.Thread(target=M.prechauffer_detection, daemon=True).start()
    threading.Thread(target=M.surveiller_repos, daemon=True).start()   # rend la memoire de SDXL apres 5 min sans generation
    if not os.environ.get("CLEAN_NO_BROWSER"):
        threading.Timer(1.5, lambda: ouvrir_fenetre("http://127.0.0.1:7860")).start()
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
