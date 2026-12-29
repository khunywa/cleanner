"""Les IA de dessin proposees dans le menu : catalogue, presence sur le PC, telechargement, chargement.

Chaque IA vit dans le cache Hugging Face habituel (rien n'est telecharge deux fois) et n'est chargee que depuis
le disque. Le telechargement tourne dans un autre processus (telechargement.py) : on peut l'annuler, et il reprend
aux fichiers deja finis."""
import json, os, re, shutil, subprocess, sys, threading, time

SDXL = "sdxl"
_SD = ("tokenizer/*", "tokenizer_2/*", "scheduler/*", "*.json", "*/config.json")

# "voit" : l'IA regarde l'image entiere ; decrire le decor en mots ne lui sert pas
CATALOGUE = {
    SDXL: dict(
        nom="SDXL Inpainting", repo="diffusers/stable-diffusion-xl-1.0-inpainting-0.1", famille="sdxl",
        resume="Celle d'origine. La mieux connue sur tes pages.",
        fichiers=(*_SD, "*.fp16.safetensors"), poids=("unet", "text_encoder", "text_encoder_2", "vae"),
        variante="fp16", go=7, compte=False),
    "rorem": dict(
        nom="RORem", repo="LetsThink/RORem", famille="sdxl",
        resume="Un SDXL entraîné pour effacer : il invente moins d'objets.",
        fichiers=(*_SD, "*.safetensors"), poids=("unet", "text_encoder", "text_encoder_2", "vae"),
        variante=None, go=7, compte=False),
    "klein": dict(
        nom="FLUX.2 klein 4B", repo="black-forest-labs/FLUX.2-klein-4B", famille="klein",
        resume="Plus récente (2026), peu d'étapes de calcul.", voit=True,
        fichiers=("model_index.json", "*/*"), poids=("transformer", "text_encoder", "vae"),
        variante=None, go=16, compte=False, classe="Flux2KleinInpaintPipeline"),
    "zimage": dict(
        nom="Z-Image Turbo", repo="Tongyi-MAI/Z-Image-Turbo", famille="zimage",
        resume="Gros téléchargement, juste pour 16 Go de mémoire vidéo.",
        fichiers=("model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"),
        poids=("transformer", "text_encoder", "vae"),
        variante=None, go=33, compte=False, essai=True, classe="ZImageInpaintPipeline"),
    "flux3": dict(
        nom="FLUX 3 Image Klein", repo="black-forest-labs/flux-3-image-klein", famille="flux3",
        resume="La plus récente (octobre 2026).", voit=True,
        fichiers=("modular_model_index.json", "config.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                  "transformer/*", "vae/*"),
        poids=("transformer", "text_encoder", "vae"),
        variante=None, go=20, compte=True, essai=True, classe="Flux3DistilledModularPipeline"),
}


# Les memes IA, avec ce que la team leur a appris (colab/entrainer_flux2.ipynb). Un petit fichier s'ajoute a l'IA de
# depart, qui ne change pas : la version entrainee n'apparait dans le menu que si ce fichier est la.
for _ia, _nom in ((SDXL, "SDXL entraînée"), ("rorem", "RORem entraînée"), ("klein", "FLUX.2 entraînée")):
    CATALOGUE[_ia + "_perso"] = dict(CATALOGUE[_ia], nom=_nom, lora=_ia + ".safetensors", partage=CATALOGUE[_ia]["nom"],
                                     resume=CATALOGUE[_ia]["nom"] + " entraînée sur tes propres pages.")


def lora(ia):
    """Fichier d'entrainement de l'IA, ou None. Leve ValueError s'il en faut un et qu'il manque."""
    n = fiche(ia).get("lora")
    if not n:
        return None
    p = os.path.join(os.environ.get("CLEAN_LORAS") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "loras"), n)
    if not os.path.isfile(p):
        raise ValueError(f"Il manque le fichier d'entraînement models/loras/{n}.")
    return p


def _presente(ia):
    try:
        lora(ia); return True
    except ValueError:
        return False


def fiche(ia):
    if ia not in CATALOGUE:
        raise ValueError(f"IA inconnue : {ia}")
    return CATALOGUE[ia]


# ---------- presence sur le PC ----------
def _complet(dossier, f):
    """Vrai si tous les poids sont la. Dans le cache, un fichier n'apparait sous son nom qu'une fois fini."""
    for d in f["poids"]:
        d = os.path.join(dossier, d)
        try:
            noms = os.listdir(d)
        except OSError:
            return False
        v = f["variante"]
        index = [n for n in noms if n.endswith(".safetensors.index.json")]
        if index and not v:
            try:
                with open(os.path.join(d, index[0]), encoding="utf-8") as fh:
                    besoin = set(json.load(fh)["weight_map"].values())
            except (OSError, ValueError, KeyError):
                return False
            if not besoin or not besoin <= set(noms):
                return False
        elif not any(n.endswith(f".{v}.safetensors" if v else ".safetensors") for n in noms):
            return False
    return True


def _cache(ia):
    from huggingface_hub import constants
    return os.path.join(constants.HF_HUB_CACHE, "models--" + fiche(ia)["repo"].replace("/", "--"))


def dossier(ia):
    """Dossier local complet de l'IA, ou None si elle n'est pas (entierement) telechargee."""
    f, r = fiche(ia), _cache(ia)
    try:
        with open(os.path.join(r, "refs", "main"), encoding="utf-8") as fh:
            sha = [fh.read().strip()]
    except OSError:
        sha = []
    try:
        autres = os.listdir(os.path.join(r, "snapshots"))
    except OSError:
        return None
    for s in dict.fromkeys(sha + autres):
        d = os.path.join(r, "snapshots", s)
        if s and _complet(d, f):
            return d
    return None


def compatible(ia):
    """Vrai si le diffusers installe sait lancer cette IA."""
    c = fiche(ia).get("classe")
    if not c:
        return True
    try:
        import diffusers
        return hasattr(diffusers, c)
    except Exception:            # paquet absent ou trop ancien pour cette classe
        return False


# ---------- telechargement ----------
_dl = {}                       # ia -> dict(etat, fait, total, message, proc)
_dl_lock = threading.Lock()


from .telechargement import taille as _taille          # noqa: E402


def telecharger(ia):
    f = fiche(ia)
    with _dl_lock:
        if any(d["etat"] == "en cours" for d in _dl.values()):
            raise ValueError("Un téléchargement est déjà en cours.")
        if dossier(ia):
            raise ValueError("Cette IA est déjà téléchargée.")
        d = _dl[ia] = dict(etat="en cours", fait=0, total=0, message="Connexion à Hugging Face…", proc=None)
    threading.Thread(target=_suivre, args=(ia, f, d), daemon=True).start()


def _suivre(ia, f, d):
    try:
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telechargement.py")
        d["proc"] = p = subprocess.Popen(
            [sys.executable, script, f["repo"], str(os.getpid()), *f["fichiers"]],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if d["etat"] == "annulé":        # annule pendant le lancement
            p.kill()
        fin = threading.Event()

        def mesurer():
            bouge = time.monotonic()
            while not fin.wait(1):
                avant = d["fait"]
                d["fait"] = max(d["fait"], min(_taille(_cache(ia)), d["total"] or 0))
                if d["fait"] != avant:
                    bouge = time.monotonic(); d["message"] = "Téléchargement…"
                elif time.monotonic() - bouge > 60:
                    d["message"] = "Ça n'avance plus : vérifie ta connexion, ou annule et relance."
        threading.Thread(target=mesurer, daemon=True).start()
        erreur = None
        for ligne in p.stdout:
            cle, _, v = ligne.strip().partition(" ")
            if cle == "total":
                d["total"] = int(v); d["message"] = "Téléchargement…"
            elif cle == "erreur":
                erreur = v
        p.wait(); fin.set()
        if d["etat"] == "annulé":
            return
        if p.returncode == 0 and dossier(ia):
            d.update(etat="fini", fait=d["total"], message="Prête")
        else:
            d.update(etat="erreur", message=erreur or "Le téléchargement s'est arrêté. Relance-le : il reprendra.")
    except Exception as e:
        d.update(etat="erreur", message=str(e))


def annuler(ia):
    d = _dl.get(ia)
    if d and d["etat"] == "en cours":
        d.update(etat="annulé", message="")
        if d["proc"]:
            d["proc"].kill()


def supprimer(ia):
    """Retire l'IA du disque (elle pourra etre retelechargee)."""
    if fiche(ia).get("lora"):
        raise ValueError(f"Elle partage ses fichiers avec {fiche(ia)['partage']} : efface plutôt celle-ci.")
    if _dl.get(ia, {}).get("etat") == "en cours":
        raise ValueError("Annule d'abord le téléchargement.")
    # par l'outil de Hugging Face : selon sa version, les gros fichiers sont dans un dossier commun a toutes les IA
    r = _cache(ia)
    if os.path.isdir(os.path.dirname(r)):
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir(os.path.dirname(r))
        revs = [v.commit_hash for d in info.repos if d.repo_id == fiche(ia)["repo"] for v in d.revisions]
        if revs:
            info.delete_revisions(*revs).execute()
    if os.path.isdir(r):                    # reste d'un telechargement interrompu
        shutil.rmtree(r)
    _dl.pop(ia, None)


# ---------- compte Hugging Face ----------
def connecte():
    from huggingface_hub import get_token
    return bool(get_token())


def connecter(cle):
    """Verifie la cle puis la range a l'endroit habituel de Hugging Face (dossier de l'utilisateur)."""
    cle = cle.strip()
    if not re.fullmatch(r"hf_[A-Za-z0-9]{10,}", cle):
        raise ValueError("Une clé Hugging Face commence par « hf_ ».")
    from huggingface_hub import HfApi, login
    try:
        HfApi().whoami(token=cle)
    except Exception as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        raise ValueError("Clé refusée par Hugging Face." if code in (401, 403)
                         else "Hugging Face est injoignable : vérifie ta connexion.") from None
    login(token=cle, add_to_git_credential=False)


def etat():
    libre = None
    try:
        from huggingface_hub import constants
        d = constants.HF_HUB_CACHE
        while not os.path.isdir(d) and os.path.dirname(d) != d:
            d = os.path.dirname(d)
        libre = shutil.disk_usage(d).free
    except OSError:
        pass
    l = []
    for k, f in CATALOGUE.items():
        if not _presente(k):
            continue
        t = _dl.get(k, {})
        l.append(dict(id=k, nom=f["nom"], resume=f["resume"], go=f["go"], compte=f["compte"], essai=f.get("essai", False), perso="lora" in f, partage=f.get("partage"),
                      page="https://huggingface.co/" + f["repo"], installee=dossier(k) is not None, compatible=compatible(k),
                      telechargement={c: t[c] for c in ("etat", "fait", "total", "message")} if t else None))
    return dict(ias=l, libre=libre, connecte=connecte())


# ---------- chargement ----------
# Les IA recentes ont deux gros morceaux : celui qui dessine et celui qui lit la phrase (8 Go). Ensemble ils ne
# tiennent pas dans 16 Go. Le lecteur est donc charge a part, le temps de lire la phrase, puis jete (lire) : celui
# qui dessine reste sur la carte d'une version a l'autre, sans aller-retour avec la RAM.
def _blocs_flux3(d):
    """(lecteur de phrase, dessin) de FLUX 3. L'IA de 9 milliards de parametres qui reecrit la demande est
    facultative : la phrase est deja complete."""
    from diffusers import ModularPipeline
    blocs = ModularPipeline.from_pretrained(d).blocks
    blocs.sub_blocks.pop("prompt_upsampler", None)
    return blocs.sub_blocks.pop("text_encoder"), blocs


def lire(ia, phrase, appareil="cuda", **options):
    """Ce que l'IA comprend de la phrase (sur le CPU). Le lecteur est charge puis aussitot jete."""
    import torch
    f, d = fiche(ia), dossier(ia)
    with torch.no_grad():
        if f["famille"] == "flux3":
            p = _blocs_flux3(d)[0].init_pipeline(d)
            p.load_components(dtype=torch.bfloat16)
            t = p.to(appareil)(prompt=phrase, output="prompt_embeds", **options)
        else:
            import diffusers
            p = getattr(diffusers, f["classe"]).from_pretrained(d, transformer=None, vae=None,
                                                                torch_dtype=torch.bfloat16).to(appareil)
            t = p.encode_prompt(prompt=phrase, device=appareil,
                                **(dict(do_classifier_free_guidance=False) if f["famille"] == "zimage" else {}))[0]
    return [x.cpu() for x in t] if isinstance(t, (list, tuple)) else t.cpu()


def charger(ia, appareil="cuda"):
    """Charge l'IA depuis le disque (SDXL se telecharge ici s'il manque, comme avant)."""
    import torch
    f, d = fiche(ia), dossier(ia)
    if d is None and ia != SDXL:
        raise ValueError(f"{f['nom']} n'est pas téléchargée : ouvre le menu des IA pour la télécharger.")
    if not compatible(ia):
        raise ValueError(f"{f['nom']} demande une version plus récente : relance installer.bat.")
    if f["famille"] == "sdxl":
        from diffusers import StableDiffusionXLInpaintPipeline, DPMSolverMultistepScheduler
        p = StableDiffusionXLInpaintPipeline.from_pretrained(
            d or f["repo"], torch_dtype=torch.float16 if appareil == "cuda" else torch.float32,
            variant=f["variante"]).to(appareil)
        p.scheduler = DPMSolverMultistepScheduler.from_config(
            p.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
        p.vae.config.force_upcast = False
    elif f["famille"] == "flux3":
        p = _blocs_flux3(d)[1].init_pipeline(d)
        p.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
        p.to(appareil)
    else:
        import diffusers
        p = getattr(diffusers, f["classe"]).from_pretrained(d, text_encoder=None, tokenizer=None,
                                                            torch_dtype=torch.bfloat16).to(appareil)
    appris = lora(ia)
    if appris:                      # fondu dans l'IA : ni plus lent, ni plus gros en memoire
        p.load_lora_weights(os.path.dirname(appris), weight_name=os.path.basename(appris))
        p.fuse_lora(); p.unload_lora_weights()
    if hasattr(p, "set_progress_bar_config"):
        p.set_progress_bar_config(disable=True)
    return p
