"""Chargement paresseux des modeles (detecteur de texte, OCR, LaMa, SDXL) et verrou du GPU.

Un seul exemplaire de chaque modele pour tout le programme : les autres modules passent par les fonctions
d'ici (pipe(), lama(), ocr(), passe_detecteur()...)."""
import gc, hashlib, os, threading, time
import numpy as np, torch
import profil
from profil import etape


RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(RACINE, "models")
DETECTOR = os.path.join(MODELS_DIR, "comictextdetector.pt.onnx")
TAGS_DIR = os.path.join(MODELS_DIR, "tags")
APPAREIL = "cuda"          # les IA de dessin tournent sur la carte graphique

GPU_LOCK = threading.Lock()
_pipe = _lama = _det = _ocr = None
_textes = {}               # phrases deja lues par les IA recentes
_pipe_ia = "sdxl"          # quelle IA de dessin est dans _pipe
DETECT_GPU = os.environ.get("CLEAN_DETECT_GPU", "1") != "0"   # CLEAN_DETECT_GPU=0 : toujours sur le CPU
_det_gpu = None   # None = pas encore charge ; False = indisponible (on reste sur le CPU)
_DET_GPU_LOCK = threading.Lock()   # un seul chargement (prechauffage et 1re detection simultanes)


class _Affine(torch.nn.Module):
    """BatchNorm figee (inference) = multiplication + addition. Remplace les BatchNorm du detecteur :
    MIOpen n'arrive pas a compiler son noyau BatchNorm sur cette carte (HIPRTC_ERROR_COMPILATION)."""
    def __init__(self, bn):
        super().__init__()
        sc = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        self.register_buffer("a", sc.view(1, -1, 1, 1))
        self.register_buffer("b", (bn.bias.detach() - bn.running_mean * sc).view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.a + self.b


def detecteur_gpu():
    """Le meme modele ONNX converti pour PyTorch, sur la carte graphique (~7x plus rapide que
    onnxruntime CPU, sorties identiques a 1e-5 pres). False si indisponible."""
    global _det_gpu
    with _DET_GPU_LOCK:
        if _det_gpu is None:
            _det_gpu = _charger_detecteur_gpu()
            if _det_gpu is not False:
                try:  # compile les noyaux MIOpen (~15 s la 1re fois) avant de rendre la main
                    with torch.no_grad():
                        _det_gpu(torch.zeros(1, 3, 1024, 1024, device="cuda"))
                    torch.cuda.synchronize()
                except Exception as e:
                    print("Detection sur GPU indisponible, CPU utilise :", e); _det_gpu = False
    return _det_gpu


def _charger_detecteur_gpu():
    if DETECT_GPU and torch.cuda.is_available():
        try:
            with etape("chargement_modeles"):
                import onnx
                from onnx2torch import convert
                net = convert(onnx.load(DETECTOR)).eval()
                for mod in list(net.modules()):
                    for nom, c in list(mod.named_children()):
                        if isinstance(c, torch.nn.modules.batchnorm._BatchNorm):
                            setattr(mod, nom, _Affine(c))
                return net.cuda()
        except Exception as e:  # paquet absent, pilote... : on garde le CPU
            print("Detection sur GPU indisponible, CPU utilise :", e)
    return False


def prechauffer_detection():
    """A lancer au demarrage de l'app (dans un fil) : charge le detecteur GPU et compile ses noyaux
    (~15 s la 1re fois), pour que la 1re detection soit deja rapide. Ne prend pas GPU_LOCK : au
    demarrage aucune generation ne tourne, et une detection lancee pendant ce temps attend juste la fin
    du chargement (_DET_GPU_LOCK) au lieu de partir sur le CPU."""
    if not DETECT_GPU:
        return
    try:
        detecteur_gpu()
    except Exception as e:
        print("Prechauffage de la detection GPU impossible :", e)


def detecteur_cpu():
    """Le detecteur sur le CPU (onnxruntime), charge a la 1re demande."""
    global _det
    if _det is None:
        with etape("chargement_modeles"):
            import onnxruntime as ort
            so = ort.SessionOptions()
            # nombres minuscules arrondis a 0 : sans ca, les aplats (noir, blanc) rendent le detecteur ~3x plus
            # lent sur le CPU, pour exactement le meme resultat
            so.add_session_config_entry("session.set_denormal_as_zero", "1")
            _det = ort.InferenceSession(DETECTOR, so, providers=["CPUExecutionProvider"])
    return _det


def gpu_utilisable():
    """Faux si le detecteur GPU a echoue (on reste alors sur le CPU)."""
    return _det_gpu is not False


def passe_detecteur(inp, gpu):
    """Une tuile 1024x1024 -> (blk, seg) en numpy, sur le GPU si possible sinon le CPU."""
    global _det_gpu
    if gpu:
        try:
            with torch.no_grad():
                o = _det_gpu(torch.from_numpy(inp).cuda())
            return o[0].float().cpu().numpy(), o[1].float().cpu().numpy()
        except Exception as e:
            print("Erreur du detecteur sur GPU, retour au CPU :", e); _det_gpu = False
    return detecteur_cpu().run(["blk", "seg"], {"images": inp})


def ocr():
    """RapidOCR, charge a la 1re demande."""
    global _ocr
    if _ocr is None:
        with etape("chargement_modeles"):
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR()
    return _ocr


def _minutes_repos():
    try:
        return max(0.0, float(os.environ.get("CLEAN_LIBERER_MIN", "5").replace(",", ".")))
    except ValueError:
        return 5.0


REPOS = _minutes_repos() * 60   # secondes sans generation avant de rendre la memoire de SDXL (0 = jamais)
_dernier_usage = time.monotonic()


def activite():
    """Note que SDXL vient de servir : le compte a rebours du dechargement repart de zero."""
    global _dernier_usage
    _dernier_usage = time.monotonic()


def ia_chargee():
    """Nom de l'IA de dessin en memoire, ou None."""
    return _pipe_ia if _pipe is not None else None


def _vider():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()     # rend vraiment la memoire de la carte aux autres logiciels


def texte(ia, phrase, garder=False):
    """Phrase lue par l'IA, prete pour le calcul. garder : rangee aussi sur le disque (phrase par defaut), pour ne
    plus jamais charger le lecteur de 8 Go. Sous GPU_LOCK."""
    from . import ias
    cle = hashlib.sha256(f"{ias.dossier(ia)}|{phrase}".encode()).hexdigest()[:24]
    if cle not in _textes:
        f = os.path.join(MODELS_DIR, "phrases", cle + ".pt")
        t = None
        if garder:
            try:
                t = torch.load(f, map_location="cpu", weights_only=True)
            except Exception:                 # absent ou abime : on relit
                pass
        if t is None:
            dessin = getattr(_pipe, "transformer", None) if ia_chargee() == ia else None
            if dessin is not None:            # laisse la place au lecteur sur la carte
                dessin.to("cpu")
            elif _pipe is not None:
                oublier_ia(_pipe_ia)
            _vider()
            try:
                t = ias.lire(ia, phrase, APPAREIL)
            finally:
                _vider()
                if dessin is not None:
                    dessin.to(APPAREIL)
            if garder:
                try:
                    os.makedirs(os.path.dirname(f), exist_ok=True)
                    torch.save(t, f + ".tmp"); os.replace(f + ".tmp", f)
                except OSError:
                    pass
        while len(_textes) >= 32:
            _textes.pop(next(iter(_textes)))
        _textes[cle] = t
    t = _textes[cle]
    return [x.to(APPAREIL) for x in t] if isinstance(t, list) else t.to(APPAREIL)


def oublier_ia(ia):
    """Decharge cette IA si c'est elle qui est en memoire (avant de l'effacer du disque). Sous GPU_LOCK."""
    global _pipe
    if ia_chargee() == ia:
        _pipe = None
        _vider()


def liberer_si_repos():
    """Decharge SDXL et le tagger du decor s'ils n'ont pas servi depuis REPOS secondes. Ils se rechargent
    seuls, a l'identique, a la generation suivante. Jamais pendant une generation (GPU_LOCK). Renvoie vrai si
    quelque chose a ete decharge."""
    global _pipe
    from . import legende
    if not REPOS or time.monotonic() - _dernier_usage < REPOS or (_pipe is None and not legende.charge()):
        return False
    if not GPU_LOCK.acquire(blocking=False):
        return False
    try:
        if time.monotonic() - _dernier_usage < REPOS:   # une generation vient de finir entre-temps
            return False
        _pipe = None
        legende.decharger()
        _vider()
    finally:
        GPU_LOCK.release()
    print("Mémoire libérée : l'IA se rechargera à la prochaine génération.")
    return True


def surveiller_repos(pas=15):
    """Boucle a lancer dans un fil par l'app."""
    while True:
        time.sleep(pas)
        try:
            liberer_si_repos()
        except Exception as e:
            print("Libération de la mémoire impossible :", e)


def pipe(ia="sdxl"):
    """L'IA de dessin demandee, seule en memoire : celle d'avant est d'abord dechargee. Sous GPU_LOCK."""
    global _pipe, _pipe_ia
    activite()
    if _pipe is not None and _pipe_ia != ia:
        _pipe = None
        _vider()
    if _pipe is None:
        with etape("chargement_modeles", sync=True):
            from . import ias
            _pipe = ias.charger(ia, APPAREIL)
            _pipe_ia = ia
    return _pipe


def lama():
    global _lama
    if _lama is None:
        with etape("chargement_modeles"):
            from simple_lama_inpainting import SimpleLama
            if not hasattr(torch.jit, "load"):       # PyTorch 2.16 l'a range ailleurs ; le modele LaMa en a besoin
                from torch.jit._serialization import load
                torch.jit.load = load
            _lama = SimpleLama(device=torch.device("cpu"))  # LaMa bloque sur ROCm, rapide sur CPU
    return _lama
