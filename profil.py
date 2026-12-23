"""Profiler du pipeline de nettoyage : temps par etape (page et zone), compteurs, RAM / VRAM.

Utilisation dans le moteur :
    with profil.etape("lama", zone=3):
        ...
    profil.compte("zones_sdxl")

Le profil actif est attache au thread courant (profil.activer(p)). Hors profil, tout est un no-op,
donc le moteur fonctionne a l'identique quand personne ne mesure.
"""
import json, os, threading, time
from collections import defaultdict
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
PERF_DIR = os.path.join(HERE, "perf")
_local = threading.local()
HISTORIQUE = []          # derniers profils termines (pour l'interface)
_hist_lock = threading.Lock()

# ordre d'affichage et libelles des etapes
ETAPES = [
    ("chargement_modeles", "Chargement des modèles"), ("lecture_psd", "Lecture PSD"), ("detection", "Détection (réseau)"), ("ocr", "OCR"),
    ("tags", "Tags"), ("masques", "Construction des masques"), ("classification", "Classification des zones"),
    ("lama", "LaMa"), ("crops", "Préparation des crops"), ("legende", "Description du décor"), ("attente_cpu", "Attente de la préparation CPU"), ("sdxl_preparation", "SDXL : préparation / latents"),
    ("sdxl", "SDXL : débruitage"), ("vae_decode", "VAE decode"), ("fusion", "Fusion avec l'image"),
    ("ecriture_psd", "Écriture PSD"),
]


def _mem():
    out = {}
    try:
        import psutil
        out["ram_mo"] = round(psutil.Process().memory_info().rss / 2**20)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out["vram_allouee_mo"] = round(torch.cuda.memory_allocated() / 2**20)
            out["vram_reservee_mo"] = round(torch.cuda.memory_reserved() / 2**20)
            out["vram_pic_mo"] = round(torch.cuda.max_memory_allocated() / 2**20)
            out["vram_utilisee_carte_mo"] = round((total - free) / 2**20)
            out["vram_totale_mo"] = round(total / 2**20)
    except Exception:
        pass
    return out


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


class Profil:
    def __init__(self, type_, page="", **info):
        self.type = type_
        self.page = os.path.basename(page) if page else ""
        self.info = info
        self.debut = time.time()
        self._t0 = time.perf_counter()
        self.temps = defaultdict(float)      # etape -> secondes (somme)
        self.appels = defaultdict(int)       # etape -> nombre d'appels
        self.zones = defaultdict(lambda: defaultdict(float))  # zone -> etape -> secondes
        self.compteurs = defaultdict(int)
        self.variantes = []                  # duree de chaque variante SDXL complete
        self.mem_debut = _mem()
        self.mem_pic = dict(self.mem_debut)
        self.total = None
        self._lock = threading.Lock()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def ajoute(self, nom, dt, zone=None):
        with self._lock:
            self.temps[nom] += dt
            self.appels[nom] += 1
            if zone is not None:
                self.zones[zone][nom] += dt

    def compte(self, nom, n=1):
        with self._lock:
            self.compteurs[nom] += n

    def memoire(self):
        m = _mem()
        with self._lock:
            for k, v in m.items():
                if k not in self.mem_pic or v > self.mem_pic[k]:
                    self.mem_pic[k] = v

    def fin(self):
        if self.total is None:
            self.total = time.perf_counter() - self._t0
            self.memoire()
            d = self.resume()
            with _hist_lock:
                HISTORIQUE.append(d)
                del HISTORIQUE[:-50]
            try:
                os.makedirs(PERF_DIR, exist_ok=True)
                nom = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.debut)) + f"_{self.type}_{self.page or 'x'}.json"
                with open(os.path.join(PERF_DIR, nom), "w", encoding="utf-8") as f:
                    json.dump(d, f, ensure_ascii=False, indent=1)
            except Exception:
                pass
        return self

    def resume(self):
        total = self.total if self.total is not None else time.perf_counter() - self._t0
        c = dict(self.compteurs)
        nz = c.get("zones_sdxl", 0) + c.get("zones_lama_seul", 0) + c.get("bulles_unies", 0)
        var = self.variantes
        return {
            "type": self.type, "page": self.page, "info": self.info,
            "debut": time.strftime("%H:%M:%S", time.localtime(self.debut)),
            "total_s": round(total, 3),
            "etapes": {k: {"s": round(self.temps[k], 3), "appels": self.appels[k]} for k, _ in ETAPES if k in self.temps},
            "autres_s": round(max(0.0, total - sum(self.temps.values())), 3),
            "zones": {str(z): {k: round(v, 3) for k, v in d.items()} for z, d in sorted(self.zones.items())},
            "compteurs": c,
            "variante_moy_s": round(sum(var) / len(var), 3) if var else None,
            "zones_par_min": round(nz / total * 60, 2) if total > 0 and nz else None,
            "memoire_debut": self.mem_debut, "memoire_pic": self.mem_pic,
        }


class _Rien:
    """Profil vide : utilise quand aucune mesure n'est en cours."""
    def ajoute(self, *a, **k): pass
    def compte(self, *a, **k): pass
    def memoire(self): pass
    variantes = []


_RIEN = _Rien()


def courant():
    return getattr(_local, "p", None) or _RIEN


def activer(p):
    _local.p = p


def desactiver():
    _local.p = None


def lance(fn, p):
    """Enveloppe une fonction pour qu'elle s'execute avec le profil p (threads de travail)."""
    def run(*a, **k):
        activer(p)
        try:
            return fn(*a, **k)
        finally:
            desactiver()
    return run


@contextmanager
def etape(nom, zone=None, sync=False):
    p = courant()
    if p is _RIEN:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        if sync:
            _sync()
        p.ajoute(nom, time.perf_counter() - t, zone)


def compte(nom, n=1):
    courant().compte(nom, n)


def sync():
    if courant() is not _RIEN:
        _sync()
