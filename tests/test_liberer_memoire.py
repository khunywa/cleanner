"""SDXL et le tagger du decor rendent leur memoire apres un temps sans generation, jamais pendant."""
import gc, threading, time, weakref

import pytest

import moteur as M
from moteur import legende, modeles


class Faux:
    pass


@pytest.fixture
def charge(monkeypatch):
    monkeypatch.setattr(modeles, "REPOS", 300.0)
    p, s = Faux(), Faux()
    monkeypatch.setattr(modeles, "_pipe", p); monkeypatch.setattr(legende, "_session", s); monkeypatch.setattr(legende, "_tags", [1])
    return weakref.ref(p), weakref.ref(s)


def _repos(monkeypatch, s):
    monkeypatch.setattr(modeles, "_dernier_usage", time.monotonic() - s)


def test_decharge_apres_le_delai(charge, monkeypatch):
    _repos(monkeypatch, 290); assert not modeles.liberer_si_repos() and M.ia_chargee()
    _repos(monkeypatch, 301); assert modeles.liberer_si_repos()
    assert not M.ia_chargee() and not legende.charge() and not M.GPU_LOCK.locked()
    assert not modeles.liberer_si_repos()                       # plus rien a rendre


def test_jamais_pendant_une_generation(charge, monkeypatch):
    _repos(monkeypatch, 9999)
    with M.GPU_LOCK:
        assert not modeles.liberer_si_repos() and M.ia_chargee() and legende.charge()


def test_une_utilisation_relance_le_delai(charge, monkeypatch):
    monkeypatch.setattr(modeles, "_pipe_ia", "sdxl")
    _repos(monkeypatch, 9999); assert M.pipe() is modeles._pipe
    assert not modeles.liberer_si_repos() and M.ia_chargee()


def test_zero_desactive(charge, monkeypatch):
    monkeypatch.setattr(modeles, "REPOS", 0); _repos(monkeypatch, 9999)
    assert not modeles.liberer_si_repos() and M.ia_chargee()


def test_reglage(monkeypatch):
    monkeypatch.delenv("CLEAN_LIBERER_MIN", raising=False); assert modeles._minutes_repos() == 5
    for v, m in (("2", 2), ("0,5", .5), ("0", 0), ("abc", 5), ("-3", 0)):
        monkeypatch.setenv("CLEAN_LIBERER_MIN", v); assert modeles._minutes_repos() == m


def test_boucle_puis_rechargement(monkeypatch):
    """Vrai fil, vrais objets : la memoire est rendue, et l'appel suivant recharge."""
    monkeypatch.setattr(modeles, "REPOS", 0.2)
    class Gros:
        pass
    gros = Gros(); ref = weakref.ref(gros); monkeypatch.setattr(modeles, "_pipe", gros); modeles.activite()
    # pas de monkeypatch qui garde l'objet : on teste qu'il n'y a plus aucune reference dans le moteur
    del gros
    arret = threading.Event()
    def boucle():
        while not arret.wait(.05): modeles.liberer_si_repos()
    f = threading.Thread(target=boucle); f.start()
    try:
        for _ in range(100):
            if ref() is None: break
            time.sleep(.05)
    finally:
        arret.set(); f.join()
    gc.collect(); assert ref() is None and not M.ia_chargee()
