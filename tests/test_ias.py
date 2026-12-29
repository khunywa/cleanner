"""Menu des IA : presence sur le PC, telechargement (vrai processus, faux Hugging Face), choix a la generation."""
import json, os, sys, time, types

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app
import moteur as M
from moteur import generation, ias, modeles


@pytest.fixture
def cache(tmp_path, monkeypatch):
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(ias, "compatible", lambda ia: True)
    monkeypatch.setattr(ias, "_dl", {})
    return tmp_path / "hub"


def _poser(hub, ia, sauf=(), sha="abc"):
    f = ias.fiche(ia); r = hub / ("models--" + f["repo"].replace("/", "--")); d = r / "snapshots" / sha
    for p in f["poids"]:
        (d / p).mkdir(parents=True, exist_ok=True)
        if p not in sauf:
            (d / p / ("m.fp16.safetensors" if f["variante"] else "m.safetensors")).write_bytes(b"x")
    (r / "refs").mkdir(exist_ok=True); (r / "refs" / "main").write_text(sha)
    return d


def test_presence(cache):
    assert ias.dossier("rorem") is None
    d = _poser(cache, "rorem", sauf=("unet",)); assert ias.dossier("rorem") is None      # incomplet
    (d / "unet" / "m.safetensors").write_bytes(b"x"); assert ias.dossier("rorem") == str(d)


def test_presence_en_plusieurs_morceaux(cache):
    d = _poser(cache, "klein", sauf=("transformer",)); t = d / "transformer"
    (t / "w.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "w-1.safetensors", "b": "w-2.safetensors"}}))
    (t / "w-1.safetensors").write_bytes(b"x"); assert ias.dossier("klein") is None
    (t / "w-2.safetensors").write_bytes(b"x"); assert ias.dossier("klein") == str(d)


def test_sdxl_deja_la_en_fp16(cache):
    """Le SDXL telecharge par les versions precedentes de l'app est reconnu : pas de nouveau telechargement."""
    d = _poser(cache, "sdxl"); assert ias.dossier("sdxl") == str(d)


# faux huggingface_hub pour le processus de telechargement
FAUX = '''
import os, time
class _S:
    def __init__(s, n, t): s.rfilename, s.size = n, t
class _I:
    sha = "abc"; siblings = [_S("unet/m.safetensors", 1000), _S("vae/m.safetensors", 1000), _S("text_encoder/m.safetensors", 500),
                             _S("text_encoder_2/m.safetensors", 500), _S("inutile.bin", 10**15)]
class HfApi:
    def model_info(s, r, files_metadata): return _I()
def snapshot_download(repo, revision, allow_patterns, max_workers):
    if os.environ.get("FAUX") == "gated":
        from huggingface_hub.errors import GatedRepoError; raise GatedRepoError()
    d = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", revision)
    for f in _I.siblings[:4]:
        time.sleep(float(os.environ.get("LENT", "0")))
        p = os.path.join(d, f.rfilename); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b"x" * f.size)
class constants: HF_HUB_CACHE = os.environ["FAUX_HUB"]
'''


@pytest.fixture
def faux_hub(cache, tmp_path, monkeypatch):
    p = tmp_path / "py" / "huggingface_hub"; p.mkdir(parents=True)
    (p / "__init__.py").write_text(FAUX)
    (p / "errors.py").write_text("class HfHubHTTPError(Exception): response = None\nclass GatedRepoError(HfHubHTTPError): pass\n")
    monkeypatch.setenv("PYTHONPATH", str(p.parent)); monkeypatch.setenv("FAUX_HUB", str(cache))
    return cache


def _attendre(ia, t=20):
    f = time.time() + t
    while ias._dl[ia]["etat"] == "en cours" and time.time() < f:
        time.sleep(.05)
    return ias._dl[ia]


def test_telechargement_puis_suppression(faux_hub):
    c = TestClient(app.app)
    assert c.post("/api/ias/rorem/telecharger").status_code == 200
    d = _attendre("rorem"); assert d["etat"] == "fini", d
    assert d["total"] == 3000                                    # "inutile.bin" n'est pas compte
    f = {i["id"]: i for i in c.get("/api/ias").json()["ias"]}; assert f["rorem"]["installee"] and not f["klein"]["installee"]
    assert c.post("/api/ias/rorem/telecharger").status_code == 409
    assert c.post("/api/ias/rorem/supprimer").status_code == 200 and ias.dossier("rorem") is None


def test_annuler_puis_reprendre(faux_hub, monkeypatch):
    monkeypatch.setenv("LENT", "5"); ias.telecharger("rorem")
    with pytest.raises(ValueError, match="déjà en cours"):
        ias.telecharger("klein")
    with pytest.raises(ValueError):
        ias.supprimer("rorem")
    while ias._dl["rorem"]["proc"] is None:
        time.sleep(.02)
    p = ias._dl["rorem"]["proc"]; ias.annuler("rorem"); p.wait(5)
    assert ias._dl["rorem"]["etat"] == "annulé" and ias.dossier("rorem") is None
    monkeypatch.setenv("LENT", "0"); ias.telecharger("rorem"); assert _attendre("rorem")["etat"] == "fini"


def test_licence_a_accepter(faux_hub, monkeypatch):
    monkeypatch.setenv("FAUX", "gated"); ias.telecharger("flux3"); d = _attendre("flux3")
    assert d["etat"] == "erreur" and "accepte sa licence" in d["message"]


def test_cle_mal_formee():
    r = TestClient(app.app).post("/api/ias/cle", json={"cle": "pas une clé"})
    assert r.status_code == 400 and "hf_" in r.json()["detail"]


def test_ia_absente_refusee(cache):
    for ia, code in (("klein", 409), ("nimporte", 400)):
        with pytest.raises(HTTPException) as e:
            app._verifier_ia(ia)
        assert e.value.status_code == code
    app._verifier_ia("sdxl")                                     # se telecharge seul, comme avant


def test_une_seule_ia_en_memoire(monkeypatch):
    vus = []
    monkeypatch.setattr(modeles, "_pipe", None)
    monkeypatch.setattr(ias, "charger", lambda ia, a: vus.append((ia, modeles._pipe)) or object())
    a = M.pipe("sdxl"); assert M.pipe("sdxl") is a
    b = M.pipe("klein"); assert b is not a and M.ia_chargee() == "klein"
    assert vus == [("sdxl", None), ("klein", None)]              # l'ancienne est partie AVANT de charger la nouvelle
    M.oublier_ia("sdxl"); assert M.ia_chargee() == "klein"
    M.oublier_ia("klein"); assert M.ia_chargee() is None


@pytest.mark.parametrize("ia", list(ias.CATALOGUE))
def test_generation_avec_chaque_ia(ia, monkeypatch):
    """Le bon nombre d'etapes est annonce a la barre de progression, et l'IA demandee est celle qui calcule."""
    from PIL import Image
    monkeypatch.setattr(modeles, "pipe", lambda i="sdxl": i)
    monkeypatch.setattr(modeles, "texte", lambda *a, **k: None)
    def faux(i, pp, cb, image, steps, strength, **k):
        assert i == pp == ia
        for n in range(int(steps * (1 if strength > .5 else strength))):
            cb(None, n, 0, {})
        return image
    monkeypatch.setattr(generation, "_appel", faux)
    prep = (np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 255, np.uint8), np.ones((64, 64), np.float32), np.zeros((64, 64, 3), np.uint8))
    for q in M.QUALITES:
        n = []
        _, _, res = M.generate_zone(None, (0, 0, 64, None), [1, 2], q, "", on_step=lambda: n.append(1), prep=prep, ia=ia)
        assert sorted(res) == [1, 2] and len(n) == 2 * M.steps_per_variant(q, ia)


def test_masque_flux3():
    """Hors du masque, chaque etape remet le vrai decor avec le bruit du moment ; a la fin il est intact."""
    import torch
    class Sch:
        sigmas = torch.tensor([1., .5, 0.]); step_index = 0
        def step(s, v, t, x, return_dict=False):
            s.step_index += 1; return (x + v,)
    sch = Sch(); propre = torch.full((1, 4, 2), 7.); m = torch.tensor([0., 1., 0., 1.]).reshape(1, 4, 1); x = bruit = torch.full((1, 4, 2), 3.)
    with generation._masque_flux(sch, propre, m, None):
        x = sch.step(torch.ones(1, 4, 2), 0, x)[0]; assert x[0, 0, 0] == 5 and x[0, 1, 0] == 4
        x = sch.step(torch.ones(1, 4, 2), 0, x)[0]; assert x[0, 0, 0] == 7 and x[0, 1, 0] == 5
    assert "step" not in vars(sch)


def test_phrase_lue_une_seule_fois(monkeypatch, tmp_path):
    """Le lecteur de 8 Go : jamais sur la carte en meme temps que le dessin, jamais recharge pour rien."""
    import torch
    vus, place = [], []
    class Dessin:
        def to(s, ou): place.append(ou)
    class P: transformer = Dessin()
    monkeypatch.setattr(modeles, "APPAREIL", "cpu"); monkeypatch.setattr(modeles, "MODELS_DIR", str(tmp_path)); monkeypatch.setattr(modeles, "_textes", {})
    monkeypatch.setattr(modeles, "_pipe", None); monkeypatch.setattr(ias, "dossier", lambda ia: "d")
    monkeypatch.setattr(ias, "lire", lambda ia, p, a: vus.append((p, list(place))) or torch.ones(2))
    M.modeles.texte("klein", "defaut", garder=True); M.modeles.texte("klein", "defaut", garder=True)
    assert vus == [("defaut", [])]
    modeles._textes.clear(); assert modeles.texte("klein", "defaut", garder=True).sum() == 2 and len(vus) == 1   # relue du disque
    monkeypatch.setattr(modeles, "_pipe", P()); monkeypatch.setattr(modeles, "_pipe_ia", "klein")
    modeles.texte("klein", "ciel"); assert vus[1] == ("ciel", ["cpu"]) and place == ["cpu", "cpu"]    # sorti avant, remis apres
    modeles.texte("klein", "ciel"); assert len(vus) == 2
    def casse(*a): raise RuntimeError("panne")
    monkeypatch.setattr(ias, "lire", casse); place.clear()
    with pytest.raises(RuntimeError):
        modeles.texte("klein", "autre")
    assert len(place) == 2                                       # meme en cas de panne, le dessin revient sur la carte
    f = next((tmp_path / "phrases").glob("*.pt")); f.write_bytes(b"abime"); modeles._textes.clear()
    monkeypatch.setattr(ias, "lire", lambda *a: torch.zeros(2)); assert modeles.texte("klein", "defaut", garder=True).sum() == 0


def test_taille_de_calcul():
    assert generation._taille(300, "sdxl") == generation._taille(300, "rorem") == 1024      # SDXL inchange
    assert [generation._taille(s, "klein") for s in (300, 689, 800, 1500)] == [768, 768, 832, 1024]


def test_flux2_entrainee(cache, tmp_path, monkeypatch):
    """N'apparait qu'avec son fichier, partage FLUX.2 klein, et ne peut pas l'effacer."""
    monkeypatch.setenv("CLEAN_LORAS", str(tmp_path / "loras"))
    _poser(cache, "klein"); ids = lambda: {i["id"]: i for i in ias.etat()["ias"]}
    assert "klein_perso" not in ids()
    with pytest.raises(ValueError, match="models/loras"):
        ias.lora("klein_perso")
    (tmp_path / "loras").mkdir(); (tmp_path / "loras" / "klein.safetensors").write_bytes(b"x")
    i = ids()["klein_perso"]; assert i["installee"] and i["perso"] and not ids()["klein"]["perso"]
    with pytest.raises(ValueError, match="partage"):
        ias.supprimer("klein_perso")
    assert ias.dossier("klein") and ias.lora("klein") is None


@pytest.mark.parametrize("ia", ["sdxl", "rorem"])
def test_autres_ia_entrainees(cache, tmp_path, monkeypatch, ia):
    monkeypatch.setenv("CLEAN_LORAS", str(tmp_path)); ids = lambda: {i["id"]: i for i in ias.etat()["ias"]}
    assert ia + "_perso" not in ids()
    (tmp_path / f"{ia}.safetensors").write_bytes(b"x")
    i = ids(); assert i[ia + "_perso"]["partage"] == i[ia]["nom"] and len(i) == 6
    assert ias.fiche(ia + "_perso")["repo"] == ias.fiche(ia)["repo"] and ias.lora(ia) is None
    with pytest.raises(ValueError, match="partage"):
        ias.supprimer(ia + "_perso")
