"""Tests rapides (sans GPU) du moteur, du profiler et de l'API.
Lancer :  %USERPROFILE%\\sdenv\\.venv\\Scripts\\python.exe -m pytest tests -q
Ils travaillent uniquement sur des PSD synthetiques crees dans un dossier temporaire."""
import shutil
import json, os, sys
import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moteur as M  # noqa: E402
import profil       # noqa: E402
from psd_tools import PSDImage                    # noqa: E402
from psd_tools.api.layers import PixelLayer       # noqa: E402
from test_file_et_decor import _faux_modeles      # noqa: E402


def make_psd(path, w=300, h=400, couleur=(200, 220, 240), calques=("Origine", "Clean - Unywa")):
    psd = PSDImage.new("RGB", (w, h))
    for i, nom in enumerate(calques):
        img = Image.new("RGBA", (w, h), couleur + (255,) if i == 0 else (0, 0, 0, 0))
        if i == 0:
            ImageDraw.Draw(img).rectangle([20, 20, 120, 80], fill=(30, 30, 30, 255))
        psd.append(PixelLayer.frompil(img, psd, nom, 0, 0))
    psd.save(path)
    return path


# ---------------- zones ----------------
def test_zones_couvrent_le_masque():
    m = np.zeros((3000, 800), np.uint8)
    m[100:150, 100:300] = 255
    m[2000:2100, 400:700] = 255
    zs = M.zones(m)
    assert len(zs) == 2
    for x0, y0, s, own in zs:
        assert 0 <= x0 and 0 <= y0 and x0 + s <= 800 and y0 + s <= 3000
        assert own.shape == (s, s) and own.any()
    total = sum(int((z[3] > 0).sum()) for z in zs)
    assert total == int((m > 0).sum())  # chaque pixel du masque est dans exactement une zone


def test_zones_bloc_plus_haut_qu_une_zone():
    # fenetre systeme entiere = un seul bloc de 1300 px : il doit etre couvert en entier (decoupe en bandes)
    m = np.zeros((2000, 800), np.uint8)
    for y in range(300, 1600, 40):
        m[y:y + 22, 150:650] = 255
    zs = M.zones(m)
    couvert = np.zeros_like(m)
    for x0, y0, s, own in zs:
        couvert[y0:y0 + s, x0:x0 + s] = np.maximum(couvert[y0:y0 + s, x0:x0 + s], own)
    assert len(zs) >= 2 and (couvert == m).all()


def test_zones_serialisables_en_json():
    # les zones partent vers la page (FastAPI) : x, y, cote doivent etre des int Python, pas numpy
    m = np.zeros((2000, 800), np.uint8); m[300:1500:40, 150:650] = 255; m[1700:1720, 100:300] = 255
    for x0, y0, s, _ in M.zones(m):
        json.dumps({"x": x0, "y": y0, "side": s})


# ---------------- PSD ----------------
def test_apply_patches_preserve_calques(tmp_path):
    p = make_psd(str(tmp_path / "page.psd"))
    avant = PSDImage.open(p)
    noms_avant = [l.name for l in avant]
    pix_avant = [np.array(l.topil()) for l in avant]
    patch = np.full((50, 60, 3), (255, 0, 0), np.float32)
    M.apply_patches(p, [(30, 40, patch, np.ones((50, 60), np.float32))])
    apres = PSDImage.open(p)
    noms = [l.name for l in apres]
    assert noms == noms_avant + ["Clean texte"]
    for l, ref in zip(list(apres)[:len(noms_avant)], pix_avant):
        assert np.array_equal(np.array(l.topil()), ref)          # calques d'origine intacts
    comp = np.array(apres.composite(force=True).convert("RGB"))
    assert (comp[40:90, 30:90] == [255, 0, 0]).all()
    assert not os.path.exists(tmp_path / "backup")               # jamais de copie de l'original


def test_apply_patches_cumule(tmp_path):
    p = make_psd(str(tmp_path / "page.psd"))
    orig = str(tmp_path / "orig.psd"); shutil.copy2(p, orig)
    M.apply_patches(p, [(10, 10, np.full((20, 20, 3), (0, 255, 0), np.float32), np.ones((20, 20), np.float32))])
    M.apply_patches(p, [(200, 300, np.full((20, 20, 3), (0, 0, 255), np.float32), np.ones((20, 20), np.float32))])
    psd = PSDImage.open(p)
    assert [l.name for l in psd].count("Clean texte") == 1
    comp = np.array(psd.composite(force=True).convert("RGB"))
    assert (comp[10:30, 10:30] == [0, 255, 0]).all() and (comp[300:320, 200:220] == [0, 0, 255]).all()
    # regression : entre les deux patchs, la page d'origine doit rester visible (pas de noir)
    ref = np.array(PSDImage.open(orig).composite(force=True).convert("RGB"))
    hors = np.ones(comp.shape[:2], bool); hors[10:30, 10:30] = False; hors[300:320, 200:220] = False
    assert np.abs(comp.astype(int) - ref.astype(int)).max(2)[hors].max() <= 2


VRAI_PSD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "data", "ranker_11.psd")


@pytest.mark.skipif(not os.path.exists(VRAI_PSD), reason="jeu de test bench/data absent")
def test_deux_applications_sur_vrai_psd(tmp_path):
    """Regression : sur un PSD Photoshop, un 2e Appliquer noircissait la zone entre les anciens patchs."""
    import shutil
    p = str(tmp_path / "p.psd"); shutil.copy(VRAI_PSD, p)
    ref = np.array(PSDImage.open(p).composite().convert("RGB"))
    one = np.ones((50, 50), np.float32)
    M.apply_patches(p, [(100, 1000, np.full((50, 50, 3), (255, 0, 0), np.float32), one),
                        (500, 3000, np.full((50, 50, 3), (255, 0, 0), np.float32), one)])
    M.apply_patches(p, [(300, 8000, np.full((50, 50, 3), (0, 0, 255), np.float32), one)])
    c = np.array(PSDImage.open(p).composite(force=True).convert("RGB"))
    hors = np.ones(c.shape[:2], bool)
    for x, y in [(100, 1000), (500, 3000), (300, 8000)]:
        hors[y:y + 50, x:x + 50] = False
    assert np.abs(c.astype(int) - ref.astype(int)).max(2)[hors].max() <= 2
    assert (c[1000:1050, 100:150] == [255, 0, 0]).all() and (c[8000:8050, 300:350] == [0, 0, 255]).all()


def test_load_masque(tmp_path):
    p = str(tmp_path / "page.psd")
    psd = PSDImage.new("RGB", (100, 100))
    psd.append(PixelLayer.frompil(Image.new("RGBA", (100, 100), (255, 255, 255, 255)), psd, "Origine", 0, 0))
    mk = Image.new("RGBA", (100, 100), (0, 0, 0, 0)); ImageDraw.Draw(mk).rectangle([10, 10, 30, 30], fill=(255, 0, 0, 255))
    psd.append(PixelLayer.frompil(mk, psd, "masque", 0, 0)); psd.save(p)
    base, mask = M.load(p)
    assert base.shape == (100, 100, 3) and (base == 255).all()   # le masque n'est pas dans l'image
    assert mask[20, 20] == 255 and mask[50, 50] == 0


# ---------------- profiler ----------------
def test_profiler_inactif_ne_fait_rien():
    profil.desactiver()
    with profil.etape("lama"):
        pass
    profil.compte("zones_sdxl")
    assert profil.courant() is profil._RIEN


def test_profiler_mesure(tmp_path, monkeypatch):
    monkeypatch.setattr(profil, "PERF_DIR", str(tmp_path))
    p = profil.Profil("generation", "x/page.psd", qualite="rapide"); profil.activer(p)
    try:
        with profil.etape("lama", zone=0):
            sum(range(10000))
        with profil.etape("lama", zone=1):
            pass
        profil.compte("zones_sdxl", 2)
    finally:
        profil.desactiver()
    d = p.fin().resume()
    assert d["etapes"]["lama"]["appels"] == 2 and d["compteurs"]["zones_sdxl"] == 2
    assert set(d["zones"]) == {"0", "1"} and d["page"] == "page.psd"
    assert len(os.listdir(tmp_path)) == 1
    json.loads(open(os.path.join(tmp_path, os.listdir(tmp_path)[0]), encoding="utf-8").read())


def test_profiler_threads():
    p = profil.Profil("generation", "page.psd")
    import threading
    f = profil.lance(lambda: profil.compte("zones_sdxl"), p)
    t = threading.Thread(target=f); t.start(); t.join()
    assert p.compteurs["zones_sdxl"] == 1


# ---------------- API ----------------
@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import app
    return TestClient(app.app)


def test_api_erreurs(client):
    assert client.post("/api/open", json={"path": "C:/n/existe/pas.psd"}).status_code == 404
    assert client.post("/api/apply", json={"job": "inconnu", "choices": {}}).status_code == 404
    assert client.get("/api/zip", params={"paths": json.dumps(["C:/n/existe/pas.psd"])}).status_code == 404
    assert client.get("/api/download", params={"path": "C:/Windows/win.ini"}).status_code == 404  # pas un PSD


def test_api_open_perf_et_masque_mauvaise_taille(client, tmp_path):
    p = make_psd(str(tmp_path / "page.psd"))
    r = client.post("/api/open", json={"path": p}).json()
    assert (r["w"], r["h"]) == (300, 400)
    h = client.get("/api/perf").json()
    assert any(x["type"] == "ouverture" and x["page"] == "page.psd" for x in h["historique"])
    import base64, io
    b = io.BytesIO(); Image.new("RGBA", (10, 10)).save(b, "PNG")
    bad = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    assert client.post("/api/generate", json={"path": p, "mask": bad}).status_code == 400
    assert client.post("/api/generate", json={"path": p, "mask": bad, "qualite": "ultra"}).status_code == 400


# ---------------- optimisation 1 : memoire ----------------
def test_apercu_identique_ancien_calcul():
    rng = np.random.default_rng(0)
    sd = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    crop = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    alpha = rng.random((64, 64), dtype=np.float32)
    ancien = (sd.astype(np.float32) * alpha[..., None] + crop * (1 - alpha[..., None])).astype(np.uint8)
    assert np.array_equal(M.apercu(sd, crop, alpha), ancien)


def _psd_bulle(path):
    psd = PSDImage.new("RGB", (400, 600))
    img = Image.new("RGBA", (400, 600), (255, 255, 255, 255))
    ImageDraw.Draw(img).rectangle([100, 200, 300, 230], fill=(10, 10, 10, 255))
    psd.append(PixelLayer.frompil(img, psd, "Origine", 0, 0)); psd.save(path)
    return path


def _masque_png(w, h, box):
    import base64, io
    a = Image.new("RGBA", (w, h), (0, 0, 0, 0)); ImageDraw.Draw(a).rectangle(box, fill=(255, 0, 0, 255))
    b = io.BytesIO(); a.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def _attendre(client, jid):
    import time
    for _ in range(200):
        j = client.get(f"/api/job/{jid}").json()
        if j["state"] != "en cours":
            return j
        time.sleep(0.05)
    raise AssertionError("generation bloquee")


def test_api_liberation_apres_application(client, tmp_path, monkeypatch):
    import app
    _faux_modeles(monkeypatch, [])
    p = _psd_bulle(str(tmp_path / "p.psd"))
    client.post("/api/open", json={"path": p})
    jid = client.post("/api/generate", json={"path": p, "mask": _masque_png(400, 600, [95, 195, 305, 235]), "qualite": "rapide"}).json()["job"]
    j = _attendre(client, jid)
    assert j["state"] == "fini" and len(j["zones"]) == 1        # une bulle blanche passe aussi par SDXL
    assert client.get(f"/api/job/{jid}/0/2.png").status_code == 200
    r = client.post("/api/apply", json={"job": jid, "choices": {"0": 2}})
    assert r.status_code == 200 and r.json()["zones"] == 1
    assert app.JOBS[jid]["libere"] and app.JOBS[jid]["data"] == []
    assert client.get(f"/api/job/{jid}/0/2.png").status_code == 404
    assert client.post("/api/apply", json={"job": jid, "choices": {"0": 2}}).status_code == 410
    comp = np.array(PSDImage.open(p).composite(force=True).convert("RGB"))
    assert (comp[205:225, 110:290] == 80).all()                   # version 2 du faux SDXL, ecrite dans le PSD


def test_api_nouvelle_generation_libere_l_ancienne(client, tmp_path, monkeypatch):
    import app
    _faux_modeles(monkeypatch, [])
    p = _psd_bulle(str(tmp_path / "p.psd"))
    mk = _masque_png(400, 600, [95, 195, 305, 235])
    j1 = client.post("/api/generate", json={"path": p, "mask": mk}).json()["job"]; _attendre(client, j1)
    j2 = client.post("/api/generate", json={"path": p, "mask": mk}).json()["job"]; _attendre(client, j2)
    assert app.JOBS[j1].get("libere") and not app.JOBS[j2].get("libere")
    assert client.post("/api/apply", json={"job": j2, "choices": {"0": 1}}).status_code == 200


def test_api_pas_d_application_pendant_generation(client):
    import app
    app.JOBS["encours"] = dict(state="en cours", data=[], path="x.psd")
    assert client.post("/api/apply", json={"job": "encours", "choices": {}}).status_code == 409
    del app.JOBS["encours"]


def test_cache_limite(client, tmp_path, monkeypatch):
    import app
    monkeypatch.setattr(app, "CACHE_MAX", 2)
    app.CACHE.clear()
    ps = [make_psd(str(tmp_path / f"{i}.psd")) for i in range(3)]
    for p in ps:
        assert client.post("/api/open", json={"path": p}).status_code == 200
    assert list(app.CACHE) == ps[1:]                              # la plus ancienne est sortie du cache
    assert client.post("/api/open", json={"path": ps[0]}).json()["w"] == 300   # relue sans probleme
    assert list(app.CACHE) == [ps[2], ps[0]]


# ---------------- Ecriture dans le calque "Clean - Unywa" ----------------
def _infos_calques(p):
    from psd_tools.constants import Tag
    return [(l.name, l.layer_id, l.visible, l.opacity, l.tagged_blocks.get_data(Tag.SHEET_COLOR_SETTING),
             l.tagged_blocks.get_data(Tag.PROTECTED_SETTING)) for l in PSDImage.open(p)]


@pytest.mark.skipif(not os.path.exists(VRAI_PSD), reason="jeu de test bench/data absent")
def test_ecrit_dans_clean_unywa(tmp_path):
    import shutil
    p = str(tmp_path / "p.psd"); shutil.copy(VRAI_PSD, p)
    avant = _infos_calques(p)
    psd0 = PSDImage.open(p)
    ref = np.array(psd0.composite().convert("RGB"))
    orig0 = np.array(psd0[0].composite(viewport=psd0[0].bbox, layer_filter=lambda x: True).convert("RGBA"))
    one = np.ones((50, 50), np.float32)
    M.apply_patches(p, [(100, 1000, np.full((50, 50, 3), (255, 0, 0), np.float32), one)])
    assert _infos_calques(p) == avant                      # aucun calque ajoute ; nom, ID, couleur, verrous gardes
    psd = PSDImage.open(p)
    c = np.array(psd.composite(force=True).convert("RGB"))
    assert (c[1000:1050, 100:150] == [255, 0, 0]).all()
    hors = np.ones(c.shape[:2], bool); hors[1000:1050, 100:150] = False
    assert np.abs(c.astype(int) - ref.astype(int)).max(2)[hors].max() == 0      # reste de la page intact
    cible = [l for l in psd if l.name == "Clean - Unywa"][0]
    px = np.array(cible.topil().convert("RGBA"))
    assert (px[1000:1050, 100:150, :3] == [255, 0, 0]).all()                    # le resultat est DANS le calque vert
    orig = np.array(psd[0].composite(viewport=psd[0].bbox, layer_filter=lambda x: True).convert("RGBA"))
    assert np.array_equal(orig, orig0)                                         # "Origine" jamais modifie


@pytest.mark.skipif(not os.path.exists(VRAI_PSD), reason="jeu de test bench/data absent")
def test_ancien_clean_texte_fusionne(tmp_path):
    """Un 'Clean texte' d'une version precedente est fusionne dans 'Clean - Unywa' puis supprime."""
    import shutil
    p = str(tmp_path / "p.psd"); shutil.copy(VRAI_PSD, p)
    psd = PSDImage.open(p)
    img = Image.new("RGBA", psd.size, (0, 0, 0, 0)); ImageDraw.Draw(img).rectangle([300, 2000, 349, 2049], fill=(0, 255, 0, 255))
    psd.append(PixelLayer.frompil(img, psd, "Clean texte", 0, 0)); psd.save(p)
    vu = np.array(PSDImage.open(p).composite(force=True).convert("RGB"))
    one = np.ones((50, 50), np.float32)
    M.apply_patches(p, [(100, 1000, np.full((50, 50, 3), (255, 0, 0), np.float32), one)])
    psd = PSDImage.open(p)
    assert [l.name for l in psd] == ["Origine", "Clean - Unywa"]
    c = np.array(psd.composite(force=True).convert("RGB"))
    assert (c[2000:2050, 300:350] == [0, 255, 0]).all() and (c[1000:1050, 100:150] == [255, 0, 0]).all()
    hors = np.ones(c.shape[:2], bool); hors[1000:1050, 100:150] = False
    assert np.abs(c.astype(int) - vu.astype(int)).max(2)[hors].max() == 0


def test_calque_cible_ignore_les_calques_speciaux(tmp_path):
    p = make_psd(str(tmp_path / "a.psd"), calques=("Origine", "Clean texte", "masque"))
    assert M.calque_cible(PSDImage.open(p)) is None
    psd = PSDImage.open(make_psd(str(tmp_path / "b.psd")))
    c = psd[1]; c.opacity = 128
    assert M.calque_cible(psd) is None                       # opacite reduite : on ne touche pas, calque a part


