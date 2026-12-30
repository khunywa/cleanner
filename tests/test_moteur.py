"""Tests rapides (sans GPU) du moteur, du profiler et de l'API.
Lancer :  %USERPROFILE%\\sdenv\\.venv\\Scripts\\python.exe -m pytest tests -q
Ils travaillent uniquement sur des PSD synthetiques crees dans un dossier temporaire."""
import shutil
import json, os, sys
import numpy as np
import cv2
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moteur as M  # noqa: E402
import profil       # noqa: E402
from psd_tools import PSDImage                    # noqa: E402
from psd_tools.api.layers import PixelLayer       # noqa: E402


def make_psd(path, w=300, h=400, couleur=(200, 220, 240), calques=("Origine", "Clean - Unywa")):
    psd = PSDImage.new("RGB", (w, h))
    for i, nom in enumerate(calques):
        img = Image.new("RGBA", (w, h), couleur + (255,) if i == 0 else (0, 0, 0, 0))
        if i == 0:
            ImageDraw.Draw(img).rectangle([20, 20, 120, 80], fill=(30, 30, 30, 255))
        psd.append(PixelLayer.frompil(img, psd, nom, 0, 0))
    psd.save(path)
    return path


# ---------------- tri du texte ----------------
def test_keep_line_coreen_et_liste():
    ign = [M._norm(x) for x in ["RANKER'S RETURN", "Crescent Moon", "REDICE STUDIO"]]
    assert M.keep_line("THAT CONCLUDES THE FOOTAGE", ign)
    assert not M.keep_line("그림 · 도토리, 박승빈", ign)              # credits coreens
    assert not M.keep_line("RANKER'SRETURN", ign)                    # titre de la liste
    assert not M.keep_line("ETURN", ign)                             # morceau du titre
    assert not M.keep_line("Crescentfo", ign)                        # logo mal lu
    assert M.keep_line("LET CRESCENT MOON'S ORIENTATION BEGIN!", ign)  # dialogue qui cite le nom


def test_ignore_list_lit_le_fichier():
    lst = M.ignore_list()
    assert all(len(x) >= 3 for x in lst)
    assert all(x == M._norm(x) for x in lst)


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


def test_split_bubbles_bulle_unie():
    base = np.full((600, 600, 3), 255, np.uint8)
    base[250:270, 200:400] = 20          # "texte" noir sur bulle blanche
    m = np.zeros((600, 600), np.uint8); m[245:275, 195:405] = 255
    art, b = M.split_bubbles(base, m)
    assert b is not None and b["count"] == 1
    assert not art.any()                  # rien a envoyer a l'IA
    assert np.allclose(b["rgb"][b["alpha"] > 0.99], 255)


def _remplir(base, m):
    _, b = M.split_bubbles(base, m)
    res = base.astype(np.float32).copy()
    if b:
        a = b["alpha"][..., None]; h, w = a.shape[:2]
        res[b["y"]:b["y"] + h, b["x"]:b["x"] + w] = b["rgb"].astype(np.float32) * a + res[b["y"]:b["y"] + h, b["x"]:b["x"] + w] * (1 - a)
    return res.round().astype(np.uint8)


def test_coin_de_cadre_recouvert_par_le_texte_est_redessine():
    # cadre noir de 3 px dont le coin bas-droit est cache par un texte qui deborde (cas reel : chap. 18 p. 09)
    base = np.full((500, 700, 3), 255, np.uint8)
    base[100:103, 100:451] = 0; base[297:300, 100:451] = 0     # haut, bas
    base[100:300, 100:103] = 0; base[100:300, 448:451] = 0     # gauche, droite
    m = np.zeros((500, 700), np.uint8); m[260:340, 380:600] = 255
    base[275:325, 390:590][::6] = 20                            # "lettres" (traits fins) sous le masque
    res = _remplir(base, m)
    assert (res[297:300, 380:449] < 60).all()                   # bas du cadre prolonge jusqu'au coin
    assert (res[262:299, 448:451] < 60).all()                   # cote droit prolonge jusqu'au coin
    assert (res[262:296, 380:447] > 240).all()                  # interieur du cadre : blanc
    assert (res[301:340, 452:600] > 240).all()                  # rien d'invente apres le coin
    assert (res[262:296, 452:600] > 240).all()


def test_trait_traverse_par_le_texte_continue_tout_droit():
    base = np.full((400, 700, 3), 255, np.uint8)
    base[200:203, 0:700] = 0                                    # trait horizontal sur toute la largeur
    m = np.zeros((400, 700), np.uint8); m[170:235, 250:450] = 255
    base[180:225, 260:440][::5] = 20
    res = _remplir(base, m)
    assert (res[200:203, 250:450] < 60).all()
    assert (res[175:198, 250:450] > 240).all() and (res[205:230, 250:450] > 240).all()


def _fenetre_systeme(lum):
    # degrade bleu + grille fine (comme les fenetres "systeme"), texte blanc au milieu
    h, w = 500, 700
    yy, xx = np.mgrid[:h, :w]
    base = np.zeros((h, w, 3), np.float32)
    base[..., 0] = lum - 40 + 20 * yy / h; base[..., 1] = lum - 10 + 20 * yy / h; base[..., 2] = lum + 45 + 20 * yy / h
    base[(yy % 24 == 0) | (xx % 24 == 0)] += 10
    base = base.clip(0, 255).astype(np.uint8)
    base[230:270, 200:500][:, ::7] = 245
    m = np.zeros((h, w), np.uint8); m[225:275, 195:505] = 255
    return base, m


def test_fenetre_systeme_va_a_lama_pas_a_sdxl():
    base, m = _fenetre_systeme(100)
    art, (_, _, _, zs) = M.classer_bulles(base, m)
    assert not art.any() and len(zs) == 1      # fond reconstruit par LaMa, rien a reinventer par SDXL


def test_cartouche_sombre_lisse_va_a_lama():
    base, m = _fenetre_systeme(25)             # cartouche de narration en degrade sombre : lisse -> pas de SDXL
    art, (_, _, _, zs) = M.classer_bulles(base, m)
    assert not art.any() and len(zs) == 1


def test_texte_sur_dessin_reste_pour_sdxl():
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (500, 700, 3)).astype(np.uint8), (0, 0), 0.7)   # dessin detaille et contraste
    base[230:270, 200:500][:, ::7] = 245
    m = np.zeros((500, 700), np.uint8); m[225:275, 195:505] = 255
    art, (_, _, _, zs) = M.classer_bulles(base, m)
    assert art.any() and not zs


def test_degrade_clair_rempli_sans_tache():
    # degrade vertical lavande -> blanc (cartouche du chap. 18) : interpolation lisse, pas de tache de LaMa
    h, w = 500, 700
    yy = np.mgrid[:h, :w][0].astype(np.float32)
    base = np.stack([235 + 20 * yy / h, 235 + 20 * yy / h, 245 + 10 * yy / h], 2).round().astype(np.uint8)
    base[230:270, 200:500][:, ::7] = 40
    m = np.zeros((h, w), np.uint8); m[225:275, 195:505] = 255
    art, (_, _, _, zs) = M.classer_bulles(base, m)
    assert not art.any() and len(zs) == 1 and isinstance(zs[0], M.ZoneLisse)
    res = _remplir(base, m)
    assert np.abs(res.astype(int) - np.stack([235 + 20 * yy / h, 235 + 20 * yy / h, 245 + 10 * yy / h], 2).round()).max() <= 2


def test_pas_de_trait_invente_sans_contour():
    base = np.full((400, 700, 3), 255, np.uint8)
    m = np.zeros((400, 700), np.uint8); m[170:235, 250:450] = 255
    base[180:225, 260:440][::5] = 20
    assert (_remplir(base, m)[165:240, 245:455] > 240).all()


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
    f = profil.lance(lambda: profil.compte("zones_lama_seul"), p)
    t = threading.Thread(target=f); t.start(); t.join()
    assert p.compteurs["zones_lama_seul"] == 1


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


def test_bulles_sans_vue_pleine_page_et_exactes():
    base = np.full((800, 600, 3), 250, np.uint8)
    base[300:320, 200:400] = 20
    m = np.zeros((800, 600), np.uint8); m[295:325, 195:405] = 255
    _, b = M.split_bubbles(base, m)
    assert b["rgb"].base is None and b["alpha"].base is None      # copies compactes, pas des vues
    assert b["rgb"].dtype == np.float16
    v = b["rgb"].astype(np.float32)
    assert np.array_equal(v * 2, np.round(v * 2))                  # valeurs entieres ou .5 : float16 exact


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


def test_api_liberation_apres_application(client, tmp_path):
    import app
    p = _psd_bulle(str(tmp_path / "p.psd"))
    client.post("/api/open", json={"path": p})
    jid = client.post("/api/generate", json={"path": p, "mask": _masque_png(400, 600, [95, 195, 305, 235]), "qualite": "rapide"}).json()["job"]
    j = _attendre(client, jid)
    assert j["state"] == "fini" and j["nbulles"] == 1          # bulle unie : aucun modele charge
    assert client.get(f"/api/job/{jid}/bulles.png").status_code == 200
    r = client.post("/api/apply", json={"job": jid, "choices": {"bulles": 1}})
    assert r.status_code == 200 and r.json()["bulles"] == 1
    assert app.JOBS[jid]["libere"] and app.JOBS[jid]["bulles"] is None and app.JOBS[jid]["data"] == []
    assert client.get(f"/api/job/{jid}/bulles.png").status_code == 404
    assert client.post("/api/apply", json={"job": jid, "choices": {"bulles": 1}}).status_code == 410
    comp = np.array(PSDImage.open(p).composite(force=True).convert("RGB"))
    assert (comp[205:225, 110:290] == 255).all()                  # texte efface dans le PSD


def test_api_nouvelle_generation_libere_l_ancienne(client, tmp_path):
    import app
    p = _psd_bulle(str(tmp_path / "p.psd"))
    mk = _masque_png(400, 600, [95, 195, 305, 235])
    j1 = client.post("/api/generate", json={"path": p, "mask": mk}).json()["job"]; _attendre(client, j1)
    j2 = client.post("/api/generate", json={"path": p, "mask": mk}).json()["job"]; _attendre(client, j2)
    assert app.JOBS[j1].get("libere") and not app.JOBS[j2].get("libere")
    assert client.post("/api/apply", json={"job": j2, "choices": {"bulles": 1}}).status_code == 200


def test_api_pas_d_application_pendant_generation(client):
    import app
    app.JOBS["encours"] = dict(state="en cours", data=[], bulles=None, nbulles=0, path="x.psd")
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


# ---------------- optimisation 2 : detection anticipee ----------------
def test_detection_cache_et_invalidation(client, tmp_path):
    import app, time
    app.DETECT_CACHE.clear()
    p = make_psd(str(tmp_path / "d.psd"))
    r1 = client.post("/api/detect", json={"path": p}).json()
    r2 = client.post("/api/detect", json={"path": p}).json()
    assert not r1.get("cache") and r2.get("cache") and r1["mask"] == r2["mask"]
    r3 = client.post("/api/detect", json={"path": p, "sfx": True}).json()        # autres options : recalcul
    assert not r3.get("cache")
    t = os.path.getmtime(p) + 5; os.utime(p, (t, t))                              # fichier modifie : recalcul
    assert not client.post("/api/detect", json={"path": p}).json().get("cache")
    assert client.post("/api/detect", json={"path": str(tmp_path / "absent.psd")}).status_code == 404


def test_detection_simultanee_une_seule_fois(client, tmp_path):
    import app, threading
    app.DETECT_CACHE.clear()
    p = make_psd(str(tmp_path / "s.psd"))
    avant = sum(1 for h in profil.HISTORIQUE if h["type"] == "detection" and h["page"] == "s.psd")
    res = []
    th = [threading.Thread(target=lambda: res.append(client.post("/api/detect", json={"path": p}).json())) for _ in range(3)]
    [t.start() for t in th]; [t.join() for t in th]
    apres = sum(1 for h in profil.HISTORIQUE if h["type"] == "detection" and h["page"] == "s.psd")
    assert apres - avant == 1 and len({r["mask"] for r in res}) == 1


# ---------------- optimisation 5 : chevauchement CPU / GPU ----------------
def test_split_bubbles_egal_classer_plus_finir():
    base = np.full((600, 600, 3), 255, np.uint8); base[250:270, 200:400] = 20
    m = np.zeros((600, 600), np.uint8); m[245:275, 195:405] = 255
    a1, b1 = M.split_bubbles(base, m)
    a2, etat = M.classer_bulles(base, m); b2 = M.finir_bulles(base, etat)
    assert np.array_equal(a1, a2) and np.array_equal(b1["rgb"], b2["rgb"]) and np.array_equal(b1["alpha"], b2["alpha"])


def _psd_bulle_et_dessin(path):
    psd = PSDImage.new("RGB", (800, 1600))
    rng = np.random.default_rng(3)
    img = np.full((1600, 800, 4), 255, np.uint8)
    img[900:1500, :, :3] = rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)   # zone "dessinee"
    img[200:230, 200:600, :3] = 10                                                # texte dans une bulle blanche
    img[1150:1180, 200:600, :3] = 10                                              # texte sur le dessin
    psd.append(PixelLayer.frompil(Image.fromarray(img, "RGBA"), psd, "Origine", 0, 0)); psd.save(path)
    return path


# ---------------- Mode "bulles blanches" ----------------
def _page_trois_textes():
    """Texte dans une bulle blanche, dans une bulle grise unie, et sur un dessin."""
    rng = np.random.default_rng(5)
    base = np.full((1200, 600, 3), 255, np.uint8)
    base[400:700] = 128                                                   # bulle grise
    base[800:1200] = rng.integers(0, 256, (400, 600, 3), dtype=np.uint8)  # dessin
    m = np.zeros((1200, 600), np.uint8)
    for y in (150, 540, 1000):
        base[y:y + 20, 200:400] = 20; m[y - 5:y + 25, 195:405] = 255
    return base, m


def test_bulles_blanches_ne_garde_que_le_blanc():
    base, m = _page_trois_textes()
    f = M.bulles_blanches(base, m)
    assert np.array_equal(f[:400], m[:400])        # bulle blanche gardee entiere
    assert not f[400:].any()                       # bulle grise et dessin ignores


def test_classer_bulles_blanches_seulement():
    base, m = _page_trois_textes()
    _, (fill, A, nb, zs) = M.classer_bulles(base, m, blanches=True)
    assert nb == 1 and zs == [] and not A[400:].any()
    b = M.finir_bulles(base, (fill, A, nb, zs))
    assert b["count"] == 1 and np.allclose(b["rgb"][b["alpha"] > 0.99], 255)
    # le mode normal n'est pas modifie : la bulle grise est aussi remplie
    assert M.classer_bulles(base, m)[1][2] == 2


def test_api_mode_bulles_sans_ia(client, tmp_path, monkeypatch):
    def interdit(*a, **k):
        raise AssertionError("aucun modele ne doit tourner en mode bulles")
    monkeypatch.setattr(M, "pipe", interdit); monkeypatch.setattr(M, "prepare_zone", interdit)
    monkeypatch.setattr(M, "lama", interdit)
    for mod in (M.modeles, M.remplissage, M.generation):   # aussi les appels internes au moteur
        for nom in ("pipe", "lama", "prepare_zone"):
            if hasattr(mod, nom):
                monkeypatch.setattr(mod, nom, interdit)
    p = _psd_bulle_et_dessin(str(tmp_path / "p.psd"))
    import base64, io
    mk = _masque_png(800, 1600, [190, 190, 610, 240])
    a = Image.open(io.BytesIO(base64.b64decode(mk.split(",", 1)[1]))); ImageDraw.Draw(a).rectangle([190, 1140, 610, 1190], fill=(255, 0, 0, 255))
    b = io.BytesIO(); a.save(b, "PNG"); mk = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    avant = np.array(PSDImage.open(p).composite(force=True).convert("RGB"))
    jid = client.post("/api/generate", json={"path": p, "mask": mk, "qualite": "bulles"}).json()["job"]
    j = _attendre(client, jid)
    assert j["state"] == "fini" and j["nbulles"] == 1 and j["zones"] == []
    assert client.post("/api/apply", json={"job": jid, "choices": {"bulles": 1}}).json()["bulles"] == 1
    comp = np.array(PSDImage.open(p).composite(force=True).convert("RGB"))
    assert (comp[200:230, 200:600] == 255).all()                        # bulle nettoyee
    assert np.array_equal(comp[900:1500], avant[900:1500])              # dessin intact
    assert client.post("/api/generate", json={"path": p, "mask": _masque_png(800, 1600, [190, 1140, 610, 1190]),
                                              "qualite": "bulles"}).status_code == 200


def test_api_detection_bulles_blanches(client, tmp_path, monkeypatch):
    import app
    app.DETECT_CACHE.clear()
    p = _psd_bulle_et_dessin(str(tmp_path / "p.psd"))
    t = np.zeros((1600, 800), np.uint8); t[195:235, 195:605] = 255; t[1145:1185, 195:605] = 255
    tg = np.zeros((1600, 800), np.uint8); tg[1300:1340, 50:150] = 255
    monkeypatch.setattr(M, "detect_text", lambda base, sfx=False, **k: t.copy())
    monkeypatch.setattr(M, "detect_tags", lambda base: (tg.copy(), 1))
    tout = client.post("/api/detect", json={"path": p}).json()
    bul = client.post("/api/detect", json={"path": p, "bulles": True}).json()
    assert tout["zones"] == 2 and tout["tags"] == 1
    assert bul["zones"] == 1 and not bul.get("cache")
    import base64, io
    mk = np.array(Image.open(io.BytesIO(base64.b64decode(bul["mask"].split(",", 1)[1]))).convert("RGBA"))[..., 3] > 10
    assert mk[200:230, 200:600].all() and not mk[900:].any()           # ni texte sur dessin, ni tag
    seul = client.post("/api/detect", json={"path": p, "bulles": True, "texte": False, "tags": False}).json()
    assert seul["zones"] == 1 and seul["mask"] == bul["mask"]          # la case suffit, sans cocher Texte


def test_bulle_degradee_pas_blanche():
    """Bulle blanche juste autour des lettres mais en degrade/texture plus loin (cas reel, indomitable 163 p10)."""
    rng = np.random.default_rng(7)
    base = np.full((600, 600, 3), 255, np.uint8)
    yy = np.arange(600)[:, None]
    deg = np.clip(255 - np.abs(yy - 300) * 0.25, 0, 255) - rng.integers(0, 12, (600, 600))
    base[:] = np.clip(deg, 0, 255).astype(np.uint8)[..., None]
    base[285:300, 250:350] = 255; base[270:315, 240:360] = 255     # halo blanc net autour du texte
    base[290:296, 260:340] = 20
    m = np.zeros((600, 600), np.uint8); m[287:299, 257:343] = 255
    assert not M.bulles_blanches(base, m).any()
    assert M.classer_bulles(base, m, blanches=True)[1][2] == 0
    # modes Rapide/Normal/Max : pas de remplissage uni non plus -> fond simple pour LaMa
    art, (fill, A, nb, zs) = M.classer_bulles(base, m)
    assert nb == 0 and len(zs) == 1 and not art.any()


# ---------------- Detection sur GPU ----------------
def test_affine_egale_batchnorm():
    import torch
    bn = torch.nn.BatchNorm2d(4).eval()
    with torch.no_grad():
        bn.weight.uniform_(0.5, 2); bn.bias.uniform_(-1, 1); bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.5, 2)
    x = torch.randn(2, 4, 8, 8)
    with torch.no_grad():
        assert torch.allclose(bn(x), M._Affine(bn)(x), atol=1e-5)


def _page_texte():
    img = Image.new("RGB", (800, 1200), "white"); d = ImageDraw.Draw(img)
    from PIL import ImageFont
    try:
        f = ImageFont.truetype("arialbd.ttf", 40)
    except OSError:
        f = ImageFont.load_default()
    d.ellipse([100, 100, 700, 500], outline="black", width=6)
    d.text((200, 230), "HELLO THERE,\nHOW ARE YOU?", fill="black", font=f)
    return np.array(img)


def _detect_avec_compteurs(base):
    p = profil.Profil("t", "x"); profil.activer(p)
    try:
        m = M.detect_text(base)
    finally:
        profil.desactiver()
    return m, p.fin().resume()["compteurs"]


def test_langue_des_blocs():
    # lectures reelles de l'OCR : il ne connait pas le coreen, qui sort vide ou en charabia peu sur
    assert M.langue([("ARE", 1.0), ("YOUSURE", 0.97), ("ABOUT THIS?", 1.0)]) == "latin"
    assert M.langue([("NO", 0.99)]) == "latin"
    assert M.langue([("", 0.0), ("？", 0.51)]) == "autre"
    assert M.langue([("斗豆···", 0.64), ("", 0.0)]) == "autre"
    assert M.langue([("IFY", 0.85), ("HO", 0.61), ("", 0.0), ("0", 0.72), ("口", 0.65), ("", 0.0), ("L", 0.3)]) == "autre"
    assert M.langue([]) is None
    assert M.langue([("...", 0.9)]) is None and M.langue([("■", 0.62), ("！", 0.37)]) is None


def _bloc(fond, epais, haut):
    """Page avec trois barres (les "lettres") dans le bloc (100, 100, 200, haut)."""
    base = np.full((600, 720, 3), 255, np.uint8)
    if fond == "dessin":
        base[:] = np.random.default_rng(0).integers(0, 255, (600, 720, 3), np.uint8)
    seg = np.zeros((600, 720), np.float32)
    for x in (110, 170, 230):
        seg[100:100 + haut, x:x + epais] = 1
    base[seg > 0] = 0
    return base, seg


def test_genre_des_blocs():
    from moteur.detection import genre_bloc
    genre = lambda fond, epais, haut, score: genre_bloc(*_bloc(fond, epais, haut), 100, 100, 200, haut, score)[0]
    assert genre("dessin", 20, 120, 0.8)            # SFX dessine
    assert not genre("dessin", 6, 40, 0.8)          # narration sur le dessin
    assert not genre("uni", 20, 120, 0.8)           # cri en grosses lettres dans une bulle
    assert not genre("dessin", 20, 120, 0.95)       # le detecteur est sur : texte ecrit


@pytest.mark.parametrize("cas, attendu", [
    # (lecture OCR, SFX ?), options -> le bloc est-il efface ?
    (("coreen", False), {(): False, ("coreen",): True, ("sfx",): False}),
    (("coreen", True), {(): False, ("coreen",): False, ("sfx",): True}),
    (("latin", False), {(): True, ("coreen",): True, ("sfx",): True}),
    (("liste", False), {(): False, ("coreen",): False, ("sfx",): False}),
])
def test_options_coreen_et_sfx(monkeypatch, cas, attendu):
    """Chaque case a son effet, et un seul : Coreen pour les dialogues, SFX pour les onomatopees."""
    from moteur import detection, modeles
    qui, dessine = cas
    lu = {"coreen": [("", 0.0), ("", 0.0)], "latin": [("HELLO THERE", 0.99)], "liste": [("REDICE STUDIO", 0.99)]}[qui]
    base, seg = _bloc("uni", 8, 40)
    blk = np.array([[[200, 120, 200, 40, 0.8]]], np.float32)
    carte = np.zeros((1, 1, 1024, 1024), np.float32); carte[0, 0, :600, :720] = seg
    monkeypatch.setattr(modeles, "DETECT_GPU", False)
    monkeypatch.setattr(modeles, "detecteur_cpu", lambda: None)
    monkeypatch.setattr(modeles, "passe_detecteur", lambda inp, gpu: (blk, carte))
    monkeypatch.setattr(detection, "lire_bloc", lambda *a: lu)
    monkeypatch.setattr(detection, "ignore_list", lambda: ["redicestudio"])
    if dessine:
        monkeypatch.setattr(detection, "genre_bloc", lambda *a: (True, 0.5))
    for options, efface in attendu.items():
        assert M.detect_text(base, **{o: True for o in options}).any() == efface, (cas, options)


def _detecter_sans_bloc(monkeypatch, base, seg, lu, **options):
    """Le detecteur voit les pixels du texte (seg) mais n'en fait aucun bloc."""
    from moteur import detection, modeles
    H, W = seg.shape
    carte = np.zeros((1, 1, 1024, 1024), np.float32); carte[0, 0, :H, :W] = seg
    monkeypatch.setattr(modeles, "DETECT_GPU", False)
    monkeypatch.setattr(modeles, "detecteur_cpu", lambda: None)
    monkeypatch.setattr(modeles, "passe_detecteur", lambda inp, gpu: (np.zeros((1, 1, 5), np.float32), carte))
    monkeypatch.setattr(detection, "lire_bloc", lambda *a: lu)
    monkeypatch.setattr(detection, "lignes_latines", lambda *a: [])
    return M.detect_text(base, **options).any()


def test_bulle_oubliee_par_le_detecteur(monkeypatch):
    base, seg = _bloc("uni", 8, 40)
    coreen = [("", 0.0), ("", 0.0)]
    assert _detecter_sans_bloc(monkeypatch, base, seg, [("HELLO THERE", 0.99)])
    assert not _detecter_sans_bloc(monkeypatch, base, seg, coreen)
    assert _detecter_sans_bloc(monkeypatch, base, seg, coreen, coreen=True)
    assert not _detecter_sans_bloc(monkeypatch, base, seg * 0.6, coreen, coreen=True)   # pas assez sur : dessin


def test_sfx_oublie_par_le_detecteur(monkeypatch):
    for fond in ("dessin", "uni"):
        base, seg = _bloc(fond, 20, 120)
        assert _detecter_sans_bloc(monkeypatch, base, seg, [], sfx=True), fond
        assert not _detecter_sans_bloc(monkeypatch, base, seg, [], coreen=True), fond


@pytest.mark.parametrize("textes, sfx", [
    (["SHINK"], True), (["PAUSE!"], True), (["TAP", "TAP"], True), (["RRNY", "R", "R"], True), (["CRAC"], True),
    (["SOUND SWORD!"], False), (["IRON", "CROW!"], False), (["RUN!"], False), (["ARRÊTE !"], False),
    (["ATTRIBUTES ARE LOCKED", "AND FIRE."], False), ([], False),
])
def test_onomatopee_latine(textes, sfx):
    from moteur import detection
    assert detection.onomatopee(textes) == sfx


@pytest.mark.parametrize("lu, garde", [("SHINK", True), ("SOUND SWORD", False)])
@pytest.mark.parametrize("score", [0.8, 0.4])
def test_sfx_latin_garde_par_defaut(monkeypatch, lu, garde, score):
    """Un SFX anglais n'est efface que si SFX est coche, qu'il soit lu du premier coup ou a la relecture."""
    from moteur import detection, modeles
    base, seg = _bloc("dessin", 20, 120)
    ys, xs = np.nonzero(seg > 0.3); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    blk = np.array([[[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, score]]], np.float32)
    carte = np.zeros((1, 1, 1024, 1024), np.float32); carte[0, 0, :seg.shape[0], :seg.shape[1]] = seg
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    monkeypatch.setattr(modeles, "DETECT_GPU", False)
    monkeypatch.setattr(modeles, "detecteur_cpu", lambda: None)
    monkeypatch.setattr(modeles, "passe_detecteur", lambda inp, gpu: (blk, carte))
    monkeypatch.setattr(detection, "lire_bloc", lambda *a: [(lu, 0.97)] if score > 0.6 else [("Z", 0.33)])
    monkeypatch.setattr(detection, "lignes_latines", lambda *a: [(quad, lu)])
    monkeypatch.setattr(detection, "ignore_list", lambda: [])
    assert M.detect_text(base).any() != garde
    assert M.detect_text(base, sfx=True).any()


def test_feuillage_pas_pris_pour_un_sfx():
    from moteur import detection
    r = np.random.default_rng(0)
    feuilles = np.where(r.random((200, 200)) < 0.03, 0.5, 0).astype(np.float32)
    assert detection._pixels_epars(feuilles, 0, 0, 200, 200)
    lettres = np.zeros((200, 200), np.float32); lettres[60:140, 40:70] = lettres[110:140, 40:120] = 0.6
    assert not detection._pixels_epars(lettres, 0, 0, 200, 200)
    assert not detection._pixels_epars(np.where(feuilles > 0, 0.9, 0), 0, 0, 200, 200)   # peu de pixels, mais surs


def test_petits_signes_sans_le_bord_de_la_bulle():
    from moteur.detection import _petits_signes
    base, seg = _bloc("uni", 8, 40)
    base[134:138, 246:250] = base[134:138, 258:262] = 0      # deux points a la suite du texte
    base[60:200, 330:334] = 0                                # bord de la bulle
    base[102:106, 322:326] = 0                               # eclat pres du bord, loin des lettres
    out = np.zeros(seg.shape, np.uint8)
    _petits_signes(base, seg, (105, 98, 140, 44), out)
    assert out[134:138, 246:250].all() and out[134:138, 258:262].all()
    assert not out[:, 300:].any()


def test_petits_caracteres_gardes():
    from moteur.detection import _petits_caracteres
    boite = lambda h: (100, 95, 200, h + 10)
    assert _petits_caracteres(_bloc("uni", 5, 18)[1], *boite(18))        # credits
    assert not _petits_caracteres(_bloc("uni", 8, 40)[1], *boite(40))    # dialogue


def test_detection_cpu_si_gpu_occupe():
    with M.GPU_LOCK:   # une generation SDXL tient le GPU : la detection ne l'attend pas
        _, c = _detect_avec_compteurs(_page_texte())
    assert c.get("detection_cpu") == 1 and not M.GPU_LOCK.locked()


@pytest.mark.skipif(not __import__("torch").cuda.is_available() or os.environ.get("CLEAN_DETECT_GPU") == "0", reason="pas de GPU")
def test_detection_gpu_egale_cpu():
    base = _page_texte()
    M.modeles.DETECT_GPU = False      # le reglage vit dans moteur.modeles (moteur n'en a qu'une copie)
    try:
        mc, cc = _detect_avec_compteurs(base)
    finally:
        M.modeles.DETECT_GPU = True
    mg, cg = _detect_avec_compteurs(base)
    assert cc.get("detection_cpu") == 1 and cg.get("detection_gpu") == 1
    assert mc.any() and np.array_equal(mc, mg) and not M.GPU_LOCK.locked()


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


def _page_tag(texte, fond_violet=False):
    """Page synthetique : decor en hachures grises (ou grand aplat violet) et un tag rose translucide
    (icone carree a droite) portant `texte` en blanc. Renvoie (page, masque_texte, cadre du tag)."""
    H, W = 400, 700
    img = np.full((H, W, 3), 200, np.uint8)
    for x in range(-H, W, 14):
        cv2.line(img, (x, 0), (x + H, H), (90, 90, 90), 3)
    if fond_violet:
        img[:] = (150, 60, 170)
    x0, y0, x1, y1 = 120, 180, 470, 232
    if not fond_violet:
        roi = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (0.35 * roi + 0.65 * np.array([225, 40, 150])).astype(np.uint8)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (255, 190, 230), 2)
        cv2.rectangle(img, (x1 - 44, y0 + 8), (x1 - 10, y1 - 8), (255, 220, 240), 2)   # icone
    cv2.putText(img, texte, (x0 + 14, y1 - 14), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    lettres = np.zeros((H, W), np.uint8)
    cv2.putText(lettres, texte, (x0 + 14, y1 - 14), cv2.FONT_HERSHEY_DUPLEX, 1.0, 255, 2, cv2.LINE_AA)
    return img, cv2.dilate(lettres, np.ones((7, 7), np.uint8)), (x0, y0, x1, y1)


def test_tag_couleur_masque_tout_le_cartouche():
    img, t, (x0, y0, x1, y1) = _page_tag("MYSCANS.COM")
    m, n = M.tags_par_couleur(img, t)
    assert n == 1
    assert (m[y0:y1, x0:x1] > 0).mean() > 0.97          # cadre et icone, pas seulement les lettres
    dehors = m.copy(); dehors[y0 - 20:y1 + 20, x0 - 20:x1 + 20] = 0
    assert not dehors.any()


def test_tag_couleur_ignore_texte_ordinaire():
    img, t, _ = _page_tag("HELLO THERE")               # meme cartouche, mais pas un nom de site
    assert M.tags_par_couleur(img, t)[1] == 0
    img, t, _ = _page_tag("MYSCANS.COM", fond_violet=True)   # texte sur un decor violet uni : pas de cadre
    assert M.tags_par_couleur(img, t)[1] == 0
