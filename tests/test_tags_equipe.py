"""Tags de la team poses sur la page : un calque chacun, relus et deplacables, jamais dans l'image a nettoyer."""
import base64, io
import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage

import moteur as M
from test_moteur import make_psd


def _tag(w=60, h=30, c=(255, 0, 0)):
    a = np.zeros((h, w, 4), np.uint8); a[5:-5, 5:-5] = (*c, 255); a[h // 2, 10:20, 3] = 128
    return Image.fromarray(a, "RGBA")


def _url(im):
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


@pytest.fixture
def page(tmp_path):
    p = str(tmp_path / "p.psd"); make_psd(p)
    return p


def test_un_calque_par_tag(page):
    base0, _ = M.load(page)
    autres = [l.name for l in PSDImage.open(page)]
    t1, t2 = _tag(), _tag(40, 40, (0, 0, 255))
    M.ecrire_tags(page, [("Ma team", t1, 100, 200), ("Été", t2, -10, 380)])      # le 2e depasse de la page
    psd = PSDImage.open(page)
    assert [l.name for l in psd] == autres + ["Tag équipe - Ma team", "Tag équipe - Été"]
    assert psd[-1].bbox == (-10, 380, 30, 420) and not psd[-1].has_mask()          # vraie transparence, pas un masque
    noms, tags = M.calques(page)
    assert [n["nom"] for n in noms] == autres[::-1]
    assert [(n, x, y) for n, _, x, y in tags] == [("Ma team", 100, 200), ("Été", -10, 380)]
    a, b = np.array(tags[0][1]), np.array(t1)
    assert np.array_equal(a[..., 3], b[..., 3]) and np.array_equal(a[b[..., 3] > 0], b[b[..., 3] > 0])
    assert np.array_equal(M.load(page)[0], base0)                                  # absents de l'image a nettoyer
    vu = np.array(psd.composite(force=True).convert("RGB"))
    assert tuple(vu[208, 120]) == (255, 0, 0) and tuple(vu[201, 101]) == tuple(base0[201, 101])


def test_deplacer_et_enlever(page):
    avant = [l.name for l in PSDImage.open(page)]
    M.ecrire_tags(page, [("a", _tag(), 10, 10)]); M.ecrire_tags(page, [("a", _tag(), 50, 60)])
    assert [(x, y) for _, _, x, y in M.calques(page)[1]] == [(50, 60)]
    M.ecrire_tags(page, [])
    assert [l.name for l in PSDImage.open(page)] == avant


def test_nettoyer_ne_touche_pas_aux_tags(page):
    M.ecrire_tags(page, [("a", _tag(), 40, 40)])
    M.apply_patches(page, [(30, 30, np.full((50, 90, 3), 9, np.float32), np.ones((50, 90), np.float32))])
    noms = [l.name for l in PSDImage.open(page)]
    assert noms[-1] == "Tag équipe - a"                                            # toujours au-dessus du resultat
    assert np.array_equal(np.array(M.calques(page)[1][0][1])[..., 3], np.array(_tag())[..., 3])
    assert (M.load(page)[0][45, 60] == 9).all()                                     # le texte sous le tag est nettoye


def test_api_tags(page, tmp_path):
    from fastapi.testclient import TestClient
    import app
    c = TestClient(app.app); t = {"nom": "x\n", "png": _url(_tag()), "x": 20, "y": 30, "w": 120, "h": 60}
    d = tmp_path / "sortie"; d.mkdir()
    r = c.post("/api/tags", json={"path": page, "tags": [t, t | {"x": 9999}], "dest": str(d)}).json()
    assert r["tags"] == 1 and M.calques(r["copie"])[1][0][1].size == (120, 60)      # hors page : ignore ; taille voulue
    o = c.post("/api/open", json={"path": page}).json()
    assert [(q["nom"], q["x"], q["y"], q["w"], q["h"]) for q in o["tags"]] == [("x", 20, 30, 120, 60)]
    assert o["calques"][-1]["nom"] == "Origine"
    for mauvais in (t | {"w": 0}, t | {"png": "x"}, t | {"w": 10 ** 6}):
        assert c.post("/api/tags", json={"path": page, "tags": [mauvais]}).status_code == 400
    assert c.post("/api/tags", json={"path": page, "tags": [], "dest": "Z:/n/existe/pas"}).status_code == 400
    assert c.post("/api/tags", json={"path": "C:/n/existe/pas.psd", "tags": []}).status_code == 404
    assert len(M.calques(page)[1]) == 1                                             # une erreur ne change rien au PSD


def test_mes_tags(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app
    monkeypatch.setattr(app, "MES_TAGS", str(tmp_path / "tags")); c = TestClient(app.app)
    assert c.get("/api/mes_tags").json() == []
    b = io.BytesIO(); _tag().save(b, "PNG"); png = b.getvalue()
    noms = [c.put("/api/mes_tags", params={"nom": n}, content=png).json()["fichier"] for n in ("Ma team.png", "ma team.png", "../../x.png")]
    assert noms[:2] == ["Ma team.png", "ma team (2).png"] and "/" not in noms[2]    # rien d'ecrase, rien hors du dossier
    assert sorted(p.name for p in (tmp_path / "tags").iterdir()) == sorted(noms) and not list(tmp_path.glob("x*"))
    assert c.get("/api/mes_tags/Ma team.png").content == png
    assert c.get("/api/mes_tags/..%2f..%2fapp.py").status_code == 404
    assert c.put("/api/mes_tags", params={"nom": "a.png"}, content=b"pas une image").status_code == 400


def test_api_tag_tourne(page):
    from fastapi.testclient import TestClient
    import app
    c = TestClient(app.app); im = Image.new("RGBA", (60, 30), (255, 0, 0, 255)); im.paste((0, 0, 255, 255), (0, 0, 30, 30))
    t = {"nom": "x", "png": _url(im), "x": 100, "y": 100, "w": 60, "h": 30}
    lire = lambda **k: (c.post("/api/tags", json={"path": page, "tags": [t | k]}), M.calques(page)[1][0])[1]
    _, a, x, y = lire(angle=90)                                                     # sens horaire : la gauche passe en haut
    assert a.size == (30, 60) and (x, y) == (115, 85)
    assert a.getpixel((15, 10)) == (0, 0, 255, 255) and a.getpixel((15, 50)) == (255, 0, 0, 255)
    _, a, x, y = lire(angle=30); b = np.array(a)
    assert abs(x + a.width / 2 - 130) <= 1 and abs(y + a.height / 2 - 115) <= 1      # le centre ne bouge pas
    bord = b[(b[..., 3] > 20) & (b[..., 3] < 235)]
    assert len(bord) and (bord[:, 0].astype(int) + bord[:, 2] > 225).all()          # pas de lisere sombre


def test_fenetre_sans_onglets(monkeypatch):
    import app
    vus = []
    monkeypatch.setattr(app.subprocess, "Popen", lambda a: vus.append(a)); monkeypatch.setattr(app.webbrowser, "open", vus.append)
    monkeypatch.delenv("CLEAN_ONGLET", raising=False)
    monkeypatch.setattr(app, "_navigateur", lambda: "C:/chrome.exe"); app.ouvrir_fenetre("http://x")
    monkeypatch.setattr(app, "_navigateur", lambda: None); app.ouvrir_fenetre("http://x")
    monkeypatch.setattr(app, "_navigateur", lambda: "C:/chrome.exe"); monkeypatch.setenv("CLEAN_ONGLET", "1"); app.ouvrir_fenetre("http://x")
    assert vus == [["C:/chrome.exe", "--app=http://x"], "http://x", "http://x"]


def test_navigateur_par_defaut(monkeypatch, tmp_path):
    import sys, types, contextlib
    import app
    exes = {n: str(tmp_path / n) for n in ("chrome.exe", "msedge.exe")}
    for p in exes.values(): open(p, "w").close()
    etat = {"defaut": "MSEdgeHTM"}
    @contextlib.contextmanager
    def ouvrir(racine, cle): yield cle
    def lire(cle, nom):
        if cle.endswith("UserChoice"): return etat["defaut"], 1
        exe = cle.rsplit("\\", 1)[1]
        if exe not in exes: raise OSError
        return exes[exe], 1
    monkeypatch.setitem(sys.modules, "winreg", types.SimpleNamespace(OpenKey=ouvrir, QueryValueEx=lire, HKEY_CURRENT_USER=1, HKEY_LOCAL_MACHINE=2))
    assert app._navigateur() == exes["msedge.exe"]
    etat["defaut"] = "FirefoxURL-308"; assert app._navigateur() == exes["chrome.exe"]
    exes.clear(); assert app._navigateur() is None


def test_place_du_tag_du_site(tmp_path, monkeypatch):
    """L'emplacement du tag Asura est retrouve meme apres nettoyage, et un tag de la team ne le fausse pas."""
    from fastapi.testclient import TestClient
    from psd_tools.api.layers import PixelLayer
    import app
    T = Image.open(f"{M.TAGS_DIR}/asurascans_v2.png").convert("RGB")
    rng = np.random.default_rng(0); page = Image.fromarray(rng.integers(200, 255, (900, 720, 3), np.uint8)); page.paste(T, (150, 600))
    psd = PSDImage.new("RGB", page.size); psd.append(PixelLayer.frompil(page, psd, "Origine", 0, 0)); p = str(tmp_path / "p.psd"); psd.save(p)
    c = TestClient(app.app); app.PLACES.clear(); lire = lambda: c.post("/api/places_tags", json={"path": p}).json()
    avant = lire()
    assert len(avant) == 1
    a = avant[0]; assert abs(a["x"] + a["w"] / 2 - 305) <= 2 and abs(a["y"] + a["h"] / 2 - 627.5) <= 2
    M.apply_patches(p, [(100, 560, np.full((420, 420, 3), 230, np.float32)[:340], np.ones((340, 420), np.float32))])
    assert M.detect_tags(M.load(p)[0])[1] == 0                                      # bien nettoye
    M.ecrire_tags(p, [("w", _tag(), 160, 610)])
    app.PLACES.clear(); assert lire() == avant                                      # appli relancee : retrouve dans le PSD
    monkeypatch.setattr(M, "detect_tags", None); assert lire() == avant             # deuxieme fois : deja connu
    assert c.post("/api/places_tags", json={"path": "C:/n/existe/pas.psd"}).status_code == 404


def test_page_tags(page, monkeypatch):
    """Un tag sur tout le chapitre : taille, tags deja la et place du tag de site, sans lancer la detection du texte."""
    from fastapi.testclient import TestClient
    import app
    monkeypatch.setattr(M, "detect_text", None); app.PLACES.clear(); c = TestClient(app.app)
    M.ecrire_tags(page, [("w", _tag(), 5, 6)])
    r = c.post("/api/page_tags", json={"path": page}).json(); H, W = M.load(page)[0].shape[:2]
    assert (r["w"], r["h"], r["places"]) == (W, H, []) and [(t["nom"], t["x"], t["y"]) for t in r["tags"]] == [("w", 5, 6)]
    assert not app.PLACES                                                           # recherche partielle : pas retenue comme « rien »
    app.PLACES[app._empreinte(M.origine(page))] = [{"x": 1, "y": 2, "w": 3, "h": 4}]
    assert c.post("/api/page_tags", json={"path": page}).json()["places"] == [{"x": 1, "y": 2, "w": 3, "h": 4}]
    assert c.post("/api/page_tags", json={"path": "C:/n/existe/pas.psd"}).status_code == 404
