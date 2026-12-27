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
