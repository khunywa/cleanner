"""Garder seulement les lettres d'une zone entouree (moteur/lettres.py et /api/lettres)."""
import base64, io
import cv2
import numpy as np
import pytest
from PIL import Image

from moteur import lettres


@pytest.fixture
def sans_detecteur(monkeypatch):
    monkeypatch.setattr(lettres, "_detecteur", lambda rgb: np.zeros(rgb.shape[:2], np.float32))


def _page(contour=0):
    """Decor contraste (rayures larges) avec un mot blanc ; renvoie page, zone entouree, lettres."""
    a = np.full((300, 500, 3), (70, 110, 90), np.uint8)
    for x in range(0, 500, 90):
        cv2.line(a, (x, 0), (x + 120, 300), (120, 60, 50), 22)
    lettre = np.zeros((300, 500), np.uint8)
    cv2.putText(lettre, "BOOM", (130, 175), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 9)
    if contour:
        a[cv2.dilate(lettre, np.ones((2 * contour + 1,) * 2, np.uint8)) > 0] = (5, 5, 5)
    a[lettre > 0] = (255, 255, 255)
    zone = np.zeros((300, 500), np.uint8); cv2.rectangle(zone, (100, 85), (400, 205), 255, -1)
    return a, zone, lettre > 0


@pytest.mark.parametrize("contour", [0, 5])
def test_garde_les_lettres_et_leur_contour(sans_detecteur, contour):
    a, zone, lettre = _page(contour)
    m, rates = lettres.affiner(a, zone)
    voulu = cv2.dilate(lettre.astype(np.uint8), np.ones((2 * contour + 1,) * 2, np.uint8)) > 0
    assert rates == 0
    assert m[voulu].min() == 255                        # tout le texte est pris, contour compris
    assert (m > 0).sum() < 0.75 * (zone > 0).sum()      # une bonne part du decor est epargnee
    assert not m[zone == 0].any()                       # rien en dehors de ce qui est entoure


def test_zone_entiere_si_aucune_lettre(sans_detecteur):
    a = np.full((200, 300, 3), 128, np.uint8); zone = np.zeros((200, 300), np.uint8); zone[50:150, 50:250] = 255
    m, rates = lettres.affiner(a, zone)
    assert rates == 1 and np.array_equal(m, zone)


def test_api_lettres(sans_detecteur, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import app
    a, zone, lettre = _page(); f = tmp_path / "p.psd"; f.write_bytes(b"x")
    monkeypatch.setattr(app, "get_doc", lambda p: {"base": a})
    z = np.zeros((120, 300, 4), np.uint8); z[..., 3] = 255; b = io.BytesIO(); Image.fromarray(z).save(b, "PNG")
    png = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    c = TestClient(app.app); q = {"path": str(f), "x": 100, "y": 85, "zone": png}
    r = c.post("/api/lettres", json=q).json()
    m = np.array(Image.open(io.BytesIO(base64.b64decode(r["mask"].split(",")[1]))))[..., 3]
    assert r["rates"] == 0 and m.shape == (120, 300) and m[lettre[85:205, 100:400]].min() == 255
    assert c.post("/api/lettres", json=q | {"x": 300}).status_code == 400      # depasse de la page
    assert c.post("/api/lettres", json=q | {"zone": "x"}).status_code == 400
    assert c.post("/api/lettres", json=q | {"path": "C:/n/existe/pas.psd"}).status_code == 404


def _mot_vu_par_le_bord(H=400, W=720):
    """Grosses lettres roses a contour blanc sur un decor raye, dont le detecteur n'a vu que le bord."""
    base = np.zeros((H, W, 3), np.uint8); base[:] = (60, 40, 35); base[::6] = (75, 52, 46)
    plein = np.zeros((H, W), np.uint8)
    for x in (120, 280, 440):
        cv2.rectangle(plein, (x, 120), (x + 34, 280), 1, -1); cv2.rectangle(plein, (x, 246), (x + 110, 280), 1, -1)
    contour = cv2.dilate(plein, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    base[contour > 0] = 255; base[plein > 0] = (250, 170, 200)
    vus = contour - cv2.erode(plein, np.ones((9, 9), np.uint8))
    vus[250:, 480:] = 0          # un bout de la derniere lettre n'est pas vu du tout
    return base, plein, contour, vus


def test_completer_remplit_les_grosses_lettres():
    base, plein, contour, vus = _mot_vu_par_le_bord()
    m = lettres.completer(base, vus)
    assert vus[plein > 0].mean() < 0.6 and m[plein > 0].mean() > 0.99
    loin = cv2.dilate(contour, np.ones((25, 25), np.uint8)) == 0
    assert not m[loin].any()                       # rien du decor
    assert (m >= vus).all()                        # et rien n'est retire


def test_completer_respecte_les_blocs_refuses():
    base, plein, _, vus = _mot_vu_par_le_bord()
    interdit = np.zeros_like(vus, bool); interdit[:, 430:] = True
    m = lettres.completer(base, vus, interdit)
    assert (m[interdit] == vus[interdit]).all() and m[:, :420][plein[:, :420] > 0].mean() > 0.99


def test_completer_laisse_les_petites_lettres():
    base = np.full((200, 720, 3), 255, np.uint8); cv2.putText(base, "HELLO THERE", (100, 100), 0, 1, (0, 0, 0), 3)
    vus = (base[..., 0] < 128).astype(np.uint8)
    assert (lettres.completer(base, vus) == vus).all()
