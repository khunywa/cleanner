"""Tags de sites (Asura...) : trouves a toutes les tailles, masques a leur forme, sans effacer le decor autour."""
import os
import cv2
import numpy as np
import pytest

import moteur as M
from moteur import remplissage, tags as G

MODELES = sorted(f for f in os.listdir(M.TAGS_DIR) if f.endswith(".png"))


def _decor(H=1200, W=720, graine=1):
    b = np.random.default_rng(graine).integers(0, 256, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(b, (W, H), interpolation=cv2.INTER_CUBIC)


def _coller(b, f, L, x, y, op=1.0):
    """Colle le modele f, large de L px, translucide ; renvoie la vraie forme du tag."""
    T = cv2.imread(os.path.join(M.TAGS_DIR, f), cv2.IMREAD_UNCHANGED); k = L / T.shape[1]
    t = cv2.resize(T, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); h, w = t.shape[:2]
    a = t[..., 3:] / 255 * op; b[y:y + h, x:x + w] = b[y:y + h, x:x + w] * (1 - a) + t[..., 2::-1] * a
    v = np.zeros(b.shape[:2], bool); v[y:y + h, x:x + w] = t[..., 3] > 127
    return v


@pytest.mark.parametrize("f", MODELES)
@pytest.mark.parametrize("L,op", [(170, 1), (233, .75), (385, .7)])
def test_toutes_tailles_et_forme(f, L, op):
    b = _decor(); v = _coller(b, f, L, 200, 500, op)
    m, n = M.detect_tags(b)
    assert n == 1
    assert (m[v] > 0).mean() > 0.98                          # tout le tag
    assert ((m > 0) & ~v).sum() < 0.3 * v.sum()              # presque rien du decor (avant : la moitie du tag en plus)


def test_plusieurs_tags_grande_page_et_page_sans_tag():
    b = _decor(2600, 1600); assert M.detect_tags(b)[1] == 0
    v = _coller(b, MODELES[0], 600, 100, 300) | _coller(b, MODELES[1], 560, 900, 330) | _coller(b, MODELES[2], 300, 700, 2000)
    m, n = M.detect_tags(b)
    assert n == 3 and (m[v] > 0).mean() > 0.98


def test_png_sans_transparence(tmp_path, monkeypatch):
    """Un modele ajoute sans transparence marche comme avant : tout son rectangle."""
    T = cv2.imread(os.path.join(M.TAGS_DIR, MODELES[1])); cv2.imwrite(str(tmp_path / "x.png"), T)
    monkeypatch.setattr(G, "TAGS_DIR", str(tmp_path))
    b = _decor(); b[400:400 + T.shape[0], 100:100 + T.shape[1]] = T[..., ::-1]
    m, n = M.detect_tags(b)
    assert n == 1 and (m[400:400 + T.shape[0], 100:100 + T.shape[1]] > 0).mean() > 0.97


def test_nettoyage_garde_la_forme(monkeypatch):
    """Le masque d'un tag n'est pas elargi au moment de recoller ; un texte peint a cote l'est toujours."""
    b = _decor(); v = _coller(b, MODELES[1], 300, 200, 500); m, _ = M.detect_tags(b)
    m[575:595, 250:300] = 255
    vus = []
    monkeypatch.setattr(remplissage.modeles, "lama", lambda: lambda im, cm: (vus.append(np.array(cm)), im)[1])
    z = M.zones(m); assert len(z) == 1
    x0, y0, c, _ = z[0]; _, cm, alpha, _ = remplissage.prepare_zone(b, z[0])
    A = np.zeros(b.shape[:2], np.float32); A[y0:y0 + c, x0:x0 + c] = alpha
    assert (A[v] > 0.9).mean() > 0.98
    pres = A[480:560] > 0.1; assert (pres & ~v[480:560]).sum() < 0.45 * v.sum()
    assert A[572:598, 247:303].min() > 0.4                   # le texte garde sa marge
    assert (cm > 0).sum() > (m > 0).sum()                    # l'IA, elle, ne voit pas le bord du tag


def test_masque_peint_loin_du_tag(monkeypatch):
    """Un tag present dans la zone mais pas dans le masque n'est pas touche."""
    b = _decor(); _coller(b, MODELES[1], 300, 200, 500)
    cm = np.zeros((512, 512), np.uint8); cm[20:40, 20:200] = 255
    assert remplissage._tags_exacts(b[400:912, 100:612], cm) is None
