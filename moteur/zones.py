"""Decoupage du masque en zones carrees pour SDXL, et preparation de chaque zone (LaMa efface le texte pour donner
un point de depart propre a SDXL)."""
import threading
import numpy as np, cv2
from PIL import Image
from scipy import ndimage
from profil import etape
from . import modeles


def zones(mask):
    """Decoupe le masque en zones; renvoie [(x0, y0, cote, masque_de_la_zone_recadre)]."""
    H, W = mask.shape
    lab, n = ndimage.label(cv2.dilate(mask, np.ones((61, 61), np.uint8)))
    out = []
    # un bloc plus haut qu'une zone est decoupe en bandes : sinon son haut et son bas sortiraient du carre
    bande = min(1024, W, H) - min(160, min(1024, W, H) // 3)  # marge autour du bloc
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        Y0, Y1 = sl[0].start, sl[0].stop
        for ya in range(Y0, Y1, bande):
            yb = min(ya + bande, Y1)
            sub = (lab[ya:yb] == i)
            if not sub.any():
                continue
            ys, xs = np.nonzero(sub)
            y0, y1, x0, x1 = ya + ys.min(), ya + ys.max() + 1, xs.min(), xs.max() + 1
            side = min(max(y1 - y0, x1 - x0) + 160, 1024, W, H)
            side = int(max(side, min(512, W, H)))   # int Python (pas numpy) : les zones partent en JSON vers la page
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            zx = int(np.clip(cx - side // 2, 0, W - side)); zy = int(np.clip(cy - side // 2, 0, H - side))
            # tout le bloc present dans le carre est masque (pas seulement la bande) : sinon LaMa voit une demi-ligne
            # de texte au bord de la bande et la recopie ; les bandes voisines se recouvrent, ce n'est pas un probleme
            own = np.where(lab[zy:zy + side, zx:zx + side] == i, mask[zy:zy + side, zx:zx + side], 0).astype(np.uint8)
            if own.any():
                out.append((zx, zy, side, own))
    return out


_lama_lock = threading.Lock()


def _fondu_bords(alpha, cm, base, x0, y0, side, marge=64):
    """Zone d'un bloc decoupe en bandes : le texte continue au-dela du bord du carre. L'alpha y est fondu sur
    `marge` px pour que les bandes voisines (qui se recouvrent) se melangent sans couture. Jamais sur un bord de
    page, ou le texte s'arrete vraiment."""
    H, W = base.shape[:2]; r = np.linspace(0, 1, marge, dtype=np.float32); f = np.ones_like(alpha)
    if y0 > 0 and cm[:8].any(): f[:marge] *= r[:, None]
    if y0 + side < H and cm[-8:].any(): f[-marge:] *= r[::-1, None]
    if x0 > 0 and cm[:, :8].any(): f[:, :marge] *= r[None, :]
    if x0 + side < W and cm[:, -8:].any(): f[:, -marge:] *= r[None, ::-1]
    return alpha * f


def prepare_zone(base, zone, zi=None):
    """Partie processeur (LaMa) : pre-remplit la zone. Peut tourner pendant que le GPU travaille
    sur la zone precedente."""
    x0, y0, side, cm = zone
    with etape("crops", zone=zi):
        crop = base[y0:y0 + side, x0:x0 + side].copy()  # copie : ne garde pas toute la page en memoire
        cm = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        alpha = cv2.GaussianBlur(cv2.dilate(cm, np.ones((7, 7), np.uint8)).astype(np.float32) / 255, (0, 0), 3)
        alpha = _fondu_bords(alpha, cm, base, x0, y0, side)
    with _lama_lock:
        l = modeles.lama()
        with etape("lama", zone=zi):
            pre = np.array(l(Image.fromarray(crop), Image.fromarray(cm)))[:side, :side]
    return crop, cm, alpha, pre
