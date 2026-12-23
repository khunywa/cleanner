"""Tags et filigranes de sites : par image modele (models/tags/*.png) et par couleur du cartouche."""
import os, re
import numpy as np, cv2
from scipy import ndimage
from profil import etape
from . import modeles
from .modeles import TAGS_DIR


def detect_tags(base, seuil=0.6):
    """Cherche les tags/filigranes de sites (images modeles dans models/tags/*.png) et renvoie
    (masque uint8, nombre trouve). Ajoute un PNG dans ce dossier pour reconnaitre un autre tag."""
    with etape("tags"):
        return _detect_tags(base, seuil)


def _detect_tags(base, seuil):
    H, W = base.shape[:2]
    m = np.zeros((H, W), np.uint8); n = 0
    if not os.path.isdir(TAGS_DIR):
        return m, 0
    img = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    # recherche grossiere a mi-resolution (4x moins de calcul) : elle ne sert qu'a trouver des zones
    # candidates, avec un seuil volontairement bas. Le score y est ensuite recalcule EXACTEMENT a pleine
    # resolution, et la selection finale reste l'algorithme d'origine avec le seuil d'origine.
    small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    for f in sorted(os.listdir(TAGS_DIR)):
        T = cv2.imdecode(np.fromfile(os.path.join(TAGS_DIR, f), np.uint8), cv2.IMREAD_COLOR) \
            if f.lower().endswith((".png", ".jpg")) else None
        if T is None:
            continue
        for s in (0.8, 0.9, 1.0, 1.1, 1.25):
            tt = cv2.resize(T, None, fx=s, fy=s)
            th, tw = tt.shape[:2]
            if th > H or tw > W:
                continue
            r = _scores_tag(img, small, tt, seuil)
            while True:
                _, mv, _, (x, y) = cv2.minMaxLoc(r)
                if mv < seuil:
                    break
                if not m[y + th // 2, x + tw // 2]:
                    m[max(y - 4, 0):y + th + 4, max(x - 4, 0):x + tw + 4] = 255; n += 1
                r[max(0, y - th):y + th, max(0, x - tw):x + tw] = -1
    return m, n


TAG_SEUIL_GROSSIER = 0.35   # bien plus bas que le seuil final (0.6) : ne sert qu'a ne rater aucun candidat
TAG_MARGE = 8               # pixels (pleine resolution) autour de chaque candidat grossier


def _scores_tag(img, small, tt, seuil):
    """Carte des scores TM_CCOEFF_NORMED a pleine resolution, calculee exactement mais seulement autour des
    candidats de la recherche a mi-resolution (ailleurs : -1, donc jamais retenu)."""
    H, W = img.shape[:2]; th, tw = tt.shape[:2]
    r = np.full((H - th + 1, W - tw + 1), -1.0, np.float32)
    ts = cv2.resize(tt, (max(1, tw // 2), max(1, th // 2)), interpolation=cv2.INTER_AREA)
    if ts.shape[0] > small.shape[0] or ts.shape[1] > small.shape[1] or min(ts.shape[:2]) < 4:
        return cv2.matchTemplate(img, tt, cv2.TM_CCOEFF_NORMED)   # trop petit pour la mi-resolution
    rc = cv2.matchTemplate(small, ts, cv2.TM_CCOEFF_NORMED)
    cand = (rc >= min(TAG_SEUIL_GROSSIER, seuil)).astype(np.uint8)
    if not cand.any():
        return r
    lab, _ = ndimage.label(cand)
    for sl in ndimage.find_objects(lab):
        y0 = max(sl[0].start * 2 - TAG_MARGE, 0); y1 = min(sl[0].stop * 2 + TAG_MARGE, r.shape[0])
        x0 = max(sl[1].start * 2 - TAG_MARGE, 0); x1 = min(sl[1].stop * 2 + TAG_MARGE, r.shape[1])
        r[y0:y1, x0:x1] = cv2.matchTemplate(img[y0:y1 + th - 1, x0:x1 + tw - 1], tt, cv2.TM_CCOEFF_NORMED)
    return r


TAG_SITE = re.compile(r"scan|toon|manga|\.\s*(com|org|net|io|gg|to|me|cc|co|xyz|lol|fr|site|app)\b", re.I)
TAG_TEINTE_MIN = 0.25  # part du fond du texte (hors lettres) dans une meme teinte saturee : cartouche colore
TAG_SAT_MIN = 40      # tag translucide sur fond clair : saturation ~75
TAG_CONTRASTE = 12    # ecart de teinte (R-V, B-V) colonne du tag / decor dessus-dessous : tag >= 16, decor <= 10
TAG_DEHORS_MAX = 0.3   # part de cette teinte juste autour du cartouche : au-dela, c'est le dessin qui est colore


def tags_par_couleur(base, texte, deja=None):
    """Tags de sites que les modeles d'image ne reconnaissent pas (autre version, transparence, autre
    couleur) : une ligne de texte detectee, lue par l'OCR comme un nom de site (scan, .com...), posee sur
    un cartouche d'une seule teinte saturee qui s'arrete net autour d'elle. On masque alors tout le
    cartouche (cadre, icone, lueur) et pas seulement les lettres. Renvoie (masque uint8, nombre)."""
    with etape("tags"):
        return _tags_par_couleur(base, texte, deja)


def _tags_par_couleur(base, texte, deja):
    H, W = base.shape[:2]
    m = np.zeros((H, W), np.uint8); n = 0
    if texte is None or not texte.any():
        return m, 0
    k, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((texte > 0).astype(np.uint8), np.ones((9, 9), np.uint8)))
    for i in range(1, k):
        x, y, w, h, _ = (int(v) for v in st[i])
        if not (12 <= h <= 120 and w >= 2.5 * h):        # une seule ligne, en longueur
            continue
        if deja is not None and deja[y + h // 2, x + w // 2]:
            continue
        r = _cartouche(base, texte, x, y, w, h)
        if r is None or m[y + h // 2, x + w // 2]:
            continue
        x0, y0, x1, y1 = r
        p = y1 - y0   # l'OCR lit mal un texte colle au bord de l'image : on lui laisse de la marge
        res, _ = modeles.ocr()(cv2.cvtColor(base[max(y0 - p, 0):y1 + p, max(x0 - p, 0):x1 + p], cv2.COLOR_RGB2BGR))
        if not any(TAG_SITE.search(t.replace(" ", "")) for _, t, c in res or [] if float(c) >= 0.5):
            continue
        e = max(6, (y1 - y0) // 4)   # marge : bord clair du cadre et lueur autour
        m[max(y0 - e, 0):y1 + e, max(x0 - e, 0):x1 + e] = 255; n += 1
    return m, n


def _cartouche(base, texte, x, y, w, h, raison=None):
    """Cadre (x0, y0, x1, y1) du cartouche colore sous la ligne de texte, ou None."""
    def non(r):
        if raison is not None:
            raison.append(r)
    H, W = base.shape[:2]
    py, px = 2 * h + 20, int(0.5 * w) + 30
    Y0, Y1, X0, X1 = max(y - py, 0), min(y + h + py, H), max(x - px, 0), min(x + w + px, W)
    hsv = cv2.cvtColor(base[Y0:Y1, X0:X1], cv2.COLOR_RGB2HSV).astype(np.int16)
    sat = (hsv[..., 1] > TAG_SAT_MIN) & (hsv[..., 2] > 60)   # > 60 : pas les ombres violacees du decor
    ty, tx = y - Y0, x - X0
    fond = np.zeros(sat.shape, bool); fond[ty:ty + h, tx:tx + w] = True
    # les lettres (blanches ou pales) ne sont pas saturees : elles sortent d'elles-memes du calcul de teinte
    hist = np.bincount(hsv[..., 0][fond & sat] // 4, minlength=45)
    if hist.sum() == 0:
        return non("gris")
    c = int(np.argmax(np.convolve(np.r_[hist[-1], hist, hist[0]], [1, 1, 1], "valid"))) * 4 + 2
    d = np.abs(hsv[..., 0] - c); d = np.minimum(d, 180 - d)
    teinte = sat & (d <= 9)   # etroit : un tag violet pose sur un ciel bleu (teintes 130 / 112) s'en distingue
    if (teinte & fond).sum() < TAG_TEINTE_MIN * fond.sum():
        return non("teinte %.2f" % ((teinte & fond).sum() / fond.sum()))
    # cadre = plus grand bloc de lignes, puis de colonnes, ou domine la teinte, autour du texte. Deux tours :
    # la boite du detecteur deborde souvent du cartouche, et l'icone du site (pale) coupe la teinte par
    # endroits, d'ou les trous courts enjambes en largeur
    x0, x1, y0, y1 = tx, tx + w - 1, ty, ty + h - 1
    saut = max(4, h // 3)
    lettres = (texte[Y0:Y1, X0:X1] > 0) & fond    # lettres de cette ligne : blanches, mais dans le cadre
    plein = teinte | lettres
    for _ in range(2):
        lig = plein[:, x0:x1 + 1].mean(1) > 0.5
        y0, y1 = _plage(lig, (y0 + y1) // 2, 2)
        if y0 is None:
            return non("lignes")
        col = _colonnes_tag(base[Y0:Y1, X0:X1], teinte, y0, y1)
        x0, x1 = _plage(col, tx + w // 2, saut)
        if x0 is None:
            return non("colonnes")
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bh > 2.5 * h + 20 or bw > 1.8 * w + 40 or bw < 0.8 * w:
        return non("taille %dx%d" % (bw, bh))
    anneau = np.zeros(sat.shape, bool)
    anneau[max(y0 - 16, 0):y1 + 17, max(x0 - 16, 0):x1 + 17] = True
    anneau[y0:y1 + 1, x0:x1 + 1] = False
    if anneau.any() and teinte[anneau].mean() > TAG_DEHORS_MAX:
        return non("dehors %.2f" % teinte[anneau].mean())
    return x0 + X0, y0 + Y0, x1 + 1 + X0, y1 + 1 + Y0


def _colonnes_tag(reg, teinte, y0, y1):
    """Colonnes couvertes par le cartouche : un tag (meme translucide) teinte le decor qu'il recouvre,
    donc chaque colonne y differe nettement (en couleur) des bandes juste au-dessus ET juste au-dessous.
    Plus fiable que la teinte quand le tag passe sur un decor de couleurs differentes (icone comprise)."""
    if y0 < 14 or y1 + 14 >= reg.shape[0] or y1 - y0 < 8:
        return teinte[y0:y1 + 1].mean(0) > 0.3
    r = reg.astype(np.int16); m = max(2, (y1 - y0) // 6)
    r = np.stack([r[..., 0] - r[..., 1], r[..., 2] - r[..., 1]], -1)   # teinte seule : un decor en
    dedans = r[y0 + m:y1 + 1 - m].mean(0)                               # hachures grises ne compte pas
    haut, bas = r[y0 - 14:y0 - 8].mean(0), r[y1 + 9:y1 + 15].mean(0)
    return np.minimum(np.abs(dedans - haut).sum(1), np.abs(dedans - bas).sum(1)) > TAG_CONTRASTE


def _plage(v, centre, saut):
    """Plus longue suite de True de v (trous de moins de `saut` enjambes) qui touche le centre ou en est
    la plus proche ; (debut, fin) inclus, ou (None, None)."""
    v = v.copy()
    if saut > 1:
        f = np.r_[False, v, False]
        idx = np.nonzero(np.diff(f.astype(np.int8)))[0]
        deb, fin = idx[0::2], idx[1::2]
        for a, b in zip(fin[:-1], deb[1:]):
            if b - a < saut:
                v[a:b] = True
    f = np.r_[False, v, False]
    idx = np.nonzero(np.diff(f.astype(np.int8)))[0]
    if not len(idx):
        return None, None
    deb, fin = idx[0::2], idx[1::2] - 1
    dist = np.where((deb <= centre) & (fin >= centre), 0, np.minimum(abs(deb - centre), abs(fin - centre)))
    j = int(np.argmin(dist - 1e-6 * (fin - deb)))
    if dist[j] > 6:
        return None, None
    return int(deb[j]), int(fin[j])
