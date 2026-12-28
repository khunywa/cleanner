"""Tags et filigranes de sites : par image modele (models/tags/*.png) et par couleur du cartouche."""
import os, re
import numpy as np, cv2
from scipy import ndimage
from profil import etape
from . import modeles
from .modeles import TAGS_DIR


RECH = 90            # largeur (px) a laquelle un tag est cherche : la page est reduite d'autant, donc c'est rapide
AJUST = 180          # largeur a laquelle sa taille et sa place sont ensuite ajustees finement
TAG_CANDIDAT = 0.42  # score de la recherche rapide a partir duquel on ajuste
TAG_SEUIL = 0.55     # score final. Mesure : pages sans tag <= 0.51, tags en general 0.8
_modeles = {}        # fichier -> (date, modele)


def _modele(f):
    """(image BGR, silhouette 0/255, cadre plein). La silhouette est la transparence du PNG : elle dit ou est le
    tag et ou est le decor (PNG sans transparence : tout le rectangle). Le cadre est le plus grand rectangle
    entierement dans la silhouette : seul lui est compare a la page, le decor autour ne compte pas."""
    p = os.path.join(TAGS_DIR, f); mt = os.path.getmtime(p)
    if p in _modeles and _modeles[p][0] == mt:
        return _modeles[p][1]
    T = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
    if T is None:
        return None
    if T.ndim == 2:
        T = cv2.cvtColor(T, cv2.COLOR_GRAY2BGR)
    a = T[..., 3] if T.shape[2] == 4 else np.full(T.shape[:2], 255, np.uint8)
    a = np.where(a > 127, 255, 0).astype(np.uint8)
    if not a.any():
        return None
    _modeles[p] = (mt, (T[..., :3].copy(), a, _cadre_plein(a > 0)))
    return _modeles[p][1]


def _cadre_plein(v):
    """Plus grand rectangle (x0, y0, x1, y1) entierement True."""
    haut = np.zeros(v.shape[1], int); best = (0, (0, 0, v.shape[1], v.shape[0]))
    for y, ligne in enumerate(v):
        haut = np.where(ligne, haut + 1, 0)
        for h in np.unique(haut[haut > 0]):
            f = np.flatnonzero(np.diff(np.r_[0, (haut >= h).astype(int), 0]))
            for x0, x1 in zip(f[::2], f[1::2]):
                if (x1 - x0) * h > best[0]:
                    best = ((x1 - x0) * h, (int(x0), int(y + 1 - h), int(x1), int(y + 1)))
    return best[1]


def _reduit(img, k):
    return cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))),
                      interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def _bandeau(m, L):
    """Cadre plein du modele quand le tag fait L px de large, et sa position dans le tag."""
    t = _reduit(m[0], L / m[0].shape[1]); kx, ky = t.shape[1] / m[0].shape[1], t.shape[0] / m[0].shape[0]
    x0, y0, x1, y1 = m[2]; x, y = int(np.ceil(x0 * kx)), int(np.ceil(y0 * ky))
    return t[y:max(y + 1, int(y1 * ky)), x:max(x + 1, int(x1 * kx))], x, y


def detect_tags(base, seuil=TAG_SEUIL):
    """Cherche les tags/filigranes de sites (images modeles dans models/tags/*.png), a toutes les tailles, et
    renvoie (masque uint8 a la forme du tag, nombre trouve). Ajoute un PNG dans ce dossier pour reconnaitre un
    autre tag ; rends son decor transparent pour qu'il soit epargne."""
    with etape("tags"):
        return _detect_tags(base, seuil)


def _detect_tags(base, seuil):
    H, W = base.shape[:2]
    m = np.zeros((H, W), np.uint8); n = 0
    if not os.path.isdir(TAGS_DIR):
        return m, 0
    mods = [x for x in (_modele(f) for f in sorted(os.listdir(TAGS_DIR)) if f.lower().endswith((".png", ".jpg"))) if x]
    if not mods:
        return m, 0
    img = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    pris = []
    for v, k, L, x, y in _candidats(img, mods):
        if any(abs(x + L / 2 - a) < 0.6 * b and abs(y - c) < 0.15 * b for a, b, c in pris):
            continue                                          # le meme tag, vu a une autre taille
        v, k, L, x, y = _ajuster(img, mods, k, L, x, y)
        if v < seuil or any(abs(x + L / 2 - a) < 0.6 * b and abs(y - c) < 0.15 * b for a, b, c in pris):
            continue
        pris.append((x + L / 2, L, y)); n += 1
        _poser_silhouette(m, mods[k][1], L, x, y)
    return m, n


def _candidats(img, mods):
    """Recherche rapide : [(score, modele, largeur, x, y)], du meilleur au moins bon."""
    H, W = img.shape[:2]; out = []
    L = min(150, 0.75 * min(t[0].shape[1] for t in mods))
    bandes = [_bandeau(t, RECH) for t in mods]
    while L <= min(W, max(430, 0.6 * W)):
        k = RECH / L; q = _reduit(img, k)
        for i, (t, dx, dy) in enumerate(bandes):
            if t.shape[0] > q.shape[0] or t.shape[1] > q.shape[1]:
                continue
            r = cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)
            while True:
                _, v, _, (x, y) = cv2.minMaxLoc(r)
                if v < TAG_CANDIDAT:
                    break
                out.append((v, i, L, (x - dx) / k, (y - dy) / k))
                r[max(0, y - 8):y + 9, max(0, x - 45):x + 46] = -1
        L *= 1.06
    return sorted(out, reverse=True)[:60]


def _ajuster(img, mods, k0, L0, x0, y0):
    """Taille et position precises autour d'un candidat, en essayant tous les modeles."""
    H, W = img.shape[:2]; h0 = L0 * max(t[0].shape[0] / t[0].shape[1] for t in mods); g = 0.12 * L0
    X0, Y0, X1, Y1 = (int(v) for v in (max(0, x0 - g), max(0, y0 - g), min(W, x0 + L0 + g), min(H, y0 + h0 + g)))
    reg = img[Y0:Y1, X0:X1]; best = (-1, k0, L0, x0, y0)
    for f in np.arange(0.92, 1.085, 0.01):
        L = L0 * f; z = min(1.0, AJUST / L); q = _reduit(reg, z)
        zx, zy = q.shape[1] / reg.shape[1], q.shape[0] / reg.shape[0]
        for i, mod in enumerate(mods):
            t, dx, dy = _bandeau(mod, L * z)
            if t.shape[0] > q.shape[0] or t.shape[1] > q.shape[1]:
                continue
            _, v, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED))
            if v > best[0]:
                best = (v, i, L, X0 + (x - dx) / zx, Y0 + (y - dy) / zy)
    return best


def _poser_silhouette(m, sil, L, x, y):
    """Dessine la forme du tag dans le masque, avec juste de quoi couvrir son bord flou (2 a 3 px)."""
    H, W = m.shape; k = L / sil.shape[1]; e = max(2, round(L / 130)); r = 2 * e + 1
    a = cv2.resize(sil, (max(1, round(L)), max(1, round(sil.shape[0] * k))), interpolation=cv2.INTER_LINEAR)
    a = cv2.dilate(cv2.copyMakeBorder(np.where(a > 60, 255, 0).astype(np.uint8), e, e, e, e, cv2.BORDER_CONSTANT),
                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    x, y = round(x) - e, round(y) - e
    ax, ay, bx, by = max(x, 0), max(y, 0), min(x + a.shape[1], W), min(y + a.shape[0], H)
    if ax < bx and ay < by:
        m[ay:by, ax:bx] = np.maximum(m[ay:by, ax:bx], a[ay - y:by - y, ax - x:bx - x])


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
