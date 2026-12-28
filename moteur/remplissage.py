"""Remplissage sans IA de generation : bulles unies (couleur interpolee, traits redessines), fonds simples
(LaMa ou interpolation lisse), puis decoupage du reste en zones carrees pour SDXL."""
import threading, time
import numpy as np, cv2
from PIL import Image
from scipy import ndimage
import profil
from profil import etape
from . import modeles
from .tags import detect_tags
from .detection import _effects


def split_bubbles(base, mask, systeme_ia=False):
    """Separe le masque en texte dans une bulle unie (rempli directement de sa couleur)
    et texte sur le dessin (a regenerer par l'IA). Renvoie (masque_dessin, patch_bulles ou None)."""
    art, etat = classer_bulles(base, mask, systeme_ia=systeme_ia)
    return art, finir_bulles(base, etat)


BULLE_MARGE = 160     # pixels autour du texte examines pour juger si toute la bulle est unie
BULLE_PLAT_MIN = 0.75 # part de la bulle a moins de 6 niveaux de sa couleur (vraies bulles : >= 0.93,
                      # bulle en degrade/texture claire autour du texte : ~0.16)


def est_blanche(base, y0, y1, x0, x1, o8, med, uni):
    """Texte dans une bulle blanche unie : anneau proche du texte uni et blanc (ou presque : papier
    legerement teinte), et bulle plate (voir est_plate)."""
    return uni > 0.93 and float(np.min(med)) > 200 and est_plate(base, y0, y1, x0, x1, o8, med)


def est_plate(base, y0, y1, x0, x1, o8, med):
    """Toute la surface de la couleur med qui prolonge l'anneau autour du texte est plate. Une bulle en
    degrade ou texturee peut etre unie juste autour des lettres : la remplir d'une couleur unique
    laisserait une tache visible."""
    H, W = base.shape[:2]; m = BULLE_MARGE
    Y0, Y1, X0, X1 = max(y0 - m, 0), min(y1 + m, H), max(x0 - m, 0), min(x1 + m, W)
    reg = base[Y0:Y1, X0:X1].astype(np.float32)
    o = np.zeros(reg.shape[:2], np.uint8); o[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = o8
    d = np.abs(reg - med).max(2)
    proche = d < 25
    lab, _ = ndimage.label(proche)
    ring = (cv2.dilate(o, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(o, np.ones((3, 3), np.uint8)) > 0)
    ids = np.unique(lab[ring & proche]); ids = ids[ids > 0]
    fond = np.isin(lab, ids) & ~(cv2.dilate(o, np.ones((7, 7), np.uint8)) > 0)
    return bool(fond.any()) and float((d[fond] < 6).mean()) >= BULLE_PLAT_MIN


TRAIT_MIN = 41        # longueur (px) d'un trait droit visible hors du texte pour etre prolonge a travers
TRAIT_EPAIS_MAX = 9   # au-dela, ce n'est plus un contour (aplat, decor)
TRAIT_CONTEXTE = 140  # pixels autour de la bulle examines pour reconnaitre les traits
TRAIT_ZONE = 21       # le trait est redessine jusqu'a ~10 px du texte (contour blanc des lettres, interlignes)


def _lisiere(vis, axe):
    """Pixels de vis a moins de TRAIT_EPAIS_MAX du fond, le long de l'axe (0 : vertical, pour les traits
    horizontaux ; 1 : horizontal, pour les traits verticaux), d'un cote ou de l'autre du bloc."""
    v = vis if axe == 1 else vis.T
    h, w = v.shape; t = TRAIT_EPAIS_MAX
    g = np.zeros((h, w), np.int32); d = np.zeros((h, w), np.int32)
    run = np.zeros(h, np.int32)
    for x in range(w):
        run = np.where(v[:, x] > 0, run + 1, 0); g[:, x] = run
    run[:] = 0
    for x in range(w - 1, -1, -1):
        run = np.where(v[:, x] > 0, run + 1, 0); d[:, x] = run
    out = ((v > 0) & ((g <= t) | (d <= t))).astype(np.uint8)
    return out if axe == 1 else out.T


def _traits_droits(base, y0, y1, x0, x1, own, med):
    """Contour droit (cadre de case, fenetre systeme, bulle rectangulaire) coupe par un texte qui le
    chevauche : sans ca, le remplissage uni efface le trait. Un trait horizontal ou vertical qui entre
    dans le masque est prolonge en ligne droite, avec sa vraie coupe (epaisseur, antialiasing), mais
    seulement s'il ressort de l'autre cote (trait simplement traverse) ou s'il rejoint un trait
    perpendiculaire qui entre aussi dans le masque (coin). Sinon on ne devine rien.
    Renvoie (masque, couleurs) dans le repere [y0:y1, x0:x1], ou None."""
    H, W = base.shape[:2]; m = TRAIT_CONTEXTE
    Y0, Y1, X0, X1 = max(y0 - m, 0), min(y1 + m, H), max(x0 - m, 0), min(x1 + m, W)
    reg = base[Y0:Y1, X0:X1].astype(np.float32); h, w = reg.shape[:2]
    o = np.zeros((h, w), np.uint8); o[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = own
    proche = cv2.dilate(o, np.ones((5, 5), np.uint8)) > 0        # texte + sa marge d'antialiasing
    # zone ou le trait a disparu : le texte, son contour clair eventuel et les blancs entre ses lignes
    zone = cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TRAIT_ZONE, TRAIT_ZONE))) > 0
    vis = ((np.abs(reg - med).max(2) > 60) & ~proche).astype(np.uint8)
    segs = []
    for axe, ker in (("h", np.ones((1, TRAIT_MIN), np.uint8)), ("v", np.ones((TRAIT_MIN, 1), np.uint8))):
        # un cadre colle a un dessin forme un seul bloc avec lui : on ne garde que la lisiere du bloc
        # (ses TRAIT_EPAIS_MAX premiers pixels cote fond), ou le trait reste seul et fin
        ln = cv2.morphologyEx(_lisiere(vis, 0 if axe == "h" else 1), cv2.MORPH_OPEN, ker)
        n, lab, st, _ = cv2.connectedComponentsWithStats(ln, connectivity=8)
        for i in range(1, n):
            x, y, ww, hh, _ = st[i]
            if axe == "h":
                a, b, lo, hi = y, y + hh - 1, x, x + ww - 1                 # epaisseur a..b, longueur lo..hi
            else:
                a, b, lo, hi = x, x + ww - 1, y, y + hh - 1
            if b - a + 1 > TRAIT_EPAIS_MAX:
                continue
            for d, bout in ((1, hi), (-1, lo)):
                p = bout + d
                q = slice(p, p + 3) if d > 0 else slice(max(p - 2, 0), p + 1)
                if axe == "h":
                    entre = 0 <= p < w and zone[a:b + 1, q].any()
                else:
                    entre = 0 <= p < h and zone[q, a:b + 1].any()
                if not entre:
                    continue
                # coupe du trait juste avant le texte (2 px de marge de chaque cote)
                c0, c1 = max(a - 2, 0), min(b + 3, h if axe == "h" else w)
                e0, e1 = (bout - 3, bout + 1) if d > 0 else (bout, bout + 4)
                if axe == "h":
                    coupe = np.median(reg[c0:c1, max(e0, 0):e1], 1)
                else:
                    coupe = np.median(reg[max(e0, 0):e1, c0:c1], 0)
                fonce = np.nonzero(np.abs(coupe - med).max(-1) > 60)[0]   # vraie epaisseur du trait sombre
                if not len(fonce):
                    continue
                ta, tb = c0 + fonce[0], c0 + fonce[-1]
                segs.append(dict(axe=axe, a=ta, b=tb, c0=c0, coupe=coupe, ent=p, d=d, mid=(ta + tb) / 2))
    if not segs:
        return None
    # fin de chaque prolongement : sortie de l'autre cote (le trait y continue) ou coin
    def sortie(s):
        lim = w if s["axe"] == "h" else h; p = s["ent"]
        while 0 <= p < lim:
            r = zone[s["a"]:s["b"] + 1, p] if s["axe"] == "h" else zone[p, s["a"]:s["b"] + 1]
            if not r.any():
                suite = vis[s["a"]:s["b"] + 1, p] if s["axe"] == "h" else vis[p, s["a"]:s["b"] + 1]
                return p if suite.any() else None
            p += s["d"]
        return None
    fins = {}
    for i, s in enumerate(segs):
        f = sortie(s)
        if f is not None:
            fins[i] = f
    for i, s in enumerate(segs):
        if i in fins:
            continue
        best = None
        for j, t in enumerate(segs):
            if t["axe"] == s["axe"]:
                continue
            # le coin est au croisement des deux axes ; chacun doit avancer vers lui depuis son entree
            cs, ct = t["mid"], s["mid"]                       # position du coin sur l'axe de s, puis de t
            if s["d"] * (cs - s["ent"]) < -1 or t["d"] * (ct - t["ent"]) < -1:
                continue
            ys, xs = (int(round(ct)), int(round(cs))) if s["axe"] == "h" else (int(round(cs)), int(round(ct)))
            if not (0 <= ys < h and 0 <= xs < w and zone[ys, xs]):
                continue
            dist = abs(cs - s["ent"]) + abs(ct - t["ent"])
            if best is None or dist < best[0]:
                best = (dist, j)
        if best is not None:
            t = segs[best[1]]
            fins[i] = (t["b"] if s["d"] > 0 else t["a"]) + s["d"]            # jusqu'au bord exterieur de l'autre trait
    if not fins:
        return None
    col = np.repeat(np.repeat(np.asarray(med, np.float32)[None, None], h, 0), w, 1)
    trace = np.zeros((h, w), bool)
    for i, f in fins.items():
        s = segs[i]; lo, hi = sorted((s["ent"], f - s["d"]))
        n = len(s["coupe"])
        if s["axe"] == "h":
            bloc = np.repeat(s["coupe"][:, None], hi - lo + 1, 1); sl = (slice(s["c0"], s["c0"] + n), slice(lo, hi + 1))
        else:
            bloc = np.repeat(s["coupe"][None], hi - lo + 1, 0); sl = (slice(lo, hi + 1), slice(s["c0"], s["c0"] + n))
        cur = col[sl]
        plus = np.abs(bloc - med).max(-1) > np.abs(cur - med).max(-1)   # au croisement, le trait le plus marque gagne
        cur[plus] = bloc[plus]; trace[sl] = True
    trace &= zone
    if not trace.any():
        return None
    sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    return trace[sl], col[sl]


def bulles_blanches(base, mask):
    """Ne garde du masque que le texte pose dans une bulle blanche unie (meme regroupement et meme
    critere que classer_bulles)."""
    H, W = mask.shape
    lab, _ = ndimage.label(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))
    out = np.zeros_like(mask)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        y0, y1 = max(sl[0].start - 45, 0), min(sl[0].stop + 45, H)
        x0, x1 = max(sl[1].start - 45, 0), min(sl[1].stop + 45, W)
        own = (lab[y0:y1, x0:x1] == i) & (mask[y0:y1, x0:x1] > 0)
        if not own.any():
            continue
        o8 = own.astype(np.uint8)
        ring = (cv2.dilate(o8, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(o8, np.ones((3, 3), np.uint8)) > 0)
        px = base[y0:y1, x0:x1][ring].astype(np.float32)
        if len(px) < 50:
            continue
        med = np.median(px, 0)
        if est_blanche(base, y0, y1, x0, x1, o8, med, (np.abs(px - med).max(1) < 25).mean()):
            out[y0:y1, x0:x1][own] = mask[y0:y1, x0:x1][own]
    return out


SYSTEME_LUM = (60, 140)   # luminosite moyenne du fond des fenetres "systeme" (chap. de test : 72 a 134) ;
                          # plus sombre = ombres, nuit, personnages : laisse a l'IA de generation


LISSE_STD_MAX = 90        # garde-fou large : c'est le detail du voisinage (20-70 px) qui decide ; pres des lettres,
                          # le cadre d'un tag ou la lueur du texte gonflent l'ecart-type sans etre du dessin
LISSE_DETAIL = (1.6, 12)  # detail du voisinage (mediane, 90e centile) sous lequel le fond est "lisse" ;
                          # chap. de test : cartouches/tags/fenetres <= 1.5 / 10, dessins (cheveux, motifs) >= 1.6 / 15


PUR_STD = 12              # et un seul fond autour du texte : si le texte chevauche deux zones (case / gouttiere
                          # blanche, bord de case), l'interpolation les melangerait ; LaMa garde la frontiere
PUR_DETAIL = (0.8, 255)  # mediane seule : le 90e centile (anneau de 20 a 70 px) attrape d'autres elements de la case   # en dessous : aucun grain ni motif a prolonger (degrade clair, aplat) -> interpolation
                          # lisse plutot que LaMa, qui y laisse une tache marbree de quelques niveaux


def _detail_voisinage(base, y0, y1, x0, x1, o8):
    """Detail du voisinage du texte (anneau de 20 a 70 px) : (mediane, 90e centile) de l'ecart de chaque pixel
    a une version floutee de l'image (le texte et sa lueur sont exclus). None si l'anneau est trop petit."""
    H, W = base.shape[:2]
    Y0, Y1, X0, X1 = max(y0 - 70, 0), min(y1 + 70, H), max(x0 - 70, 0), min(x1 + 70, W)
    o = np.zeros((Y1 - Y0, X1 - X0), np.uint8); o[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = o8
    ann = (cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))) > 0) & \
          ~(cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0)
    if ann.sum() < 200:
        return None
    reg = base[Y0:Y1, X0:X1].astype(np.float32)
    det = np.abs(reg - cv2.GaussianBlur(reg, (0, 0), 3)).max(2)[ann]
    return float(np.median(det)), float(np.percentile(det, 90))


def _voisinage_lisse(base, y0, y1, x0, x1, o8):
    """Le voisinage du texte est-il lisse : degrade, aplat, grille fine, sans dessin ?"""
    d = _detail_voisinage(base, y0, y1, x0, x1, o8)
    return d is not None and d[0] <= LISSE_DETAIL[0] and d[1] <= LISSE_DETAIL[1]


def _voisinage_pur(base, y0, y1, x0, x1, o8):
    d = _detail_voisinage(base, y0, y1, x0, x1, o8)
    return d is not None and d[0] <= PUR_DETAIL[0] and d[1] <= PUR_DETAIL[1]


class ZoneLisse(tuple):
    """Zone (x0, y0, cote, masque) a remplir par interpolation lisse ; .trous = tout le texte de la page dans
    ce carre (exclu des pixels de reference, pour qu'une ligne voisine ne deteigne pas sur le degrade)."""
    trous = None


def _remplir_lisse(img, trou):
    """Interpolation harmonique (equation de Laplace) des pixels trou a partir de leurs bords : chaque pixel est
    la moyenne de ses voisins, ce qui prolonge exactement un degrade dans toutes les directions, sans grain ni
    tache. Systeme creux resolu une fois pour les 3 canaux."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    f = img.astype(np.float64); h, w = trou.shape
    ys, xs = np.nonzero(trou); n = len(ys)
    if n == 0:
        return img.astype(np.float32)
    idx = -np.ones((h, w), np.int64); idx[ys, xs] = np.arange(n)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.zeros(n)]
    rhs = np.zeros((n, f.shape[2]))
    diag = np.zeros(n)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        diag[ok] += 1
        j = np.full(n, -1); j[ok] = idx[ny[ok], nx[ok]]
        inc = ok & (j >= 0)                                   # voisin inconnu : terme de la matrice
        rows.append(np.nonzero(inc)[0]); cols.append(j[inc]); vals.append(-np.ones(inc.sum()))
        con = ok & (j < 0)                                    # voisin connu : passe au second membre
        rhs[con] += f[ny[con], nx[con]]
    vals[0] = diag
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    sol = splu(A).solve(rhs)
    out = f.copy(); out[ys, xs] = sol
    return out.clip(0, 255).astype(np.float32)


def prepare_zone_lisse(base, zone):
    """Equivalent de prepare_zone (memes masque elargi et alpha) avec l'interpolation lisse au lieu de LaMa."""
    x0, y0, side, cm = zone
    crop = base[y0:y0 + side, x0:x0 + side].copy()
    cm = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    alpha = cv2.GaussianBlur(cv2.dilate(cm, np.ones((7, 7), np.uint8)).astype(np.float32) / 255, (0, 0), 3)
    alpha = _fondu_bords(alpha, cm, base, x0, y0, side)
    trou = (cm > 0) | (cv2.dilate(zone.trous, np.ones((9, 9), np.uint8)) > 0 if zone.trous is not None else False)
    # sur un fond sans grain, tout pixel un peu "detaille" est un reste de texte (antialiasing, lueur) : il ne sert
    # pas de reference, sinon il fonce le degrade interpole
    f = crop.astype(np.float32)
    louche = np.abs(f - cv2.GaussianBlur(f, (0, 0), 3)).max(2) > 2
    trou |= cv2.dilate(louche.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return crop, cm, alpha, _remplir_lisse(crop, trou).astype(np.uint8)


def _fond_simple(base, simple, y0, y1, x0, x1, o8, med, signe=False, serre=False):
    """Ajoute au masque LaMa le texte et son halo (lueur, contour) : tout ce qui differe du fond proche.
    signe=True : seulement les pixels qui s'ecartent du fond du meme cote que le texte (plus clairs
    pour un texte clair), pour ne pas repeindre le dessin qui touche le texte."""
    H, W = base.shape[:2]
    Y0, Y1, X0, X1 = max(y0 - 30, 0), min(y1 + 30, H), max(x0 - 30, 0), min(x1 + 30, W)
    o = np.zeros((Y1 - Y0, X1 - X0), np.uint8); o[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = o8
    r = 15 if serre else 41   # serre (fond clair) : contour/lueur de quelques px ; 41 attrapait le dessin voisin
    near = cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0
    loin = cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    far = loin & ~(cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0)   # anneau de reference du fond
    reg = base[Y0:Y1, X0:X1].astype(np.float32)
    bg = np.median(reg[far], 0) if far.any() else med
    if signe:
        sens = np.sign(np.median(reg[o > 0].mean(1)) - bg.mean()) or 1.0   # texte plus clair (+1) ou plus sombre (-1)
        halo = near & (sens * (reg.mean(2) - bg.mean()) > 14)
    else:
        halo = near & (np.abs(reg - bg).max(2) > 14)
    # serre=True : seulement les lettres et leur halo, pas tout le bloc detecte. Sur une bulle a trame (hachures,
    # points), LaMa n'a plus qu'a combler des traits fins entoures de vraie trame au lieu d'inventer un grand
    # rectangle lisse au milieu de la bulle
    ext = cv2.morphologyEx((halo | ((o > 0) & ~serre)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ext = cv2.dilate(ext, np.ones((5, 5), np.uint8))
    if signe:
        # le bloc detecte deborde souvent sur le dessin (cheveux devant le texte, contour) : ce qui est nettement
        # du cote oppose au texte (bien plus sombre qu'un fond sous un texte clair) n'est pas du texte, on le garde
        ext[sens * (reg.mean(2) - bg.mean()) < -40] = 0
    simple[Y0:Y1, X0:X1] = np.maximum(simple[Y0:Y1, X0:X1], ext * 255)


TRAME_MIN = 0.03   # part de pixels non unis autour du texte (hors longs traits) au-dela de laquelle la bulle porte
                   # une trame (points, degrade tramé) ; chap. de test : bulles a trame 4,4 et 8,1 %, autres <= 1,5 %


def _trame(base, y0, y1, x0, x1, own, med):
    """Part de pixels qui s'ecartent de la couleur de la bulle dans un anneau de 4 a 20 px autour du texte, sans
    compter les longs traits fins (contour de bulle, cadre) : une trame de points sous le texte."""
    reg = base[y0:y1, x0:x1].astype(np.float32)
    o8 = own.astype(np.uint8)
    anneau = (cv2.dilate(o8, np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(o8, np.ones((9, 9), np.uint8)) > 0)
    dev = ((np.abs(reg - med).max(2) > 12) & anneau).astype(np.uint8)
    k, lb, st, _ = cv2.connectedComponentsWithStats(dev, connectivity=8)
    trait = np.zeros(dev.shape, bool)
    for j in range(1, k):
        x, y, w, h, a = st[j]
        if max(w, h) >= 50 and a < 0.35 * w * h:
            trait |= lb == j
    return float((dev.astype(bool) & ~trait).sum()) / max(1, int(anneau.sum()))


def classer_bulles(base, mask, blanches=False, systeme_ia=False):
    """1re partie de split_bubbles (rapide, sans LaMa) : renvoie (masque_dessin, etat). Les fonds
    simples (LaMa sur CPU) sont traites ensuite par finir_bulles(base, etat), qui peut donc tourner
    pendant que le GPU genere les zones de dessin."""
    _tc = time.perf_counter()
    H, W = mask.shape
    lab, n = ndimage.label(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))
    art = mask.copy()
    fill = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32)
    nb = 0
    simple = np.zeros((H, W), np.uint8)
    pur = np.zeros((H, W), np.uint8)      # fonds sans grain : interpolation lisse au lieu de LaMa
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        y0, y1 = max(sl[0].start - 45, 0), min(sl[0].stop + 45, H)
        x0, x1 = max(sl[1].start - 45, 0), min(sl[1].stop + 45, W)
        own = (lab[y0:y1, x0:x1] == i) & (mask[y0:y1, x0:x1] > 0)
        if not own.any():
            continue
        o8 = own.astype(np.uint8)
        ring = (cv2.dilate(o8, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(o8, np.ones((3, 3), np.uint8)) > 0)
        px = base[y0:y1, x0:x1][ring].astype(np.float32)
        if len(px) < 50:
            continue
        med = np.median(px, 0)
        uni = (np.abs(px - med).max(1) < 25).mean()
        if blanches and not est_blanche(base, y0, y1, x0, x1, o8, med, uni):
            continue  # mode "bulles blanches" : le reste (dessin, fonds simples, bulles colorees) n'est pas touche
        if systeme_ia and not blanches:
            # Un même panneau peut traverser plusieurs seuils de luminosité.
            # Tester sa couleur avant les raccourcis aplat, trame et dégradé.
            if med[2] - med[0] >= 32 and med[2] >= med[1] and med[0] < 195:
                continue
            if px.std(0).mean() < 20 and SYSTEME_LUM[0] <= med.mean() <= SYSTEME_LUM[1] and uni <= 0.93:
                continue
        if uni > 0.93 and est_plate(base, y0, y1, x0, x1, o8, med) and _trame(base, y0, y1, x0, x1, own, med) >= TRAME_MIN and not blanches:
            # bulle a trame de points : un remplissage uni effacerait les points sous le texte ; LaMa, avec le
            # masque serre sur les lettres, prolonge la trame
            _fond_simple(base, simple, y0, y1, x0, x1, o8, med, serre=True)
            art[y0:y1, x0:x1][own] = 0
        elif uni > 0.93 and est_plate(base, y0, y1, x0, x1, o8, med):  # fond uni autour du texte -> bulle
            nb += 1
            # ajoute les effets autour du texte (echo/ombre/lueur clairs) sans toucher au contour de la bulle
            add = _effects(base[y0:y1, x0:x1].astype(np.float32), o8, med)
            if add is not None:
                own = own | (add > 0)
                o8 = own.astype(np.uint8)
            fa = cv2.GaussianBlur(cv2.dilate(o8, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)
            # couleur de la bulle : interpolation harmonique de ses pixels autour du texte (pas une couleur unique),
            # pour suivre un degrade doux ; sur une bulle vraiment unie, c'est exactement med
            reg = base[y0:y1, x0:x1].astype(np.float32)
            trou = own | (fa > 0)
            ref_exclu = trou | (cv2.dilate((np.abs(reg - med).max(2) > 25).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if (~ref_exclu).sum() > 50:
                fill[y0:y1, x0:x1][trou] = _remplir_lisse(reg, ref_exclu)[trou]
            else:
                fill[y0:y1, x0:x1][trou] = med
            A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], np.clip(fa, 0, 1))
            tr = _traits_droits(base, y0, y1, x0, x1, o8, med)   # cadre coupe par le texte : on le redessine
            if tr is not None:
                tm, tc = tr
                fill[y0:y1, x0:x1][tm] = tc[tm]
                A[y0:y1, x0:x1][tm] = 1.0
            art[y0:y1, x0:x1][own] = 0
        elif px.std(0).mean() < 20 and med.mean() > 140:
            # fond clair et peu detaille (bulle semi-transparente, ciel, degrade...) :
            # LaMa seul le prolonge proprement, l'IA de generation risquerait d'inventer des choses
            # inclut le halo autour des lettres (lueur coloree) : tout ce qui differe du fond proche
            _fond_simple(base, pur if px.std(0).mean() < PUR_STD and _voisinage_pur(base, y0, y1, x0, x1, o8) else simple, y0, y1, x0, x1, o8, med, serre=True)
            art[y0:y1, x0:x1][own] = 0
        elif px.std(0).mean() < 20 and SYSTEME_LUM[0] <= med.mean() <= SYSTEME_LUM[1]:
            if systeme_ia:
                # Laisser le masque dans art pour une génération SDXL.
                continue
            # fenetre "systeme" (fond uni colore, degrade + grille fine) : SDXL y reinvente le fond et ca se
            # voit ; LaMa prolonge exactement le degrade et la grille. Le halo n'est etendu que du cote de la
            # couleur du texte (lueur claire autour de lettres claires) : un dessin plus sombre qui touche le
            # texte (cheveux d'un personnage...) n'est pas repeint.
            _fond_simple(base, pur if px.std(0).mean() < PUR_STD and _voisinage_pur(base, y0, y1, x0, x1, o8) else simple, y0, y1, x0, x1, o8, med, signe=True)
            art[y0:y1, x0:x1][own] = 0
        elif px.std(0).mean() < LISSE_STD_MAX and _voisinage_lisse(base, y0, y1, x0, x1, o8):
            # fond lisse quelle que soit sa luminosite (cartouche de narration en degrade sombre, tag pose sur un
            # aplat...) : SDXL y dessine de faux caracteres ; LaMa prolonge le degrade
            _fond_simple(base, pur if px.std(0).mean() < PUR_STD and _voisinage_pur(base, y0, y1, x0, x1, o8) else simple, y0, y1, x0, x1, o8, med, signe=True)
            art[y0:y1, x0:x1][own] = 0
    profil.compte("bulles_unies", nb)
    zs_simple = zones(simple) if simple.any() else []
    for z in (zones(pur) if pur.any() else []):
        zl = ZoneLisse(z); x0, y0, s = z[0], z[1], z[2]
        zl.trous = (mask[y0:y0 + s, x0:x0 + s] > 0).astype(np.uint8)
        zs_simple.append(zl)
    profil.courant().ajoute("classification", time.perf_counter() - _tc)
    return art, (fill, A, nb, zs_simple)


def finir_bulles(base, etat):
    """2e partie de split_bubbles : LaMa sur les fonds simples, puis patch compact des bulles."""
    fill, A, nb, zs_simple = etat
    for z in zs_simple:
        x0, y0, s = z[0], z[1], z[2]
        _, _, alpha, pre = prepare_zone_lisse(base, z) if isinstance(z, ZoneLisse) else prepare_zone(base, z)
        with etape("fusion"):
            R, oa = fill[y0:y0 + s, x0:x0 + s], A[y0:y0 + s, x0:x0 + s]
            R[:] = np.where((alpha > oa)[..., None], pre, R); oa[:] = np.maximum(oa, alpha)
        nb += 1
        profil.compte("zones_lama_seul")
    if not nb:
        return None
    ys, xs = np.nonzero(A)
    t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # copies (et non vues) : liberent les tableaux pleine page. float16 : erreur < 0,13 niveau sur 0-255
    # (valeurs interpolees ou pixels LaMa), invisible ; 2x moins de RAM que float32
    return dict(x=int(l), y=int(t), rgb=fill[t:b, l:r].astype(np.float16), alpha=A[t:b, l:r].copy(), count=nb)


def zones(mask):
    """Decoupe le masque en zones; renvoie [(x0, y0, cote, masque_de_la_zone_recadre)]."""
    H, W = mask.shape
    lab, n = ndimage.label(cv2.dilate(mask, np.ones((61, 61), np.uint8)))
    out = []
    bande = min(1024, W, H) - min(160, min(1024, W, H) // 3)  # marge autour du bloc
    for i, sl in enumerate(ndimage.find_objects(lab), 1):   # de texte) est decoupe en bandes : sinon son haut et son
        Y0, Y1 = sl[0].start, sl[0].stop                       # bas sortaient du carre et n'etaient jamais remplis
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


TAG_CACHE = 9   # elargissement (px, diametre) du masque montre a l'IA autour d'un tag reconnu


def _tags_exacts(crop, cm):
    """Partie du masque posee sur un tag de site reconnu (sa silhouette exacte), ou None."""
    ys, xs = np.nonzero(cm)
    if not len(ys) or xs.max() - xs.min() < 100:      # trop etroit pour un tag : pas la peine de chercher
        return None
    m, n = detect_tags(crop)
    if not n:
        return None
    lab, k = ndimage.label(m); out = np.zeros_like(cm)
    for i in range(1, k + 1):
        t = lab == i
        if (cm[t] > 0).mean() > 0.9:                  # un tag que le masque veut vraiment effacer
            out[t & (cm > 0)] = 255
    return out if out.any() else None


def prepare_zone(base, zone, zi=None):
    """Partie processeur (LaMa) : pre-remplit la zone. Peut tourner pendant que le GPU travaille
    sur la zone precedente."""
    x0, y0, side, cm = zone
    with etape("crops", zone=zi):
        crop = base[y0:y0 + side, x0:x0 + side].copy()  # copie : ne garde pas toute la page en memoire
        # le masque est elargi pour prendre la lueur des lettres ; un tag reconnu a un bord net et une forme
        # connue : l'elargir ne ferait qu'effacer du decor
        tag = _tags_exacts(crop, cm)
        if tag is not None:
            cm = np.where(cv2.dilate(tag, np.ones((11, 11), np.uint8)) > 0, 0, cm).astype(np.uint8)
        cm = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        alpha = cv2.GaussianBlur(cv2.dilate(cm, np.ones((7, 7), np.uint8)).astype(np.float32) / 255, (0, 0), 3)
        if tag is not None:
            # l'IA ne voit pas le bord du tag (sinon elle le prolonge), mais seule la forme du tag est recollee
            cm = np.maximum(cm, cv2.dilate(tag, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAG_CACHE, TAG_CACHE))))
            alpha = np.maximum(alpha, cv2.GaussianBlur(cv2.dilate(tag, np.ones((3, 3), np.uint8)).astype(np.float32) / 255, (0, 0), 1.5))
        alpha = _fondu_bords(alpha, cm, base, x0, y0, side)
    with _lama_lock:
        l = modeles.lama()
        with etape("lama", zone=zi):
            pre = np.array(l(Image.fromarray(crop), Image.fromarray(cm)))[:side, :side]
    return crop, cm, alpha, pre
