"""Selection precise : dans une zone entouree a la main, ne garder que les lettres, avec leur contour et leur lueur.

L'utilisateur entoure le texte sans le toucher : les lettres sont donc des formes de couleur homogene qui ne
touchent pas le trait, alors que le decor, lui, passe dessous. Plusieurs decoupages sont essayes (couleurs, traits
clairs, traits fonces, detecteur de texte) et le plus credible est garde. Si aucun ne l'est, on ne devine pas :
affiner() laisse toute la zone."""
import cv2
import numpy as np

from . import modeles

SCORE_MIN = 0.09     # en dessous, aucun decoupage n'est credible : toute la zone est gardee
UNION = 0.5          # part de la meilleure note a partir de laquelle un autre decoupage est ajoute
PORTEE_MAX = 26      # largeur maximale du contour + de la lueur (px)


def _rond(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _detecteur(rgb):
    """Carte de probabilite "texte" d'un morceau de page (1024 px au plus, reduit au-dela)."""
    h, w = rgb.shape[:2]; k = min(1.0, 1024 / max(h, w))
    p = rgb if k == 1 else cv2.resize(rgb, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)
    inp = np.zeros((1024, 1024, 3), np.float32); inp[:p.shape[0], :p.shape[1]] = p / 255.0
    s = modeles.passe_detecteur(inp.transpose(2, 0, 1)[None], False)[1][0, 0, :p.shape[0], :p.shape[1]]
    return s if k == 1 else cv2.resize(s, (w, h))


def _formes(m, zone, bord, aire=12):
    """Formes de m entierement dans la zone (sans toucher le trait), et leur part dans m."""
    m = (m & zone).astype(np.uint8); total = int(m.sum())
    if not total:
        return m, 0.0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = st[:, 4] >= aire; ok[0] = False; ok[np.unique(lab[bord])] = False
    m = ok[lab].astype(np.uint8)
    return m, float(m.sum()) / total


def _couleurs(lab, zone, nombres):
    """Decoupages par couleur : les pixels de la zone sont ranges en k couleurs."""
    px = lab[zone]
    ech = px[np.random.default_rng(0).choice(len(px), min(len(px), 6000), replace=False)]
    for k in nombres:
        cv2.setRNGSeed(1)
        _, _, c = cv2.kmeans(ech, k, None, (3, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
        pres = np.linalg.norm(lab[:, :, None] - c[None, None], axis=3).argmin(2)
        for i in range(k):
            yield pres == i


def _candidats(lab, zone, seg):
    """Decoupages possibles des lettres."""
    yield seg > 0.3
    yield from _couleurs(lab, zone, (4, 8))
    L = lab[..., 0]
    for t in (15, 31, 61):
        for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
            h = cv2.morphologyEx(L, op, _rond(t)); v = h[zone]
            s, _ = cv2.threshold(np.clip(v, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
            yield h > max(s, 12)


def _note(m, part, lab, zone, seg):
    """Credibilite d'un decoupage : etendue dans la zone, nettete, couleur homogene, avis du detecteur."""
    s = int(m.sum()); aire = int(zone.sum())
    if s < 40 or s > 0.6 * aire:
        return 0.0
    ys, xs = np.nonzero(m)
    env = np.zeros_like(m); cv2.fillPoly(env, [cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))], 1)
    etendue = min(float(env.sum()) / aire / 0.6, 1.0)
    autour = (cv2.dilate(m, _rond(7)) > 0) & (m == 0) & zone
    if not autour.any():
        return 0.0
    dedans = lab[m > 0]; ecart = float(np.linalg.norm(dedans.mean(0) - lab[autour].mean(0)))
    contraste = ecart / (ecart + 1.2 * float(np.linalg.norm(dedans.std(0))) + 8)
    accord = float(seg[m > 0].mean())
    vu = float(m[seg > 0.4].mean()) if (seg > 0.4).sum() > 40 else 0.0
    return etendue * contraste * (0.35 + 0.65 * part) * (0.35 + 0.4 * accord + 0.25 * vu)


def _portee(lab, m, zone):
    """Distance jusqu'ou le contour et la lueur se voient, d'apres la couleur moyenne en s'eloignant des lettres."""
    d = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5)
    lim = min(PORTEE_MAX + 8, int(np.percentile(d[zone], 97)))
    couches = [(d > i) & (d <= i + 1) & zone for i in range(lim)]
    couches = [c for c in couches if c.sum() >= 30]
    if len(couches) < 6:
        return 4
    moy = np.array([lab[c].mean(0) for c in couches]); ec = np.array([np.linalg.norm(lab[c].std(0)) for c in couches])
    n = max(3, len(couches) // 4); ref, eref = moy[-n:].mean(0), ec[-n:].mean()
    saut = np.linalg.norm(moy - ref, axis=1)
    # contour : couleur unie, differente du decor ; lueur : la couleur moyenne s'en rapproche peu a peu
    effet = (saut > max(6.0, 0.35 * eref)) | ((ec < 0.5 * eref) & (saut > max(4.0, 0.15 * eref)))
    r = 0
    while r < len(couches) - n and effet[r]:
        r += 1
    return min(max(r, 2), PORTEE_MAX)


def _affiner_zone(rgb, zone, seg):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lisse = cv2.GaussianBlur(lab, (0, 0), 0.7)
    z8 = zone.astype(np.uint8); bord = zone & (cv2.erode(z8, _rond(5), borderValue=0) == 0)
    seg = np.where(zone, seg, 0)
    essais = []
    for c in _candidats(lisse, zone, seg):
        m, part = _formes(c, zone, bord)
        essais.append((_note(m, part, lisse, zone, seg), len(essais), m))
    note, _, m = max(essais)
    if note < SCORE_MIN:
        return None, note
    seul = m
    # un degrade ou une lueur coupe les lettres en plusieurs couleurs : on ajoute les autres decoupages credibles
    for n, _, autre in sorted(essais, reverse=True)[1:]:
        if n >= UNION * note:
            m = m | autre
    m = m | _formes(seg > 0.5, zone, bord)[0]
    r = _portee(lisse, m, zone); r1 = _portee(lisse, seul, zone)
    m = cv2.dilate(m, _rond(2 * r + 3)) | cv2.dilate(seul, _rond(2 * r1 + 3))
    # petits trous entre les traits : des miettes de lueur, pas du decor utile
    n, trous, st, _ = cv2.connectedComponentsWithStats(((m == 0) & zone).astype(np.uint8), connectivity=4)
    petit = st[:, 4] < 150; petit[0] = False
    return ((m > 0) | petit[trous]) & zone, note


def affiner(base, region):
    """region : masque (0/255) de ce qui est entoure. Renvoie (masque 0/255 des lettres, nombre de zones ou les
    lettres n'ont pas pu etre isolees : celles-la restent entieres)."""
    H, W = region.shape; out = np.zeros((H, W), np.uint8); rates = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((region > 127).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, s = st[i]
        x0, y0, x1, y1 = max(x - 40, 0), max(y - 40, 0), min(x + w + 40, W), min(y + h + 40, H)
        zone = lab[y0:y1, x0:x1] == i; rgb = base[y0:y1, x0:x1]
        m = _affiner_zone(rgb, zone, _detecteur(rgb))[0] if s >= 400 else None
        if m is None:
            m = zone; rates += 1
        out[y0:y1, x0:x1][m] = 255
    return out, rates


# --- grosses lettres trouvees par le detecteur ---
GROSSE = 45        # hauteur (px, page de 720 de large) a partir de laquelle le detecteur ne voit souvent que le bord
BORD_VU = 0.3      # part du bord d'une forme deja vue par le detecteur : en dessous, elle n'est pas ajoutee
CONTRASTE = 5.0    # une couleur de lettre est au moins 5 fois plus frequente sur les pixels vus que sur le decor
PASSES = 2
PORTEE = 8         # largeur maximale du contour ajoute (px)
TRAIT = 0.2        # demi-epaisseur maximale d'un trait, par rapport a la hauteur des lettres


def completer(base, m, interdit=None):
    """m : pixels de lettres (0/1) vus par le detecteur, avant elargissement. Sur les grosses lettres il ne suit
    souvent que le contour : l'interieur, une jambe ou un bout de lettre manquent. On ajoute les formes de couleur
    unie dont il a deja vu le bord, puis leur contour. interdit : pixels a ne jamais ajouter. Renvoie le masque
    complete (0/1)."""
    H, W = m.shape; ech = min(max(W / 720, 0.8), 2.5); out = m.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((25, 25), np.uint8)), connectivity=8)
    for i in range(1, n):
        x, y, w, h, _ = st[i]; g = ((lab[y:y + h, x:x + w] == i) & (m[y:y + h, x:x + w] > 0)).astype(np.uint8)
        _, _, s2, _ = cv2.connectedComponentsWithStats(cv2.dilate(g, np.ones((7, 7), np.uint8)), connectivity=8)
        haut = max(s2[1:, 3], default=0) - 6
        if haut < GROSSE * ech:
            continue
        d = int(haut) + 12
        coin = np.s_[max(y - d, 0):y + h + d, max(x - d, 0):x + w + d]
        debut = out[coin].copy()
        for _ in range(PASSES):   # une lettre completee peut en toucher une autre, plus loin dans le mot
            avant = out[coin].copy(); plus = _completer_groupe(base[coin], avant, haut)
            if interdit is not None:
                plus = plus & (interdit[coin] == 0)
            if not (plus & (avant == 0)).any():
                break
            out[coin] = avant | plus
        if (out[coin] != debut).any():
            plus = _contour(base[coin], out[coin])
            out[coin] |= plus if interdit is None else plus & (interdit[coin] == 0)
    return out


def _completer_groupe(rgb, vus, haut):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lisse = cv2.GaussianBlur(lab, (0, 0), 0.7)
    loin = cv2.distanceTransform(1 - vus, cv2.DIST_L2, 5)
    zone = loin <= 0.35 * haut; decor = zone & (loin > 10); pres = loin <= 3
    out = np.zeros(vus.shape, bool)
    if decor.sum() < 200:
        return out
    for c in _couleurs(lisse, zone, (4, 8, 12)):
        ici, ailleurs = float(c[vus > 0].mean()), float(c[decor].mean())
        if ici < 0.03 or ici < CONTRASTE * ailleurs:   # couleur du decor, pas des lettres
            continue
        k, l, st, _ = cv2.connectedComponentsWithStats(c.astype(np.uint8), connectivity=4)
        for j in range(1, k):
            x, y, w, h, a = st[j]
            if a < 30 or h > 2.2 * haut:
                continue
            f = l[y:y + h, x:x + w] == j; coin = np.s_[y:y + h, x:x + w]
            if zone[coin][f].mean() < 0.98:      # le decor sort de la zone, une lettre non
                continue
            f8 = np.pad(f.astype(np.uint8), 1)
            if cv2.distanceTransform(f8, cv2.DIST_L2, 5).max() > TRAIT * haut:   # un aplat, pas un trait
                continue
            bord = f & (cv2.erode(f8, np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0)
            if pres[coin][bord].mean() >= BORD_VU:
                out[coin] |= f
    return out


def _contour(rgb, lettres):
    """Lettres elargies de leur contour. Le masque final est encore elargi de 4 px ensuite : on les enleve ici."""
    lisse = cv2.GaussianBlur(cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), 0.7)
    zone = cv2.distanceTransform(1 - lettres, cv2.DIST_L2, 5) <= PORTEE_MAX + 14
    r = min(_portee(lisse, lettres, zone), PORTEE) - 4
    return cv2.dilate(lettres, _rond(2 * r + 1)) if r > 0 else lettres
