"""Detection du texte : comic-text-detector (blocs + pixels de texte), relecture OCR des blocs (coreen,
liste "ne pas effacer", titres stylises), puis masque final avec les effets colles au texte."""
import os, re, time, unicodedata
import numpy as np, cv2
from scipy import ndimage
import profil
from profil import etape
from . import lettres, modeles
from .modeles import MODELS_DIR


def detect_text(base, sfx=False, seuil=0.3, aire_min=40, coreen=False):
    """Detection automatique du texte (comic-text-detector). Renvoie un masque uint8 (0/255).
    Le detecteur donne des pixels de texte ET des blocs avec un score de confiance : on ne garde que les
    pixels situes dans un bloc retenu (les faux positifs sur les personnages n'ont aucun bloc).
    Chaque bloc est relu par l'OCR, puis :
      - texte latin : efface, sauf s'il est dans la liste "ne pas effacer" ;
      - texte coreen, japonais ou chinois : garde, sauf si coreen=True ;
      - SFX dessine (grandes lettres epaisses ; en alphabet latin, un seul mot ou le meme repete) : garde, sauf si sfx=True."""
    modeles.detecteur_cpu()
    H, W = base.shape[:2]
    seg = np.zeros((H, W), np.float32)
    _td = time.perf_counter()
    boxes, scores = [], []
    starts = lambda n: sorted(set(list(range(0, max(1, n - 1024), 768)) + [max(0, n - 1024)]))
    # GPU seulement s'il est libre : pendant une generation SDXL (detection anticipee de la page
    # suivante), on ne la ralentit pas, on reste sur le CPU
    pris = modeles.DETECT_GPU and modeles.GPU_LOCK.acquire(blocking=False)
    try:
        gpu = pris and bool(modeles.detecteur_gpu())
        profil.compte("detection_gpu" if gpu else "detection_cpu")
        for y in starts(H):
            for x in starts(W):
                t = base[y:y + 1024, x:x + 1024]; h, w = t.shape[:2]
                inp = np.zeros((1024, 1024, 3), np.float32); inp[:h, :w] = t / 255.0
                blk, s = modeles.passe_detecteur(inp.transpose(2, 0, 1)[None], gpu and modeles.gpu_utilisable())
                seg[y:y + h, x:x + w] = np.maximum(seg[y:y + h, x:x + w], s[0, 0, :h, :w])
                for b in blk[0][blk[0][:, 4] > 0.2]:
                    boxes.append([float(b[0] - b[2] / 2 + x), float(b[1] - b[3] / 2 + y), float(b[2]), float(b[3])])
                    scores.append(float(b[4]))
    finally:
        if pris:
            modeles.GPU_LOCK.release()
    profil.courant().ajoute("detection", time.perf_counter() - _td)
    keep = np.zeros((H, W), np.uint8); lines = np.zeros((H, W), np.uint8); drop = np.zeros((H, W), np.uint8)
    ign = ignore_list()
    blocs = []
    if boxes:
        for i in np.array(cv2.dnn.NMSBoxes(boxes, scores, 0.2, 0.4)).flatten():
            profil.compte("blocs_detectes")
            with etape("ocr"):
                lignes = lire_bloc(base, *boxes[i])
            blocs.append((boxes[i], scores[i], lignes, langue(lignes)))
    oublies, sfx_unis = _blocs_oublies(base, seg, [b[0] for b in blocs])
    blocs += oublies
    bulles = []   # blocs effaces poses sur un fond uni : on y cherche aussi les petits signes ("...", "!")
    # langue de la page, pour les blocs qui ne disent rien par eux-memes : d'apres les blocs surs, sinon d'apres tous
    langues = [l for _, sc, _, l in blocs if sc >= 0.6 and l] or [l for *_, l in blocs if l]
    page_latine = langues.count("latin") >= langues.count("autre")
    for (bx, by, bw, bh), score, lignes, lang in blocs:
        latin = lang == "latin" or (page_latine and (lang is None or _latin_douteux(lignes)))
        dessine, uni = genre_bloc(base, seg, bx, by, bw, bh, score)
        dessine = dessine or [bx, by, bw, bh] in sfx_unis or _sfx_isole(seg, bx, by, bw, bh, score, lignes)
        if lang == "latin":   # titre ou cri stylise : du texte ; "BOOM", "TAP TAP" : un SFX comme les autres
            dessine = dessine and onomatopee([t for t, c in lignes if c >= 0.5])
        if dessine:
            ok = sfx and (score >= 0.3 or _surete(seg, bx, by, bw, bh) >= OUBLI_SUR) \
                and not (score < 0.6 and _pixels_epars(seg, bx, by, bw, bh))
        elif latin:
            ok = score >= 0.6 and not _dans_la_liste(lignes, ign)
        else:  # coreen, japonais, chinois : un bloc incertain ne compte que s'il est pose sur un fond uni (bulle)
            ok = (coreen and (score >= 0.6 or uni >= FOND_UNI)
                  and not _petits_caracteres(seg, bx, by, bw, bh))
        if not ok and score < 0.6 and (dessine or latin or uni < FOND_UNI):
            # bloc incertain = SFX OU titre stylise (SOUND SWORD!, IRON CROW!...) : on relit plus large,
            # et on garde seulement les lignes ou l'OCR trouve un vrai mot en alphabet latin
            with etape("ocr"):
                lues = lignes_latines(base, bx, by, bw, bh, ign)
            qs = [q for q, _ in lues]
            if dessine and not sfx and _relu_sfx(lues, (bx, by, bw, bh)):
                qs = []
                drop[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)] = 1   # ne rien en laisser prendre
            profil.compte("blocs_gardes" if qs else "blocs_ignores")
            with etape("masques"):
                for q in qs:  # la ligne lue par l'OCR couvre aussi les lettres que le detecteur rate
                    _title_shape(base, seg, q, lines)
            # seules les lignes lues comptent, pas tout le cadre du bloc
            # (sinon un visage ou un titre coreen voisin peut etre pris avec)
            continue
        profil.compte("blocs_gardes" if ok else "blocs_ignores")
        if ok:
            x0, y0 = max(int(bx) - 8, 0), max(int(by) - 8, 0)
            keep[y0:int(by + bh) + 8, x0:int(bx + bw) + 8] = 1
            if uni >= FOND_UNI:
                bulles.append((bx, by, bw, bh))
        elif not any(b[0] == [bx, by, bw, bh] for b in oublies):   # un bloc refait ne refuse rien a ses voisins
            drop[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)] = 1
    with etape("masques"):
        signes = np.zeros((H, W), np.uint8)
        for b in bulles:
            _petits_signes(base, seg, b, signes)
        signes[(drop > 0) & (keep == 0)] = 0
        return _masque_final(base, seg, keep, lines, drop, seuil, aire_min, signes)


def _masque_final(base, seg, keep, lines, drop, seuil, aire_min, signes):
    # garde chaque forme de lettre entiere des qu'elle touche un bloc retenu (sinon la 1re lettre
    # d'un titre stylise peut etre coupee au bord du cadre)
    raw = (seg > seuil).astype(np.uint8)
    lab0, n0 = ndimage.label(cv2.dilate(raw, np.ones((3, 3), np.uint8)))
    if n0:
        hit = np.unique(lab0[(keep > 0) & (raw > 0)])
        m = (raw * np.isin(lab0, hit[hit > 0])).astype(np.uint8)
    else:
        m = raw
    m = np.maximum(m, lines)
    m[(drop > 0) & (keep == 0)] = 0  # rien d'un bloc refuse, meme s'il touche un bloc garde
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, np.nonzero(sizes >= aire_min)[0] + 1).astype(np.uint8)
    # ignore les petits groupes isoles (faux positifs : reflets, points...)
    glab, gn = ndimage.label(cv2.dilate(m, np.ones((25, 25), np.uint8)))
    if gn:
        gsz = ndimage.sum(m, glab, range(1, gn + 1))
        m = (m * np.isin(glab, np.nonzero(gsz >= 4 * aire_min)[0] + 1)).astype(np.uint8)
    m = lettres.completer(base, m, (drop > 0) & (keep == 0))
    m = np.maximum(m, signes)   # apres le tri par taille : un point fait moins de aire_min pixels
    # agrandit pour couvrir le contour blanc / l'anti-aliasing autour des lettres
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) * 255
    return grow_effects(base, m)


def _title_shape(base, seg, quad, out):
    """Masque d'un titre stylise qui suit la silhouette des lettres : le cadre de l'OCR (qui couvre
    tout le mot) est reduit a une bande d'environ 8 px autour des lettres reperees par le detecteur
    et par GrabCut (decoupage automatique de forme)."""
    H, W = base.shape[:2]
    q = quad.astype(np.int32)
    x0, y0 = max(q[:, 0].min() - 12, 0), max(q[:, 1].min() - 12, 0)
    x1, y1 = min(q[:, 0].max() + 12, W), min(q[:, 1].max() + 12, H)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return
    crop = cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_RGB2BGR); s = seg[y0:y1, x0:x1]
    quadm = np.zeros(s.shape, np.uint8); cv2.fillPoly(quadm, [q - [x0, y0]], 1)
    fg = (s > 0.2).astype(np.uint8)
    gm = np.full(s.shape, cv2.GC_PR_BGD, np.uint8)
    gm[quadm == 0] = cv2.GC_BGD; gm[s > 0.2] = cv2.GC_PR_FGD; gm[s > 0.6] = cv2.GC_FGD
    if (gm == cv2.GC_BGD).any() and ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).any():
        try:
            cv2.grabCut(crop, gm, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
            fg |= ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            pass
    if not fg.any():
        fg = quadm
    band = quadm & cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], band)


def grow_effects(base, mask):
    """Ajoute au masque les effets colles au texte (echo, ombre portee, lueur) quand le fond
    autour est uni ou presque (bulles). Le contour fonce de la bulle n'est jamais pris."""
    H, W = mask.shape
    out = mask.copy()
    lab, _ = ndimage.label(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        y0, y1 = max(sl[0].start - 45, 0), min(sl[0].stop + 45, H)
        x0, x1 = max(sl[1].start - 45, 0), min(sl[1].stop + 45, W)
        o8 = ((lab[y0:y1, x0:x1] == i) & (mask[y0:y1, x0:x1] > 0)).astype(np.uint8)
        # fond mesure assez loin des lettres (40 px), au-dela de l'echo/ombre eventuel
        el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ring = (cv2.dilate(o8, el(81)) > 0) & ~(cv2.dilate(o8, el(61)) > 0)
        reg = base[y0:y1, x0:x1].astype(np.float32)
        px = reg[ring]
        if len(px) < 50:
            continue
        med = np.median(px, 0)
        if (np.abs(px - med).max(1) < 25).mean() < 0.75:
            continue  # fond detaille : on laisse l'IA gerer
        add = _effects(reg, o8, med)
        if add is not None:
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], add * 255)
    return out


def _effects(reg, o8, med):
    """Pixels d'effet colles au texte (ecart leger au fond, pas un trait fonce), en ne gardant que
    les formes qui restent autour du texte : un trait de case ou un bord de bulle qui traverse
    toute la zone touche le bord du cadre et est donc ignore."""
    diff = np.abs(reg - med).max(2)
    halo = ((diff > 7) & (diff < 110) & (o8 == 0)).astype(np.uint8)
    hl, hn = ndimage.label(cv2.morphologyEx(halo, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    if not hn:
        return None
    touch = set(np.unique(hl[cv2.dilate(o8, np.ones((15, 15), np.uint8)) > 0])) - {0}
    e = 5
    edge = set(np.unique(np.concatenate([hl[:e].ravel(), hl[-e:].ravel(), hl[:, :e].ravel(), hl[:, -e:].ravel()])))
    near = cv2.dilate(o8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0
    keep = []
    for k in touch - edge:  # un echo/une ombre reste pres du texte ; un trait decoratif part plus loin
        comp = hl == k
        if near[comp].mean() >= 0.9:
            keep.append(k)
    if not keep:
        return None
    return cv2.dilate(np.isin(hl, keep).astype(np.uint8), np.ones((5, 5), np.uint8))


IGNORE_FILE = os.path.join(MODELS_DIR, "ne_pas_effacer.txt")
DEFAULT_IGNORE = """# Textes a ne jamais effacer (un par ligne) : titres de serie, logos dans le decor, credits...
# Un bloc est garde s'il ne contient QUE ce texte (ou un morceau) : un dialogue qui le cite est quand meme efface.
RANKER'S RETURN
Crescent Moon
The Indomitable Martial King
REDICE STUDIO
EXTEN STUDIO
"""


def read_ignore():
    if not os.path.exists(IGNORE_FILE):
        with open(IGNORE_FILE, "w", encoding="utf-8") as f:
            f.write(DEFAULT_IGNORE)
    with open(IGNORE_FILE, encoding="utf-8") as f:
        return f.read()


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def ignore_list():
    return [n for n in (_norm(l) for l in read_ignore().splitlines() if not l.strip().startswith("#")) if len(n) >= 3]


def _asian(s):  # caracteres coreens / chinois / japonais (l'OCR lit le coreen comme du chinois)
    return sum(1 for c in s if "ᄀ" <= c <= "ᇿ" or "㄰" <= c <= "㆏" or "가" <= c <= "힯"
               or "぀" <= c <= "ヿ" or "一" <= c <= "鿿")


def keep_line(txt, ign):
    """Faux si la ligne lue est du coreen (credits, titre) ou un texte de la liste 'ne pas effacer'."""
    h, lat = _asian(txt), len(re.findall(r"[A-Za-z]", txt))
    if h >= 2 or (h == 1 and lat < 6):
        return False
    n = _norm(txt)
    for e in ign:
        if len(n) >= 4 and (n in e or (e[:8] in n and len(n) <= len(e) + 6)):
            return False
    return True


def lire_bloc(base, bx, by, bw, bh):
    """Toutes les lignes que l'OCR trouve dans le bloc : [(texte, confiance)]. Meme les illisibles comptent (texte
    vide, confiance 0) : l'OCR ne connait pas le coreen, et c'est justement a ca qu'on le reconnait."""
    H, W = base.shape[:2]
    y0, y1 = max(int(by) - 6, 0), min(int(by + bh) + 6, H)
    x0, x1 = max(int(bx) - 6, 0), min(int(bx + bw) + 6, W)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return []
    res, _ = modeles.ocr()(cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_RGB2BGR), text_score=0.0)
    return [(t, float(c)) for _, t, c in res or []]


_FORMES = "口一二三■□●○"   # carres et traits lus dans un dessin ou une ponctuation : ne prouvent aucune langue


def langue(lignes):
    """"latin", "autre" (coreen, japonais, chinois) ou None si rien ne permet de le dire ("...", "!", rien de lu)."""
    utiles = [(t, c) for t, c in lignes if not t or re.search(r"\w", t.translate({ord(f): None for f in _FORMES}))]
    if not utiles:
        return None
    # une vraie ligne en alphabet latin est lue avec une confiance >= 0.85 ; du coreen, rarement au-dessus de 0.7
    lues = [(sum(map(len, re.findall(r"[A-Za-z\u00c0-\u024f]{2,}", t))), c) for t, c in utiles
            if c >= 0.8 and _asian(t) == 0 and re.search(r"[A-Za-z\u00c0-\u024f]{2,}", t)]
    if lues and 2 * len(lues) >= len(utiles) and (sum(n for n, _ in lues) >= 4 or min(c for _, c in lues) >= 0.9):
        return "latin"
    return "autre" if any(not re.fullmatch(r"[\d\W]+", t) for t, _ in utiles) else None


def _latin_douteux(lignes):
    """Des lettres latines mal lues (police manuscrite) et rien d'asiatique : sur une page en alphabet latin, c'est
    un dialogue comme les autres."""
    return (any(c >= 0.5 and re.search(r"[A-Za-z]{2,}", t) for t, c in lignes)
            and not any(c >= 0.8 and _asian(t.translate({ord(f): None for f in _FORMES})) for t, c in lignes))


FOND_UNI = 0.97       # part du pourtour du texte dans une meme couleur : au-dela, texte pose dans une bulle
SFX_SCORE_MAX = 0.92  # au-dessus, le detecteur est sur que c'est du texte ecrit, pas dessine (SFX : <= 0.88)
SFX_HAUTEUR = 70      # hauteur des lettres (px, page de 720 de large) : dialogue ~25-55, SFX ~60-260
PETIT_HAUTEUR = 26    # credits, mentions legales
SFX_TRAIT = 14        # epaisseur des traits : dialogue ~4-13, SFX ~11-28


def genre_bloc(base, seg, bx, by, bw, bh, score):
    """(True si le bloc est un SFX dessine, part du pourtour des lettres dans une meme couleur). Un SFX a de grandes
    lettres, ou des traits epais poses sur le dessin."""
    H, W = seg.shape
    x0, y0 = max(int(bx) - 8, 0), max(int(by) - 8, 0)
    x1, y1 = min(int(bx + bw) + 8, W), min(int(by + bh) + 8, H)
    X0, Y0, X1, Y1 = max(x0 - 20, 0), max(y0 - 20, 0), min(x1 + 20, W), min(y1 + 20, H)
    m = np.zeros((max(Y1 - Y0, 0), max(X1 - X0, 0)), np.uint8)
    m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = seg[y0:y1, x0:x1] > 0.3
    if m.sum() < 40:
        return False, 0.0
    el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tour = (cv2.dilate(m, el(25)) > 0) & ~(cv2.dilate(m, el(13)) > 0)
    px = base[Y0:Y1, X0:X1][tour].astype(np.float32)
    uni = float((np.abs(px - np.median(px, 0)).max(1) < 25).mean()) if len(px) >= 50 else 0.0
    if score >= SFX_SCORE_MAX or uni >= 0.995:   # cri en grosses lettres dans une bulle : du texte
        return False, uni
    ech = _echelle(W)
    hauts = _hauteurs(m)
    haut = float(np.median(hauts)) if hauts else 0.0
    trait = 2 * float(np.percentile(cv2.distanceTransform(m, cv2.DIST_L2, 5)[m > 0], 95))
    return (haut >= SFX_HAUTEUR * ech or (trait >= SFX_TRAIT * ech and uni < FOND_UNI)
            # lettres de tailles tres differentes, sur le dessin
            or (bool(hauts) and max(hauts) >= 1.4 * SFX_HAUTEUR * ech and uni < 0.9)), uni


def _echelle(W):
    """Les tailles en pixels sont donnees pour une page de 720 de large."""
    return min(max(W / 720, 0.8), 2.5)


def _hauteurs(m):
    """Hauteur de chaque lettre (ou groupe de lettres collees) d'un masque."""
    lab, n = ndimage.label(cv2.dilate(m, np.ones((7, 7), np.uint8)))
    aires = ndimage.sum(m, lab, range(1, n + 1))
    return [sl[0].stop - sl[0].start - 6 for sl, a in zip(ndimage.find_objects(lab), aires) if a > 60]


def _sfx_isole(seg, bx, by, bw, bh, score, lignes):
    """SFX pose sur un fond calme, donc sans dessin autour pour le trahir : tres grandes lettres que l'OCR ne lit
    pas, dans un bloc incertain."""
    if score >= 0.6 or len(lignes) > 1:
        return False
    m = seg[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)] > 0.3
    return max(_hauteurs(m.astype(np.uint8)), default=0) >= 1.2 * SFX_HAUTEUR * _echelle(seg.shape[1])


def _surete(seg, bx, by, bw, bh):
    """Probabilite moyenne des pixels de texte du bloc."""
    s = seg[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)]
    return float(s[s > 0.3].mean()) if (s > 0.3).any() else 0.0


def _pixels_epars(seg, bx, by, bw, bh):
    """Feuillage, racines, reflets pris pour un SFX : quelques pixels peu surs, eparpilles dans un grand bloc (3 % du
    bloc, surete 0.5-0.65). Un vrai SFX en remplit au moins 13 %."""
    s = seg[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)]
    return s.size > 0 and float((s > 0.3).mean()) < 0.05 and _surete(seg, bx, by, bw, bh) < 0.7


def _petits_caracteres(seg, bx, by, bw, bh):
    """Credits et mentions legales coreens : lettres bien plus petites qu'un dialogue. Un texte coupe par le bord de
    la page parait petit aussi : il n'est pas concerne."""
    H, W = seg.shape
    x0, y0, x1, y1 = max(int(bx), 0), max(int(by), 0), min(int(bx + bw), W), min(int(by + bh), H)
    if y0 < 15 or y1 > H - 15:
        return False
    hauts = _hauteurs((seg[y0:y1, x0:x1] > 0.3).astype(np.uint8))
    return bool(hauts) and 10 <= max(hauts) <= PETIT_HAUTEUR * _echelle(W)


SFX_SEUL = 60     # hauteur des lettres d'un SFX sur fond calme (dialogue : <= 56)
OUBLI_SUR_GRAND = 0.67   # tres grandes lettres : le detecteur en est moins sur
OUBLI_SUR = 0.8   # probabilite moyenne des pixels d'un texte oublie (vrais textes : 0.82-0.97, dessin : 0.3-0.8)


def _blocs_oublies(base, seg, boites):
    """Le detecteur rate parfois le bloc d'un texte dont il voit pourtant tous les pixels (bulle entiere, texte
    coupe par le bord de la page, SFX). On refait ici un bloc autour de ces pixels, s'ils sont surs et s'il s'agit
    d'un texte lisible sur fond uni, ou d'un SFX. Renvoie (blocs, boites des SFX poses sur un fond uni)."""
    H, W = seg.shape
    m = (seg > 0.3).astype(np.uint8)
    vu = np.zeros((H, W), bool)
    for bx, by, bw, bh in boites:
        vu[max(int(by) - 8, 0):int(by + bh) + 8, max(int(bx) - 8, 0):int(bx + bw) + 8] = True
    out, sfx_unis = [], []   # score 0.6 = sur ; 0.59 = SFX, ou titre stylise que lignes_latines saura lire

    def essayer(zone, y, x, ecart, couper):
        lab, _ = ndimage.label(cv2.dilate(zone, np.ones((ecart, ecart), np.uint8)))
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            g = (lab[sl] == i) & (zone[sl] > 0)
            Y, X = y + sl[0].start, x + sl[1].start
            coin = np.s_[Y:Y + g.shape[0], X:X + g.shape[1]]
            sur = float(seg[coin][g].mean())
            if g.sum() < 160 or vu[coin][g].mean() > 0.5 or sur < (OUBLI_SUR if g.sum() < 3000 else OUBLI_SUR_GRAND):
                continue
            ys, xs = np.nonzero(g)
            b = [float(X + xs.min()), float(Y + ys.min()), float(np.ptp(xs) + 1), float(np.ptp(ys) + 1)]
            dessine, uni = genre_bloc(base, seg, *b, 0.6)
            if dessine and couper:   # un SFX et une petite bulle voisine peuvent se toucher : un par un
                essayer(g.astype(np.uint8), Y, X, 13, False)
            elif dessine:
                out.append((b, 0.59, [], None))
            elif uni >= FOND_UNI and sur >= OUBLI_SUR:
                with etape("ocr"):
                    lignes = lire_bloc(base, *b)
                if len(lignes) < 2 and not any(c >= 0.5 for _, c in lignes) \
                        and max(_hauteurs(g.astype(np.uint8)), default=0) >= SFX_SEUL * _echelle(W):
                    sfx_unis.append(b)   # grosses lettres seules et illisibles sur un fond calme : SFX
                    out.append((b, 0.59, [], None))
                elif lignes or (sur >= 0.9 and uni >= 0.995):   # l'OCR ne voit parfois rien dans une petite bulle
                    out.append((b, 0.6, lignes, langue(lignes)))

    essayer(m, 0, 0, 25, True)
    profil.compte("blocs_oublies", len(out))
    return out, sfx_unis


def _petits_signes(base, seg, boite, out):
    """Points, "...", "!" et lettre isolee d'un texte efface, dans une bulle unie : trop petits ou trop loin pour
    etre gardes autrement. Seules les petites formes entourees par la couleur de la bulle comptent, a la hauteur
    des lignes de texte."""
    H, W = seg.shape
    bx, by, bw, bh = boite
    e = _echelle(W)
    x0, y0 = max(int(bx - 40 * e), 0), max(int(by - 4), 0)
    x1, y1 = min(int(bx + bw + 40 * e), W), min(int(by + bh + 4), H)
    m = (seg[y0:y1, x0:x1] > 0.3).astype(np.uint8)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    tour = (cv2.dilate(m, el) > 0) & ~(cv2.dilate(m, np.ones((13, 13), np.uint8)) > 0)
    reg = base[y0:y1, x0:x1].astype(np.float32)
    if tour.sum() < 50:
        return
    ecart = np.abs(reg - np.median(reg[tour], 0)).max(2)
    lab, _ = ndimage.label(ecart > 40, structure=np.ones((3, 3)))
    signes = np.zeros(m.shape, bool)
    lettres = np.unique(lab[m > 0])
    voisins = np.isin(lab, lettres[lettres > 0])   # lettres deja trouvees, et les points les uns par les autres
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) <= 12 * e:
            voisins[sl] |= lab[sl] == i
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        # une forme qui touche le bord du cadre continue dehors : bord de bulle, dessin
        if (h > 45 * e or w > 45 * e or sl[1].start == 0 or sl[1].stop == x1 - x0
                or (sl[0].start == 0 and y0 > 0) or (sl[0].stop == y1 - y0 and y1 < H)):
            continue
        forme = lab[sl] == i
        if forme.sum() < 4:
            continue
        a, b, c, d = max(sl[0].start - 5, 0), sl[0].stop + 5, max(sl[1].start - 5, 0), sl[1].stop + 5
        autour = lab[a:b, c:d] != i
        # isole de tout le reste, sauf des lettres deja trouvees
        libre = (ecart[a:b, c:d] < 25) | (cv2.dilate(voisins[a:b, c:d].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if libre[autour].mean() > 0.9:
            signes[sl] |= forme
    # sur une ligne de texte, a cote d'une lettre ou d'un autre signe (sinon : eclat du bord de la bulle)
    g = int(22 * e) | 1
    suite, _ = ndimage.label(cv2.dilate((signes | (m > 0)).astype(np.uint8), np.ones((5, g), np.uint8)))
    signes &= np.isin(suite, np.unique(suite[m > 0]))
    out[y0:y1, x0:x1] |= signes


def _dans_la_liste(lignes, ign):
    """Vrai si le bloc ne contient que du texte de la liste 'ne pas effacer'."""
    lues = [t for t, c in lignes if c >= 0.5]
    garder = [t for t in lues if not keep_line(t, ign)]
    return bool(garder) and not any(keep_line(t, ign) and re.search(r"[A-Za-z]{2,}", t) for t in lues)


# mots courts souvent cries en grosses lettres sur le dessin : du dialogue, pas une onomatopee
MOTS_DITS = set("""no yes yeah stop wait run go die help hey what why who where how now never please sorry thanks hello
father mother brother sister master sir boss you me him her them us quickly move attack fire
non oui arrete arretez attends attendez cours courez meurs aide quoi pourquoi qui comment jamais pardon merci
pere mere frere soeur maitre patron vite attaque feu""".split())


def onomatopee(textes):
    """Vrai si un texte latin dessine sur l'image est un SFX : un seul mot, ou le meme repete ("TAP TAP"). Plusieurs
    mots differents font une phrase ou un titre."""
    mots = re.findall(r"[a-z]+", unicodedata.normalize("NFKD", " ".join(textes)).encode("ascii", "ignore").decode().lower())
    # les lettres etirees ou mal decoupees d'un meme cri ("RRNY", "R", "R") ne comptent pas comme des mots
    longs = {m for m in mots if len(m) >= 3} or set(mots)
    return len(longs) == 1 and not longs & MOTS_DITS


def _relu_sfx(lues, boite):
    """Relecture large d'un bloc incertain : ne juger que les lignes de meme taille que celle du bloc, une bulle
    voisine peut avoir ete lue avec."""
    haut = [(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])), q, t) for q, t in lues]
    bx, by, bw, bh = boite
    dedans = [h for h, q, _ in haut if bx - 8 <= q[:, 0].mean() <= bx + bw + 8 and by - 8 <= q[:, 1].mean() <= by + bh + 8]
    return not dedans or onomatopee([t for h, _, t in haut if h >= 0.6 * max(dedans)])


def lignes_latines(base, bx, by, bw, bh, ign=()):
    """Lignes de texte latin lues par l'OCR dans le bloc (mot >= 2 lettres, confiance >= 0.8) : (cadre, texte),
    en coordonnees de la page. Liste vide = pas du texte latin (ex. SFX coreen)."""
    _ocr = modeles.ocr()
    H, W = base.shape[:2]
    # marge haute : le detecteur ne voit souvent qu'une ligne d'un titre sur deux (IRON / CROW!)
    py, px = int(max(20, 1.3 * bh)), int(max(20, 0.3 * bw))
    y0, y1 = max(int(by) - py, 0), min(int(by + bh) + py, H)
    x0, x1 = max(int(bx) - px, 0), min(int(bx + bw) + px, W)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return []
    # unclip_ratio 1.3 : cadres serres autour des lettres (le masque est agrandi plus tard)
    res, _ = _ocr(cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_RGB2BGR), unclip_ratio=1.3)
    return [(np.array(q, np.float32) + [x0, y0], txt) for q, txt, conf in res or []
            if float(conf) >= 0.8 and any(len(w) >= 2 for w in re.findall(r"[A-Za-z]+", txt))
            and keep_line(txt, ign)]
