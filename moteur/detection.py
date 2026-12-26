"""Detection du texte : comic-text-detector (blocs + pixels de texte), relecture OCR des blocs (coreen,
liste "ne pas effacer", titres stylises), puis masque final avec les effets colles au texte."""
import os, re, time
import numpy as np, cv2
from scipy import ndimage
import profil
from profil import etape
from . import modeles
from .modeles import MODELS_DIR


def detect_text(base, sfx=False, seuil=0.3, aire_min=40, coreen=False):
    """Detection automatique du texte (comic-text-detector). Renvoie un masque uint8 (0/255).
    Le detecteur donne des pixels de texte ET des blocs avec un score de confiance : on ne garde que les
    pixels situes dans un bloc retenu (les faux positifs sur les personnages n'ont aucun bloc).
    Chaque bloc est relu par l'OCR, puis :
      - texte latin : efface, sauf s'il est dans la liste "ne pas effacer" ;
      - texte coreen, japonais ou chinois : garde, sauf si coreen=True ;
      - SFX dessine (grandes lettres epaisses, pas en alphabet latin) : garde, sauf si sfx=True."""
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
    langues = [l for _, sc, _, l in blocs if sc >= 0.6]
    page_latine = langues.count("latin") >= langues.count("autre")
    for (bx, by, bw, bh), score, lignes, lang in blocs:
        latin = lang == "latin" or (page_latine and (lang is None or _latin_douteux(lignes)))
        dessine, uni = (False, 0.0) if lang == "latin" else genre_bloc(base, seg, bx, by, bw, bh, score)
        if dessine:
            ok = sfx and score >= 0.3
        elif latin:
            ok = score >= 0.6 and not _dans_la_liste(lignes, ign)
        else:  # coreen, japonais, chinois : un bloc incertain ne compte que s'il est pose sur un fond uni (bulle)
            ok = coreen and (score >= 0.6 or uni >= FOND_UNI)
        if not ok and score < 0.6 and (dessine or latin or uni < FOND_UNI):
            # bloc incertain = SFX coreen OU titre stylise (SOUND SWORD!, IRON CROW!...) : on relit plus large,
            # et on garde seulement les lignes ou l'OCR trouve un vrai mot en alphabet latin
            with etape("ocr"):
                qs = is_latin(base, bx, by, bw, bh, ign)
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
        else:
            drop[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)] = 1
    with etape("masques"):
        return _masque_final(base, seg, keep, lines, drop, seuil, aire_min)


def _masque_final(base, seg, keep, lines, drop, seuil, aire_min):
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
    ech = min(max(W / 720, 0.8), 2.5)
    lab, n = ndimage.label(cv2.dilate(m, np.ones((7, 7), np.uint8)))
    aires = ndimage.sum(m, lab, range(1, n + 1))
    hauts = [sl[0].stop - sl[0].start - 6 for sl, a in zip(ndimage.find_objects(lab), aires) if a > 60]
    trait = 2 * float(np.percentile(cv2.distanceTransform(m, cv2.DIST_L2, 5)[m > 0], 95))
    grand = bool(hauts) and float(np.median(hauts)) >= SFX_HAUTEUR * ech
    return grand or (trait >= SFX_TRAIT * ech and uni < FOND_UNI), uni


def _dans_la_liste(lignes, ign):
    """Vrai si le bloc ne contient que du texte de la liste 'ne pas effacer'."""
    lues = [t for t, c in lignes if c >= 0.5]
    garder = [t for t in lues if not keep_line(t, ign)]
    return bool(garder) and not any(keep_line(t, ign) and re.search(r"[A-Za-z]{2,}", t) for t in lues)


def is_latin(base, bx, by, bw, bh, ign=()):
    """Lignes de texte latin lues par l'OCR dans le bloc (mot >= 2 lettres, confiance >= 0.8),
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
    return [np.array(q, np.float32) + [x0, y0] for q, txt, conf in res or []
            if float(conf) >= 0.8 and any(len(w) >= 2 for w in re.findall(r"[A-Za-z]+", txt))
            and keep_line(txt, ign)]
