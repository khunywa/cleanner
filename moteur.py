"""Moteur commun : lecture des PSD, regeneration IA (LaMa + SDXL Inpainting), ecriture du calque.

Utilise par l'app web (app.py) et par la ligne de commande (clean_texte.py).
"""
import os
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")                     # evite la longue recherche au 1er lancement
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # attention rapide sur GPU AMD
import re, shutil, threading, warnings
warnings.filterwarnings("ignore")
import numpy as np, cv2, torch
from PIL import Image
from scipy import ndimage
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import BlendMode, Compression
import profil
from profil import etape

MASK_NAMES = {"masque", "mask"}
OUT_LAYER = "Clean texte"
NEG = ("text, letters, words, typography, watermark, logo, signature, speech bubble, "
       "blurry, lowres, jpeg artifacts, deformed")
DEFAULT_PROMPT = "manhwa webtoon panel, detailed background, sharp clean lineart, cel shading, high quality"

# niveau -> etapes de calcul, variantes par zone, guidance, passe de finition
QUALITES = {
    "rapide": dict(steps=15, variantes=2, guidance=6.0, finition=False),
    "normal": dict(steps=25, variantes=4, guidance=6.5, finition=False),
    "max":    dict(steps=40, variantes=6, guidance=7.0, finition=True),
}

GPU_LOCK = threading.Lock()
_pipe = _lama = _det = None
DETECTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "comictextdetector.pt.onnx")


TAGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "tags")


BACKUP = os.environ.get("CLEAN_BACKUP") == "1"                 # CLEAN_BACKUP=1 : copie l'original dans backup/ avant d'ecrire
DETECT_GPU = os.environ.get("CLEAN_DETECT_GPU", "1") != "0"   # CLEAN_DETECT_GPU=0 : toujours sur le CPU
_det_gpu = None   # None = pas encore charge ; False = indisponible (on reste sur le CPU)
_DET_GPU_LOCK = threading.Lock()   # un seul chargement (prechauffage et 1re detection simultanes)


class _Affine(torch.nn.Module):
    """BatchNorm figee (inference) = multiplication + addition. Remplace les BatchNorm du detecteur :
    MIOpen n'arrive pas a compiler son noyau BatchNorm sur cette carte (HIPRTC_ERROR_COMPILATION)."""
    def __init__(self, bn):
        super().__init__()
        sc = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        self.register_buffer("a", sc.view(1, -1, 1, 1))
        self.register_buffer("b", (bn.bias.detach() - bn.running_mean * sc).view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.a + self.b


def _detecteur_gpu():
    """Le meme modele ONNX converti pour PyTorch, sur la carte graphique (~7x plus rapide que
    onnxruntime CPU, sorties identiques a 1e-5 pres). False si indisponible."""
    global _det_gpu
    with _DET_GPU_LOCK:
        if _det_gpu is None:
            _det_gpu = _charger_detecteur_gpu()
            if _det_gpu is not False:
                try:  # compile les noyaux MIOpen (~15 s la 1re fois) avant de rendre la main
                    with torch.no_grad():
                        _det_gpu(torch.zeros(1, 3, 1024, 1024, device="cuda"))
                    torch.cuda.synchronize()
                except Exception as e:
                    print("Detection sur GPU indisponible, CPU utilise :", e); _det_gpu = False
    return _det_gpu


def _charger_detecteur_gpu():
    if DETECT_GPU and torch.cuda.is_available():
        try:
            with etape("chargement_modeles"):
                import onnx
                from onnx2torch import convert
                net = convert(onnx.load(DETECTOR)).eval()
                for mod in list(net.modules()):
                    for nom, c in list(mod.named_children()):
                        if isinstance(c, torch.nn.modules.batchnorm._BatchNorm):
                            setattr(mod, nom, _Affine(c))
                return net.cuda()
        except Exception as e:  # paquet absent, pilote... : on garde le CPU
            print("Detection sur GPU indisponible, CPU utilise :", e)
    return False


def prechauffer_detection():
    """A lancer au demarrage de l'app (dans un fil) : charge le detecteur GPU et compile ses noyaux
    (~15 s la 1re fois), pour que la 1re detection soit deja rapide. Ne prend pas GPU_LOCK : au
    demarrage aucune generation ne tourne, et une detection lancee pendant ce temps attend juste la fin
    du chargement (_DET_GPU_LOCK) au lieu de partir sur le CPU."""
    if not DETECT_GPU:
        return
    try:
        _detecteur_gpu()
    except Exception as e:
        print("Prechauffage de la detection GPU impossible :", e)


def _passe_detecteur(inp, gpu):
    """Une tuile 1024x1024 -> (blk, seg) en numpy, sur le GPU si possible sinon le CPU."""
    global _det_gpu
    if gpu:
        try:
            with torch.no_grad():
                o = _det_gpu(torch.from_numpy(inp).cuda())
            return o[0].float().cpu().numpy(), o[1].float().cpu().numpy()
        except Exception as e:
            print("Erreur du detecteur sur GPU, retour au CPU :", e); _det_gpu = False
    return _det.run(["blk", "seg"], {"images": inp})


def detect_text(base, sfx=False, seuil=0.3, aire_min=40):
    """Detection automatique du texte (comic-text-detector). Renvoie un masque uint8 (0/255).
    Le detecteur donne des pixels de texte ET des blocs avec un score de confiance : on ne garde
    que les pixels situes dans un bloc sur (>= 0.6). Les SFX dessines (score ~0.3-0.5) et les
    faux positifs sur les personnages (aucun bloc) sont ainsi ignores, sauf si sfx=True."""
    global _det
    if _det is None:
        with etape("chargement_modeles"):
            import onnxruntime as ort
            _det = ort.InferenceSession(DETECTOR, providers=["CPUExecutionProvider"])
    H, W = base.shape[:2]
    seg = np.zeros((H, W), np.float32)
    _td = __import__("time").perf_counter()
    boxes, scores = [], []
    starts = lambda n: sorted(set(list(range(0, max(1, n - 1024), 768)) + [max(0, n - 1024)]))
    # GPU seulement s'il est libre : pendant une generation SDXL (detection anticipee de la page
    # suivante), on ne la ralentit pas, on reste sur le CPU
    pris = DETECT_GPU and GPU_LOCK.acquire(blocking=False)
    try:
        gpu = pris and bool(_detecteur_gpu())
        profil.compte("detection_gpu" if gpu else "detection_cpu")
        for y in starts(H):
            for x in starts(W):
                t = base[y:y + 1024, x:x + 1024]; h, w = t.shape[:2]
                inp = np.zeros((1024, 1024, 3), np.float32); inp[:h, :w] = t / 255.0
                blk, s = _passe_detecteur(inp.transpose(2, 0, 1)[None], gpu and _det_gpu is not False)
                seg[y:y + h, x:x + w] = np.maximum(seg[y:y + h, x:x + w], s[0, 0, :h, :w])
                for b in blk[0][blk[0][:, 4] > 0.2]:
                    boxes.append([float(b[0] - b[2] / 2 + x), float(b[1] - b[3] / 2 + y), float(b[2]), float(b[3])])
                    scores.append(float(b[4]))
    finally:
        if pris:
            GPU_LOCK.release()
    profil.courant().ajoute("detection", __import__("time").perf_counter() - _td)
    keep = np.zeros((H, W), np.uint8); lines = np.zeros((H, W), np.uint8); drop = np.zeros((H, W), np.uint8)
    ign = ignore_list()
    if boxes:
        for i in np.array(cv2.dnn.NMSBoxes(boxes, scores, 0.2, 0.4)).flatten():
            bx, by, bw, bh = boxes[i]
            profil.compte("blocs_detectes")
            # bloc sur = texte ; bloc incertain = SFX coreen OU titre stylise (SOUND SWORD!, IRON CROW!...)
            # -> on lit le bloc avec un OCR : on le garde s'il contient un vrai mot en alphabet latin
            ok = scores[i] >= 0.6 or (sfx and scores[i] >= 0.3)
            if ok:
                with etape("ocr"):
                    ok_bloc = block_ok(base, bx, by, bw, bh, ign)
            if ok and not ok_bloc:
                profil.compte("blocs_ignores")
                ok = False  # bloc sur mais coreen (credits, titre) ou dans la liste "ne pas effacer"
                drop[max(int(by), 0):int(by + bh), max(int(bx), 0):int(bx + bw)] = 1
            elif not ok and scores[i] >= 0.2:
                with etape("ocr"):
                    qs = is_latin(base, bx, by, bw, bh, ign)
                profil.compte("blocs_gardes" if qs else "blocs_ignores")
                with etape("masques"):
                    for q in qs:  # la ligne lue par l'OCR couvre aussi les lettres que le detecteur rate
                        _title_shape(base, seg, q, lines)
                # bloc incertain : seules les lignes lues comptent, pas tout le cadre du bloc
                # (sinon un visage ou un titre coreen voisin peut etre pris avec)
                continue
            if ok:
                profil.compte("blocs_gardes")
                x0, y0 = max(int(bx) - 8, 0), max(int(by) - 8, 0)
                keep[y0:int(by + bh) + 8, x0:int(bx + bw) + 8] = 1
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


_ocr = None


IGNORE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "ne_pas_effacer.txt")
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


def _get_ocr():
    global _ocr
    if _ocr is None:
        with etape("chargement_modeles"):
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR()
    return _ocr


def block_ok(base, bx, by, bw, bh, ign):
    """Bloc sur : on le relit quand meme pour ecarter le coreen et la liste 'ne pas effacer'.
    Si l'OCR ne lit rien (lettres tres stylisees), on garde le bloc."""
    H, W = base.shape[:2]
    y0, y1 = max(int(by) - 6, 0), min(int(by + bh) + 6, H)
    x0, x1 = max(int(bx) - 6, 0), min(int(bx + bw) + 6, W)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return True
    res, _ = _get_ocr()(cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
    lines = [t for _, t, c in res or [] if float(c) >= 0.5]
    if not lines:
        return True
    good = [t for t in lines if keep_line(t, ign) and re.search(r"[A-Za-z]{2,}", t)]
    bad = [t for t in lines if not keep_line(t, ign)]
    return not (bad and not good)


def is_latin(base, bx, by, bw, bh, ign=()):
    """Lignes de texte latin lues par l'OCR dans le bloc (mot >= 2 lettres, confiance >= 0.8),
    en coordonnees de la page. Liste vide = pas du texte latin (ex. SFX coreen)."""
    _get_ocr()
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


def split_bubbles(base, mask):
    """Separe le masque en texte dans une bulle unie (rempli directement de sa couleur)
    et texte sur le dessin (a regenerer par l'IA). Renvoie (masque_dessin, patch_bulles ou None)."""
    art, etat = classer_bulles(base, mask)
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


def classer_bulles(base, mask, blanches=False):
    """1re partie de split_bubbles (rapide, sans LaMa) : renvoie (masque_dessin, etat). Les fonds
    simples (LaMa sur CPU) sont traites ensuite par finir_bulles(base, etat), qui peut donc tourner
    pendant que le GPU genere les zones de dessin."""
    _tc = __import__("time").perf_counter()
    H, W = mask.shape
    lab, n = ndimage.label(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))
    art = mask.copy()
    fill = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32)
    nb = 0
    simple = np.zeros((H, W), np.uint8)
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
        if uni > 0.93 and est_plate(base, y0, y1, x0, x1, o8, med):  # fond uni autour du texte -> bulle
            nb += 1
            # ajoute les effets autour du texte (echo/ombre/lueur clairs) sans toucher au contour de la bulle
            add = _effects(base[y0:y1, x0:x1].astype(np.float32), o8, med)
            if add is not None:
                own = own | (add > 0)
                o8 = own.astype(np.uint8)
            fa = cv2.GaussianBlur(cv2.dilate(o8, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)
            fill[y0:y1, x0:x1][own | (fa > 0)] = med
            A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], np.clip(fa, 0, 1))
            art[y0:y1, x0:x1][own] = 0
        elif px.std(0).mean() < 20 and med.mean() > 140:
            # fond clair et peu detaille (bulle semi-transparente, ciel, degrade...) :
            # LaMa seul le prolonge proprement, l'IA de generation risquerait d'inventer des choses
            # inclut le halo autour des lettres (lueur coloree) : tout ce qui differe du fond proche
            Y0, Y1, X0, X1 = max(y0 - 30, 0), min(y1 + 30, H), max(x0 - 30, 0), min(x1 + 30, W)
            o = np.zeros((Y1 - Y0, X1 - X0), np.uint8); o[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = o8
            near = cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
            far = near & ~(cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0)
            reg = base[Y0:Y1, X0:X1].astype(np.float32)
            bg = np.median(reg[far], 0) if far.any() else med
            halo = near & (np.abs(reg - bg).max(2) > 14)
            ext = cv2.morphologyEx((halo | (o > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            ext = cv2.dilate(ext, np.ones((5, 5), np.uint8))
            simple[Y0:Y1, X0:X1] = np.maximum(simple[Y0:Y1, X0:X1], ext * 255)
            art[y0:y1, x0:x1][own] = 0
    profil.compte("bulles_unies", nb)
    zs_simple = zones(simple) if simple.any() else []
    profil.courant().ajoute("classification", __import__("time").perf_counter() - _tc)
    return art, (fill, A, nb, zs_simple)


def finir_bulles(base, etat):
    """2e partie de split_bubbles : LaMa sur les fonds simples, puis patch compact des bulles."""
    fill, A, nb, zs_simple = etat
    for z in zs_simple:
        x0, y0, s = z[0], z[1], z[2]
        _, _, alpha, pre = prepare_zone(base, z)
        with etape("fusion"):
            R, oa = fill[y0:y0 + s, x0:x0 + s], A[y0:y0 + s, x0:x0 + s]
            R[:] = np.where((alpha > oa)[..., None], pre, R); oa[:] = np.maximum(oa, alpha)
        nb += 1
        profil.compte("zones_lama_seul")
    if not nb:
        return None
    ys, xs = np.nonzero(A)
    t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # copies (et non vues) : liberent les tableaux pleine page. float16 est exact ici : valeurs = medianes
    # de pixels 8 bits (entiers ou .5) ou pixels LaMa 8 bits, toutes representables sans erreur.
    return dict(x=int(l), y=int(t), rgb=fill[t:b, l:r].astype(np.float16), alpha=A[t:b, l:r].copy(), count=nb)


def pipe():
    global _pipe
    if _pipe is None:
        with etape("chargement_modeles", sync=True):
            from diffusers import StableDiffusionXLInpaintPipeline, DPMSolverMultistepScheduler
            _pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
                "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                torch_dtype=torch.float16, variant="fp16").to("cuda")
            _pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                _pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
            _pipe.vae.config.force_upcast = False
            _pipe.set_progress_bar_config(disable=True)
    return _pipe


def lama():
    global _lama
    if _lama is None:
        with etape("chargement_modeles"):
            from simple_lama_inpainting import SimpleLama
            _lama = SimpleLama(device=torch.device("cpu"))  # LaMa bloque sur ROCm, rapide sur CPU
    return _lama


def is_mask(layer):
    return layer.name.strip().lower() in MASK_NAMES


def _paste_alpha(dst, layer, W, H):
    # composite() et non topil() : topil() perd la transparence des calques ecrits par psd-tools
    # (zones vides relues opaques et noires). layer_filter : lit aussi un calque masque.
    l, t, r, b = layer.bbox
    if r <= l or b <= t:
        return None
    im = layer.composite(viewport=(l, t, r, b), layer_filter=lambda x: True, apply_icc=False)
    if im is None:
        return None
    a = np.array(im.convert("RGBA"))
    ys, xs = slice(max(t, 0), min(t + a.shape[0], H)), slice(max(l, 0), min(l + a.shape[1], W))
    if ys.start >= ys.stop or xs.start >= xs.stop:
        return None
    return a[ys.start - t:ys.stop - t, xs.start - l:xs.stop - l], ys, xs


def load(path):
    """Renvoie (image de base RGB, masque du calque 'masque' ou None).
    L'image de base contient tout ce qui est visible, y compris un 'Clean texte' existant."""
    with etape("lecture_psd"):
        return _load(path)


def _load(path):
    psd = PSDImage.open(path)
    W, H = psd.size
    mask = None
    for l in psd:
        if is_mask(l):
            if mask is None:
                mask = np.zeros((H, W), np.uint8)
            r = _paste_alpha(None, l, W, H)
            if r:
                a, ys, xs = r
                mask[ys, xs] = np.maximum(mask[ys, xs], (a[..., 3] > 10) * 255)
            l.visible = False
    base = np.array(psd.composite(force=True).convert("RGB"))
    return base, mask


def zones(mask):
    """Decoupe le masque en zones; renvoie [(x0, y0, cote, masque_de_la_zone_recadre)]."""
    H, W = mask.shape
    lab, n = ndimage.label(cv2.dilate(mask, np.ones((61, 61), np.uint8)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        side = min(max(y1 - y0, x1 - x0) + 160, 1024, W, H)
        side = max(side, min(512, W, H))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        zx = int(np.clip(cx - side // 2, 0, W - side)); zy = int(np.clip(cy - side // 2, 0, H - side))
        own = np.where(lab[zy:zy + side, zx:zx + side] == i, mask[zy:zy + side, zx:zx + side], 0).astype(np.uint8)
        if own.any():
            out.append((zx, zy, side, own))
    return out


_lama_lock = threading.Lock()


def prepare_zone(base, zone, zi=None):
    """Partie processeur (LaMa) : pre-remplit la zone. Peut tourner pendant que le GPU travaille
    sur la zone precedente."""
    x0, y0, side, cm = zone
    with etape("crops", zone=zi):
        crop = base[y0:y0 + side, x0:x0 + side].copy()  # copie : ne garde pas toute la page en memoire
        cm = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        alpha = cv2.GaussianBlur(cv2.dilate(cm, np.ones((7, 7), np.uint8)).astype(np.float32) / 255, (0, 0), 3)
    with _lama_lock:
        l = lama()
        with etape("lama", zone=zi):
            pre = np.array(l(Image.fromarray(crop), Image.fromarray(cm)))[:side, :side]
    return crop, cm, alpha, pre


def _sdxl(zi, on_step, **kw):
    """Un appel SDXL, decoupe en preparation / debruitage / VAE decode grace aux rappels de fin
    d'etape (synchronises avec le GPU uniquement quand un profil mesure)."""
    p = profil.courant()
    ts = []

    def cb(pp, i, t, kws):
        profil.sync(); ts.append(__import__("time").perf_counter())
        if on_step:
            on_step()
        return kws
    t0 = __import__("time").perf_counter()
    out = pipe()(callback_on_step_end=cb, **kw).images[0]
    t1 = __import__("time").perf_counter()
    if ts:
        pas = (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else 0.0
        p.ajoute("sdxl_preparation", max(0.0, ts[0] - t0 - pas), zi)
        p.ajoute("sdxl", ts[-1] - ts[0] + pas, zi)
        p.ajoute("vae_decode", t1 - ts[-1], zi)
    else:
        p.ajoute("sdxl", t1 - t0, zi)
    return out, t1 - t0


def apercu(sd, crop, alpha):
    """Apercu d'une variante fusionnee avec l'original (calcule a la demande, rien n'est stocke)."""
    return (sd.astype(np.float32) * alpha[..., None] + crop * (1 - alpha[..., None])).astype(np.uint8)


def generate_zone(base, zone, seeds, qualite, prompt, on_step=None, prep=None, zi=None):
    """Genere une variante par graine. Renvoie (original, alpha, {graine: rgb_ia uint8}).
    L'apercu fusionne s'obtient avec apercu(rgb_ia, original, alpha)."""
    side = zone[2]
    q = QUALITES[qualite]
    crop, cm, alpha, pre = prep or prepare_zone(base, zone, zi)
    with etape("crops", zone=zi):
        bi = Image.fromarray(pre).resize((1024, 1024), Image.LANCZOS)
        mi = Image.fromarray(cm).resize((1024, 1024))
    prompt = prompt.strip() or DEFAULT_PROMPT
    pipe()
    profil.compte("zones_sdxl")
    res = {}
    for s in seeds:
        g = torch.Generator("cuda").manual_seed(int(s))
        out, dv = _sdxl(zi, on_step, prompt=prompt, negative_prompt=NEG, image=bi, mask_image=mi, strength=0.99,
                        num_inference_steps=q["steps"], guidance_scale=q["guidance"], generator=g)
        if q["finition"]:  # 2e passe legere : affine les details et les raccords
            out, d2 = _sdxl(zi, on_step, prompt=prompt, negative_prompt=NEG, image=out, mask_image=mi, strength=0.35,
                            num_inference_steps=q["steps"], guidance_scale=q["guidance"], generator=g)
            dv += d2
        profil.courant().variantes.append(dv)
        profil.compte("variantes_sdxl")
        with etape("fusion", zone=zi):
            # uint8 : c'est deja le format de sortie de SDXL (sans perte) ; 4x moins de RAM que float32
            res[s] = np.array(out.resize((side, side), Image.LANCZOS))
        profil.courant().memoire()
    return crop, alpha, res


def steps_per_variant(qualite):
    q = QUALITES[qualite]
    return q["steps"] + (int(q["steps"] * 0.35) if q["finition"] else 0)


def backup(path):
    d = os.path.join(os.path.dirname(os.path.abspath(path)), "backup")
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, os.path.basename(path))
    if not os.path.exists(dst):
        shutil.copy2(path, dst)
    return dst


CIBLE_RE = re.compile(r"^\s*clean\s*[-–—]", re.I)   # "Clean - Unywa", "clean-xxx"...


def calque_cible(psd):
    """Calque de nettoyage de l'utilisateur ("Clean - Unywa"...), dans lequel le resultat est ecrit
    directement. Seulement un calque de pixels simple (pas de masque, d'effet, d'opacite ou de mode
    de fusion) : ses pixels sont alors exactement ce qu'on relit, rien ne peut etre perdu.
    None sinon -> le resultat va dans un calque 'Clean texte' a part, comme avant."""
    for l in psd:
        if l.name == OUT_LAYER or is_mask(l) or not CIBLE_RE.match(l.name):
            continue
        if (l.kind == "pixel" and not l.has_mask() and not l.has_vector_mask() and not l.has_effects()
                and l.opacity == 255 and l.fill_opacity == 255 and l.blend_mode == BlendMode.NORMAL
                and not l.clipping):
            return l
    return None


def apply_patches(path, patches):
    """patches : [(x0, y0, rgb_ia (cote x cote x 3), alpha (cote x cote, 0..1))].
    Ecrit dans le calque de nettoyage de l'utilisateur ("Clean - Unywa") s'il existe, en y fusionnant
    aussi un ancien calque 'Clean texte' ; sinon dans le calque 'Clean texte' (cree s'il n'existe pas).
    Pas de copie de l'original (sauf CLEAN_BACKUP=1)."""
    with etape("ecriture_psd"):
        return _apply_patches(path, patches)


def _coller(rgb, A, x0, y0, sd, al):
    """Pose une image (sd, alpha al) par-dessus (rgb, A) : fusion "normale" a alpha non premultiplie."""
    h, w = al.shape
    R, oa = rgb[y0:y0 + h, x0:x0 + w], A[y0:y0 + h, x0:x0 + w]
    na = al + oa * (1 - al)
    R[:] = np.where(na[..., None] > 0,
                    (sd * al[..., None] + R * (oa * (1 - al))[..., None]) / np.maximum(na, 1e-6)[..., None], R)
    oa[:] = na


def _ecrire_dans_cible(psd, path, cible, old, patches, W, H):
    """Remplace les pixels du calque cible par : ses pixels + ancien 'Clean texte' + patches.
    Le calque garde tout le reste (nom, couleur, verrous, ID, position dans la pile, visibilite)."""
    rgb = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32)
    boites = []
    for l in [cible] + old:  # le calque de l'utilisateur d'abord, l'ancien resultat par-dessus
        r = _paste_alpha(None, l, W, H)
        if r:
            a, ys, xs = r
            _coller(rgb, A, xs.start, ys.start, a[..., :3].astype(np.float32), a[..., 3].astype(np.float32) / 255)
            boites.append((ys.start, ys.stop, xs.start, xs.stop))
    for x0, y0, sd, al in patches:
        _coller(rgb, A, x0, y0, sd.astype(np.float32), al.astype(np.float32))
        boites.append((y0, y0 + al.shape[0], x0, x0 + al.shape[1]))
    if not boites:
        return
    t, b = min(x[0] for x in boites), max(x[1] for x in boites)
    l, r = min(x[2] for x in boites), max(x[3] for x in boites)
    a8 = np.clip(np.round(A[t:b, l:r] * 255), 0, 255).astype(np.uint8)
    rgba = np.dstack([np.clip(np.round(rgb[t:b, l:r]), 0, 255).astype(np.uint8), a8])
    rec, chans = PixelLayer._build_layer_record_and_channels(
        Image.fromarray(rgba, "RGBA"), cible.name, int(l), int(t), Compression.RLE,
        version=psd._record.header.version, depth=psd._record.header.depth)
    cr = cible._record
    cr.top, cr.left, cr.bottom, cr.right = rec.top, rec.left, rec.bottom, rec.right
    cr.channel_info = rec.channel_info
    cible._channels = chans
    for l in old:
        psd.remove(l)
    for l in psd:
        if is_mask(l):
            l.visible = False
    psd._update_record(); psd.mark_updated()
    psd.save(path)


def _apply_patches(path, patches):
    if BACKUP:
        backup(path)
    psd = PSDImage.open(path)
    W, H = psd.size
    rgb = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32)
    old = [l for l in psd if l.name == OUT_LAYER]
    cible = calque_cible(psd)
    if cible is not None:
        return _ecrire_dans_cible(psd, path, cible, old, patches, W, H)
    idx = None
    if old:
        idx = list(psd).index(old[0])
        r = _paste_alpha(None, old[0], W, H)
        if r:
            a, ys, xs = r
            rgb[ys, xs] = a[..., :3]; A[ys, xs] = a[..., 3] / 255
        for l in old:
            psd.remove(l)
    for x0, y0, sd, al in patches:
        h, w = al.shape
        R, oa = rgb[y0:y0 + h, x0:x0 + w], A[y0:y0 + h, x0:x0 + w]
        na = al + oa * (1 - al)
        R[:] = np.where(na[..., None] > 0,
                        (sd * al[..., None] + R * (oa * (1 - al))[..., None]) / np.maximum(na, 1e-6)[..., None], R)
        oa[:] = na
    a8 = np.clip(A * 255, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(a8)
    if len(ys):
        t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rgba = np.dstack([np.clip(rgb[t:b, l:r], 0, 255).astype(np.uint8), a8[t:b, l:r]])
        if idx is None:
            idx = next((i for i, ly in enumerate(psd) if is_mask(ly)), len(psd))
        psd.insert(idx, PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), psd, OUT_LAYER, int(t), int(l)))
    for l in psd:
        if is_mask(l):
            l.visible = False
    psd.save(path)
