"""Lecture des PSD (image visible + calque "masque") et ecriture du resultat dans le calque de nettoyage."""
import re
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import BlendMode, Compression
from profil import etape


MASK_NAMES = {"masque", "mask"}
OUT_LAYER = "Clean texte"
TAG_PREFIXE = "Tag équipe - "   # tags poses depuis l'app : un calque chacun, jamais pris pour du texte a effacer


def is_mask(layer):
    return layer.name.strip().lower() in MASK_NAMES


def is_tag(layer):
    return layer.name.startswith(TAG_PREFIXE) and layer.kind == "pixel"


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
        elif is_tag(l):          # affiche a part dans l'app, ou il reste deplacable
            l.visible = False
    base = np.array(psd.composite(force=True).convert("RGB"))
    return base, mask


def origine(path):
    """La page d'avant nettoyage : l'image visible sans les calques de nettoyage ni les tags d'equipe."""
    psd = PSDImage.open(path)
    vus = [l for l in psd if l.visible and not is_mask(l) and not is_tag(l)]
    fond = [l for l in vus if l.name != OUT_LAYER and not CIBLE_RE.match(l.name)] or vus
    for l in psd:
        l.visible = any(l is f for f in fond)
    return np.array(psd.composite(force=True).convert("RGB"))


def calques(path):
    """Ce que l'app affiche du PSD : (calques de haut en bas, tags d'equipe [(nom, image RGBA, x, y)] de bas en haut)."""
    psd = PSDImage.open(path)
    cible = calque_cible(psd)
    noms, tags = [], []
    for l in psd:
        if is_tag(l):
            x, y, r, b = l.bbox
            if r > x and b > y:
                im = l.composite(viewport=(x, y, r, b), layer_filter=lambda _: True, apply_icc=False)
                tags.append((l.name[len(TAG_PREFIXE):], im.convert("RGBA"), x, y))
        elif not is_mask(l):
            ecrit = l is cible or (cible is None and l.name == OUT_LAYER)
            noms.append(dict(nom=l.name, visible=bool(l.visible), cible=ecrit, groupe=l.is_group()))
    return noms[::-1], tags


def ecrire_tags(path, tags):
    """Remplace les tags d'equipe du PSD par ceux-ci : [(nom, image RGBA, x, y)], du plus bas au plus haut. Chacun a
    son calque, au-dessus de tout le reste ; les autres calques ne changent pas."""
    with etape("ecriture_psd"):
        psd = PSDImage.open(path)
        for l in [l for l in psd if is_tag(l)]:
            psd.remove(l)
        for nom, im, x, y in tags:
            im = im.convert("RGBA")
            l = PixelLayer.frompil(im.convert("RGB"), psd, TAG_PREFIXE + nom, int(y), int(x))
            # vraie transparence du calque : avec une image RGBA, frompil() en ferait un masque de fusion
            rec, chans = PixelLayer._build_layer_record_and_channels(
                im, l.name, int(x), int(y), Compression.RLE,
                version=psd._record.header.version, depth=psd._record.header.depth)
            l._record.channel_info = rec.channel_info
            l._channels = chans
        psd._update_record(); psd.mark_updated()
        psd.save(path)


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
    Aucune copie de l'original n'est faite."""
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
            idx = next((i for i, ly in enumerate(psd) if is_mask(ly) or is_tag(ly)), len(psd))
        psd.insert(idx, PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), psd, OUT_LAYER, int(t), int(l)))
    for l in psd:
        if is_mask(l):
            l.visible = False
    psd.save(path)
