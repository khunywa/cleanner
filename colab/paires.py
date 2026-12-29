"""Fabrique les paires d'entrainement a partir des chapitres « ... - switch » d'un Google Drive (entrainer_flux2.ipynb).

Des carres de dessin sans texte sont decoupes dans les pages, un faux texte est pose dessus, puis la zone est pre-remplie
comme dans l'app : l'IA doit retrouver le dessin d'origine. Quelques vraies zones de texte servent a juger a l'oeil."""
import gc, io, json, os, random, re, sys, time, zipfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)
if os.path.join(RACINE, "colab") not in sys.path:
    sys.path.insert(0, os.path.join(RACINE, "colab"))

import moteur as M                                     # noqa: E402
from moteur import modeles                             # noqa: E402
import essai                                           # noqa: E402

IMAGES_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MOTS_SFX = (
    "CRACK", "SLASH", "CLENCH", "BOOM", "THUD", "WHOOSH", "SHING",
    "CRASH", "ROAR", "ZAP", "SNAP", "CLANG", "RUMBLE", "SWOOSH", "BAM",
)
LIGNES_NARRATION = (
    ("...WITH A TOWERING WALL", "BLOCKING THEIR PATH."),
    ("THE SWORD RESONATED", "WITH AN ANCIENT POWER."),
    ("[SYSTEM NOTIFICATION]", "SKILL LEVEL INCREASED!"),
    ("NO ONE COULD PREDICT", "WHAT CAME NEXT..."),
    ("A CHILLING AURA", "FILLED THE HALL."),
    ("SLASHING THROUGH", "THE DARKNESS"),
)


def _cle_tri(nom):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", nom)]


def _vider_memoire():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# 1. RECHERCHE DES DOSSIERS '*- switch' SUR GOOGLE DRIVE
# ==============================================================================
def trouver_dossiers_switch(racine="/content/drive/MyDrive", suffixe="switch"):
    """Trouve tous les dossiers dont le nom se termine par `suffixe` (insensible a la casse)
    et qui contiennent des chapitres .zip (ou directement des images)."""
    suf = suffixe.strip().lower()
    trouves = []
    if not os.path.isdir(racine):
        raise FileNotFoundError(f"Dossier Drive introuvable : {racine}. Monte d'abord Google Drive.")

    candidats = []
    for d in sorted(os.listdir(racine), key=_cle_tri):
        p = os.path.join(racine, d)
        if os.path.isdir(p) and not d.startswith("."):
            candidats.append(p)
            # Regarde aussi 1 niveau de sous-dossier au cas ou les series sont rangees dans un dossier parent
            if not d.lower().rstrip().endswith(suf):
                try:
                    for sd in sorted(os.listdir(p), key=_cle_tri):
                        sp = os.path.join(p, sd)
                        if os.path.isdir(sp) and not sd.startswith(".") and sd.lower().rstrip().endswith(suf):
                            candidats.append(sp)
                except OSError:
                    pass

    vus = set()
    for p in candidats:
        rp = os.path.realpath(p)
        if rp in vus or not os.path.basename(p).lower().rstrip().endswith(suf):
            continue
        vus.add(rp)
        fichiers = sorted(os.listdir(p), key=_cle_tri)
        zips = [f for f in fichiers if f.lower().endswith(".zip")]
        imgs = [f for f in fichiers if f.lower().endswith(IMAGES_EXT)]
        if zips or imgs:
            trouves.append(dict(nom=os.path.basename(p), chemin=p, zips=zips, images=imgs))

    if not trouves:
        print(f"Aucun dossier se terminant par « {suffixe} » trouvé dans {racine}.")
    else:
        total_z = sum(len(x["zips"]) for x in trouves)
        total_i = sum(len(x["images"]) for x in trouves)
        print(f"Dossiers « *{suffixe} » trouvés ({len(trouves)}) :")
        for x in trouves:
            detail = f"{len(x['zips'])} chapitres .zip" if x["zips"] else f"{len(x['images'])} images directes"
            print(f"  • {x['nom']} ({detail})")
        if total_z:
            print(f"Total : {total_z} chapitres .zip prêts à être exploités.")
        elif total_i:
            print(f"Total : {total_i} images directes.")
    return trouves


def _lire_image_bytes(data):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return np.array(im)


def _iterer_pages_switch(dossiers, vues=(), max_pages_par_chapitre=12, graine=42):
    """Parcourt equitablement les series '*- switch' et leurs chapitres en alternant (round-robin)."""
    rng = random.Random(graine)
    files_par_serie = []
    for info in dossiers:
        items = []
        if info["zips"]:
            zips = list(info["zips"])
            rng.shuffle(zips)
            for zf in zips:
                items.append(("zip", info["nom"], os.path.join(info["chemin"], zf)))
        elif info["images"]:
            imgs = list(info["images"])
            rng.shuffle(imgs)
            items.append(("dir", info["nom"], [os.path.join(info["chemin"], f) for f in imgs]))
        if items:
            files_par_serie.append(items)

    while any(files_par_serie):
        for items in files_par_serie:
            if not items:
                continue
            mode, serie, src = items.pop(0)
            if mode == "zip":
                ch_nom = os.path.splitext(os.path.basename(src))[0]
                try:
                    with zipfile.ZipFile(src) as z:
                        noms = sorted(
                            (n for n in z.namelist()
                             if n.lower().endswith(IMAGES_EXT) and "__MACOSX" not in n
                             and not os.path.basename(n).startswith(".")),
                            key=_cle_tri,
                        )
                        if len(noms) > 2:
                            noms = noms[1:-1] or noms   # evite souvent les pages de garde/credits tout en haut/bas
                        choix = list(noms)
                        rng.shuffle(choix)
                        for n in choix[:max_pages_par_chapitre]:
                            if f"{serie} / {ch_nom} / {os.path.basename(n)}" in vues:
                                continue
                            try:
                                rgb = _lire_image_bytes(z.read(n))
                                yield f"{serie} / {ch_nom} / {os.path.basename(n)}", rgb
                            except Exception:
                                continue
                except (zipfile.BadZipFile, OSError):
                    continue
            else:
                for p in src[:max_pages_par_chapitre]:
                    try:
                        with open(p, "rb") as fh:
                            rgb = _lire_image_bytes(fh.read())
                        yield f"{serie} / {os.path.basename(p)}", rgb
                    except Exception:
                        continue


# ==============================================================================
# 2. GENERATION DE TEXTES / SFX / WATERMARKS SYNTHETIQUES SUR VRAI DECOR PROPRE
# ==============================================================================
def _charger_police(taille):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ):
        if os.path.exists(cand):
            try:
                return ImageFont.truetype(cand, int(taille))
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=int(taille))
    except TypeError:
        return ImageFont.load_default()


def generer_texte_synthetique(clean_rgb, rng=None):
    """Pose un texte/SFX/filigrane realiste de webtoon sur un carre de dessin propre `clean_rgb`.
    Renvoie (dirty_rgb uint8, mask_u8 0/255) ou l'exterieur du masque est strictement identique a `clean_rgb`."""
    if rng is None:
        rng = np.random.default_rng()
    H, W = clean_rgb.shape[:2]
    calque = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    genre = rng.choice(["sfx", "sfx_traits", "narration", "tag"], p=[0.35, 0.20, 0.30, 0.15])

    if genre == "sfx":
        mot = str(rng.choice(MOTS_SFX))
        taille = int(rng.integers(max(44, W // 11), max(72, W // 6)))
        police = _charger_police(taille)
        tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        bb = d.textbbox((0, 0), mot, font=police, stroke_width=6)
        tw, th = max(1, bb[2] - bb[0]), max(1, bb[3] - bb[1])
        x = int(rng.integers(max(24, W // 8), max(25, W - tw - W // 8)))
        y = int(rng.integers(max(24, H // 6), max(25, H - th - H // 6)))
        c_fill = tuple(int(v) for v in rng.choice([
            (255, 255, 255, 255), (255, 230, 90, 255), (235, 95, 255, 255),
            (95, 225, 255, 255), (255, 90, 75, 255),
        ]))
        c_bord = (20, 15, 30, 255) if sum(c_fill[:3]) > 420 else (255, 255, 255, 255)
        # Lueur externe + contour epais + remplissage
        lueur = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(lueur).text((x, y), mot, font=police, fill=c_fill, stroke_width=10, stroke_fill=c_fill)
        lueur = lueur.filter(ImageFilter.GaussianBlur(radius=6))
        d.text((x, y), mot, font=police, fill=c_fill, stroke_width=5, stroke_fill=c_bord)
        comb = Image.alpha_composite(lueur, tmp)
        angle = float(rng.uniform(-22, 22))
        comb = comb.rotate(angle, resample=Image.BICUBIC, center=(x + tw // 2, y + th // 2))
        calque = Image.alpha_composite(calque, comb)

    elif genre == "sfx_traits":
        # Onomatopee dessinee au pinceau (style hangul / traits calligraphiques epais sur le decor)
        tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        cx = int(rng.integers(W // 4, 3 * W // 4))
        cy = int(rng.integers(H // 4, 3 * H // 4))
        nb_glyphs = int(rng.integers(2, 5))
        c_in = tuple(int(v) for v in rng.choice([(255, 255, 255, 255), (255, 210, 80, 255), (180, 235, 255, 255)]))
        c_out = (18, 18, 24, 255)
        for g in range(nb_glyphs):
            gx = cx + (g - nb_glyphs // 2) * int(W * 0.13)
            gy = cy + int(rng.integers(-35, 36))
            for _ in range(int(rng.integers(3, 6))):
                x1 = gx + int(rng.integers(-38, 39))
                y1 = gy + int(rng.integers(-45, 46))
                x2 = gx + int(rng.integers(-38, 39))
                y2 = gy + int(rng.integers(-45, 46))
                ep = int(rng.integers(7, 14))
                d.line([(x1, y1), (x2, y2)], fill=c_out, width=ep + 6)
                d.line([(x1, y1), (x2, y2)], fill=c_in, width=ep)
        calque = Image.alpha_composite(calque, tmp)

    elif genre == "narration":
        lignes = LIGNES_NARRATION[int(rng.integers(0, len(LIGNES_NARRATION)))]
        taille = int(rng.integers(max(22, W // 26), max(34, W // 18)))
        police = _charger_police(taille)
        tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        cy = int(rng.integers(H // 4, 3 * H // 4 - 40))
        for idx, lig in enumerate(lignes):
            bb = d.textbbox((0, 0), lig, font=police, stroke_width=3)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            lx = max(16, (W - tw) // 2 + int(rng.integers(-30, 31)))
            ly = cy + idx * (th + 10)
            d.text((lx + 2, ly + 2), lig, font=police, fill=(0, 0, 0, 210), stroke_width=4, stroke_fill=(0, 0, 0, 210))
            d.text((lx, ly), lig, font=police, fill=(248, 250, 255, 255), stroke_width=2, stroke_fill=(25, 30, 45, 240))
        calque = Image.alpha_composite(calque, tmp)

    else:
        # Filigrane / tag de site (vrai PNG de models/tags si disponible, sinon cartouche semi-transparent)
        tags_png = []
        if os.path.isdir(M.TAGS_DIR):
            tags_png = [os.path.join(M.TAGS_DIR, f) for f in os.listdir(M.TAGS_DIR) if f.lower().endswith(".png")]
        pose = False
        if tags_png:
            try:
                tp = Image.open(str(rng.choice(tags_png))).convert("RGBA")
                larg = int(rng.integers(max(150, W // 4), max(220, W // 2)))
                haut = max(24, round(tp.height * larg / max(1, tp.width)))
                tp = tp.resize((larg, haut), Image.LANCZOS)
                op = float(rng.uniform(0.6, 0.95))
                r, g, b, a = tp.split()
                a = a.point(lambda p: int(p * op))
                tp = Image.merge("RGBA", (r, g, b, a))
                x = int(rng.integers(20, max(21, W - larg - 20)))
                y = int(rng.integers(20, max(21, H - haut - 20)))
                calque.alpha_composite(tp, (x, y))
                pose = True
            except Exception:
                pose = False
        if not pose:
            tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(tmp)
            bw, bh = int(rng.integers(180, 300)), int(rng.integers(34, 52))
            x = int(rng.integers(24, max(25, W - bw - 24)))
            y = int(rng.integers(24, max(25, H - bh - 24)))
            d.rounded_rectangle([x, y, x + bw, y + bh], radius=bh // 2, fill=(115, 45, 190, 185), outline=(230, 210, 255, 210), width=2)
            police = _charger_police(max(16, bh // 2))
            d.text((x + 18, y + bh // 5), "MANHWASCANS.COM", font=police, fill=(255, 255, 255, 235))
            calque = Image.alpha_composite(calque, tmp)

    arr_c = np.array(calque)
    alpha = arr_c[..., 3:4].astype(np.float32) / 255.0
    mask_raw = (arr_c[..., 3] > 12).astype(np.uint8) * 255
    if int((mask_raw > 0).sum()) < 200:
        # Secours garanti si jamais une police/position tombait hors cadre
        cv2.putText(mask_raw, "CRACK!", (W // 5, H // 2), cv2.FONT_HERSHEY_DUPLEX, 1.8, 255, 5, cv2.LINE_AA)
        dirty = clean_rgb.copy()
        cv2.putText(dirty, "CRACK!", (W // 5, H // 2), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 245, 220), 4, cv2.LINE_AA)
    else:
        dirty = np.clip(arr_c[..., :3].astype(np.float32) * alpha + clean_rgb.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)

    # Meme dilatation legere que le detecteur de cleanner autour des lettres
    mask_u8 = cv2.dilate(mask_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # Garantit que rien hors du masque n'a ete touche
    dirty = np.where(mask_u8[..., None] > 0, dirty, clean_rgb)
    return dirty, mask_u8


def _pre_remplir_comme_app(dirty_rgb, mask_u8):
    """Applique exactement le meme elargissement de masque, fondu alpha et pre-remplissage LaMa que M.prepare_zone."""
    side = dirty_rgb.shape[0]
    zone = (0, 0, side, mask_u8.copy())
    crop, cm, alpha, pre = M.prepare_zone(dirty_rgb, zone)
    return crop, cm, alpha, pre


# ==============================================================================
# 3. EXTRACTION DU DATASET ET DES ZONES DE TEST DEPUIS LES ZIPS '*- switch'
# ==============================================================================
def _extraire_carres_propres(base, mask_interdit, cote_max=768, max_par_page=3, rng=None):
    """Decoupe jusqu'a `max_par_page` carres 100% propres (sans aucun texte/bulle/tag proche)
    contenant du vrai dessin (exclut les bandes blanches ou noires unies entre les cases)."""
    if rng is None:
        rng = np.random.default_rng()
    H, W = base.shape[:2]
    cote = min(cote_max, W, H)
    if cote < 384:
        return []
    # Marge de securite de 65 px autour de tout texte/tag existant
    excl = cv2.dilate((mask_interdit > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (131, 131))) > 0
    pas_y = max(128, cote // 2)
    candidats = []
    for y0 in range(0, max(1, H - cote + 1), pas_y):
        xs = sorted(set([0, max(0, (W - cote) // 2), max(0, W - cote)]))
        for x0 in xs:
            if excl[y0:y0 + cote, x0:x0 + cote].any():
                continue
            crop = base[y0:y0 + cote, x0:x0 + cote]
            # Verifie qu'il y a du vrai dessin (traits, degrades, couleurs) et pas juste une gouttiere blanche/noire
            gris = crop.mean(axis=2)
            ecart = float(gris.std())
            bords = float(np.abs(cv2.Laplacian(gris.astype(np.float32), cv2.CV_32F)).mean())
            part_unie = max(float((gris > 247).mean()), float((gris < 8).mean()))
            if ecart >= 18.0 and bords >= 2.2 and part_unie <= 0.65:
                score = min(ecart, 75.0) + 2.5 * min(bords, 25.0)
                candidats.append((score, y0, x0))

    if not candidats:
        return []
    candidats.sort(reverse=True)
    retenus = []
    for _, y0, x0 in candidats:
        if any(abs(y0 - py) < cote * 0.65 for py, _ in retenus):
            continue
        retenus.append((y0, x0))
        if len(retenus) >= max_par_page:
            break
    return [base[y0:y0 + cote, x0:x0 + cote].copy() for y0, x0 in retenus]


def preparer_donnees_switch(
    racine_drive="/content/drive/MyDrive",
    dossier_travail="/content/drive/MyDrive/cleanner_train",
    suffixe="switch",
    nb_train=200,
    nb_val=12,
    nb_test_reelles=6,
    graine=42,
):
    """Prepare et met en cache sur Google Drive :
      - `reelles` : vraies zones de texte/SFX sur decor extraites des chapitres '*- switch' ;
      - `val`     : zones de validation avec verite terrain exacte (pour mesurer le PSNR / erreur L1) ;
      - `train`   : paires d'entrainement auto-supervisees extraites des chapitres '*- switch'.
    Si les donnees sont deja presentes sur le Drive, elles sont rechargees instantanement (reprise auto)."""
    essai.preparer()
    dossiers = trouver_dossiers_switch(racine_drive, suffixe=suffixe)
    if not dossiers:
        raise RuntimeError(f"Aucun dossier se terminant par '{suffixe}' trouvé dans {racine_drive}.")

    d_data = os.path.join(dossier_travail, "donnees")
    for sous in ("train", "val", "reelles"):
        os.makedirs(os.path.join(d_data, sous), exist_ok=True)
    idx_path = os.path.join(d_data, "index.json")

    # "vues" : pages deja lues, pour ne pas ressortir les memes dessins a la reprise
    etat = {"train": [], "val": [], "reelles": [], "vues": []}
    if os.path.exists(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as f:
                lu = json.load(f)
            for k in ("train", "val", "reelles"):
                etat[k] = [e for e in lu.get(k, []) if os.path.exists(os.path.join(d_data, e["pre"]))]
            etat["vues"] = sorted(set(lu.get("vues", [])) | {e["source"] for k in ("train", "val", "reelles") for e in etat[k]})
        except Exception:
            pass

    if len(etat["train"]) >= nb_train and len(etat["val"]) >= nb_val and len(etat["reelles"]) >= nb_test_reelles:
        modeles._lama = modeles._det = modeles._ocr = None
        print(
            f"Données déjà prêtes sur Drive : {len(etat['train'])} train, "
            f"{len(etat['val'])} validation, {len(etat['reelles'])} zones réelles."
        )
        return d_data, etat

    print(
        f"Extraction depuis les chapitres « *{suffixe} » vers {d_data}...\n"
        f"Objectif : {nb_train} zones d'entraînement, {nb_val} zones de validation (vérité terrain), "
        f"{nb_test_reelles} vraies zones SFX/texte à nettoyer."
    )
    rng = np.random.default_rng(graine)
    t0 = time.time()

    def sauver_index():
        tmp = idx_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(etat, f, ensure_ascii=False, indent=1)
        os.replace(tmp, idx_path)

    for source, base in _iterer_pages_switch(dossiers, vues=set(etat["vues"]), graine=graine):
        besoin_reel = len(etat["reelles"]) < nb_test_reelles
        besoin_propre = len(etat["val"]) < nb_val or len(etat["train"]) < nb_train
        if not besoin_reel and not besoin_propre:
            break
        etat["vues"].append(source)

        if len(etat["vues"]) % 10 == 0:
            sauver_index()
        mask_txt = M.detect_text(base, sfx=True, coreen=True)
        mask_tag = M.detect_tags(base)[0]
        mask_tot = np.maximum(mask_txt, mask_tag)

        # A) Vraies zones de texte/SFX posees sur un dessin complexe (pour la comparaison visuelle reelle)
        if besoin_reel and mask_tot.any():
            art, _ = M.split_bubbles(base, mask_tot)
            if art.any():
                zs = sorted(M.zones(art), key=lambda z: -int((z[3] > 0).sum()))
                for z in zs:
                    x0, y0, side, zm = z
                    ratio = float((zm > 0).mean())
                    crop_cand = base[y0:y0 + side, x0:x0 + side]
                    if 0.015 <= ratio <= 0.30 and float(crop_cand.mean(2).std()) >= 22.0:
                        crop, cm, alpha, pre = M.prepare_zone(base, z)
                        k = len(etat["reelles"])
                        f_crop = f"reelles/crop_{k:03d}.png"
                        f_pre = f"reelles/pre_{k:03d}.png"
                        f_mask = f"reelles/mask_{k:03d}.png"
                        Image.fromarray(crop).save(os.path.join(d_data, f_crop))
                        Image.fromarray(pre).save(os.path.join(d_data, f_pre))
                        Image.fromarray(cm).save(os.path.join(d_data, f_mask))
                        etat["reelles"].append(dict(
                            id=k, source=source, crop=f_crop, pre=f_pre, mask=f_mask,
                            side=int(side),
                        ))
                        print(f"  [Zone réelle {k + 1}/{nb_test_reelles}] {source}", flush=True)
                        break

        # B) Carres de pur dessin manhwa sans aucun texte -> paires exactes (texte synthetique + LaMa -> vrai dessin)
        if besoin_propre:
            propres = _extraire_carres_propres(base, mask_tot, cote_max=768, max_par_page=3, rng=rng)
            for clean_crop in propres:
                if len(etat["val"]) < nb_val:
                    cible = "val"
                    k = len(etat["val"])
                elif len(etat["train"]) < nb_train:
                    cible = "train"
                    k = len(etat["train"])
                else:
                    break

                dirty, mask_u8 = generer_texte_synthetique(clean_crop, rng=rng)
                _, cm, _, pre = _pre_remplir_comme_app(dirty, mask_u8)

                f_gt = f"{cible}/gt_{k:04d}.png"
                f_dirty = f"{cible}/dirty_{k:04d}.png"
                f_pre = f"{cible}/pre_{k:04d}.png"
                f_mask = f"{cible}/mask_{k:04d}.png"
                Image.fromarray(clean_crop).save(os.path.join(d_data, f_gt))
                if cible == "val":
                    Image.fromarray(dirty).save(os.path.join(d_data, f_dirty))
                Image.fromarray(pre).save(os.path.join(d_data, f_pre))
                Image.fromarray(cm).save(os.path.join(d_data, f_mask))

                entree = dict(
                    id=k, source=source, gt=f_gt, pre=f_pre, mask=f_mask,
                    side=int(clean_crop.shape[0]),
                )
                if cible == "val":
                    entree["dirty"] = f_dirty
                etat[cible].append(entree)

                fait = len(etat["train"]) + len(etat["val"])
                total_attendu = nb_train + nb_val
                if fait % 10 == 0 or fait == total_attendu:
                    sauver_index()
                    ecoule = time.time() - t0
                    print(
                        f"  [Dataset {fait}/{total_attendu}] train={len(etat['train'])}/{nb_train}, "
                        f"val={len(etat['val'])}/{nb_val} ({ecoule:.0f} s)",
                        flush=True,
                    )

    sauver_index()
    # Libere le tagger et les modeles CPU avant l'entrainement GPU
    modeles._lama = None
    modeles._det = None
    modeles._ocr = None
    _vider_memoire()
    print(
        f"\nExtraction terminée en {(time.time() - t0) / 60:.1f} min : "
        f"{len(etat['train'])} train, {len(etat['val'])} val, {len(etat['reelles'])} zones réelles."
    )
    return d_data, etat
