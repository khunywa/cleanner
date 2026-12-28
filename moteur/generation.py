"""Regeneration des zones de dessin par SDXL Inpainting (plusieurs variantes par zone)."""
import time
import numpy as np, torch
from PIL import Image
import profil
from profil import etape
from . import modeles
from .remplissage import prepare_zone


NEG = ("text, letters, words, typography, watermark, logo, signature, speech bubble, "
       "blurry, lowres, jpeg artifacts, deformed")
DEFAULT_PROMPT = "manhwa webtoon panel, detailed background, sharp clean lineart, cel shading, high quality"

# niveau -> etapes de calcul, variantes par zone, guidance, passe de finition
QUALITES = {
    "rapide": dict(steps=15, variantes=2, guidance=6.0, finition=False),
    "normal": dict(steps=25, variantes=4, guidance=6.5, finition=False),
    "max":    dict(steps=40, variantes=6, guidance=7.0, finition=True),
}


def _sdxl(zi, on_step, **kw):
    """Un appel SDXL, decoupe en preparation / debruitage / VAE decode grace aux rappels de fin
    d'etape (synchronises avec le GPU uniquement quand un profil mesure)."""
    p = profil.courant()
    ts = []

    def cb(pp, i, t, kws):
        profil.sync(); ts.append(time.perf_counter())
        if on_step:
            on_step()
        return kws
    t0 = time.perf_counter()
    out = modeles.pipe()(callback_on_step_end=cb, **kw).images[0]
    t1 = time.perf_counter()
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
    modeles.pipe()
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
    modeles.activite()
    return crop, alpha, res


def steps_per_variant(qualite):
    q = QUALITES[qualite]
    return q["steps"] + (int(q["steps"] * 0.35) if q["finition"] else 0)
