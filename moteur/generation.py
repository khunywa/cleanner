"""Regeneration des zones de dessin par l'IA choisie (SDXL par defaut), plusieurs variantes par zone."""
import time
from contextlib import contextmanager
import numpy as np, torch
from PIL import Image
import profil
from profil import etape
from . import ias, modeles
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


# FLUX.2, FLUX 3 et Z-Image sont faites pour peu d'etapes : en ajouter n'apporte rien. (etapes par niveau)
PAS = {"klein": dict(rapide=4, normal=4, max=6), "zimage": dict(rapide=8, normal=8, max=12),
       "flux3": dict(rapide=8, normal=16, max=16)}
# elles lisent une phrase, pas une liste de mots-cles
PHRASE = ("Webtoon panel artwork without any lettering. Repaint the smudged area as finished background artwork: "
          "continue the surrounding lines, colors, speed lines and shading seamlessly, in the same drawing style. "
          "No text, no letters, no logo, no new character.")


def _phrase(prompt):
    return PHRASE + (f" The background shows: {prompt}." if prompt else "")


def _paquets(pp, image):
    """Image -> latents de FLUX ranges en jetons (1, n, canaux), comme dans la boucle de calcul."""
    vae = pp.vae
    x = torch.from_numpy(np.array(image)).to(modeles.APPAREIL, vae.dtype).permute(2, 0, 1)[None] / 127.5 - 1
    z = vae.encode(x).latent_dist.mode()
    b, c, h, w = z.shape
    z = z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
    m = vae.bn.running_mean.view(1, -1, 1, 1).to(z)
    e = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z)
    return ((z - m) / e).flatten(2).transpose(1, 2)


@contextmanager
def _masque_flux(sch, propres, masque, on_step):
    """FLUX 3 n'a pas de masque : a chaque etape, on remet le vrai decor hors du masque (avec le bruit du
    moment), comme le fait l'outil officiel de FLUX.2. L'IA ne peut donc changer que l'interieur."""
    vrai, bruit = sch.step, []

    def step(noise_pred, t, sample, *a, **k):
        if not bruit:
            bruit.append(sample.clone())            # 1re etape : que du bruit
        out = vrai(noise_pred, t, sample, *a, **k)[0]
        s = sch.sigmas[sch.step_index].to(out)
        connu = (1 - s) * propres.to(out) + s * bruit[0].to(out)
        m = masque.to(out)
        if on_step:
            on_step(None, sch.step_index, t, {})
        return (connu * (1 - m) + out * m,)
    sch.step = step
    try:
        yield
    finally:
        del sch.step


def _appel(ia, pp, cb, prompt, image, masque, steps, guidance, strength, seed, cache):
    """Un calcul par l'IA `ia`. `cache` garde ce qui ne change pas d'une variante a l'autre de la zone."""
    fam = ias.fiche(ia)["famille"]
    g = torch.Generator(modeles.APPAREIL).manual_seed(int(seed))
    if fam == "sdxl":
        return pp(prompt=prompt or DEFAULT_PROMPT, negative_prompt=NEG, image=image, mask_image=masque,
                  strength=strength, num_inference_steps=steps, guidance_scale=guidance, generator=g,
                  callback_on_step_end=cb).images[0]
    if fam == "flux3":
        if "propres" not in cache:
            with torch.no_grad():
                cache["propres"] = _paquets(pp, image)
            m = masque.resize((masque.width // 16, masque.height // 16), Image.BOX)
            cache["masque"] = torch.from_numpy((np.array(m) > 0).astype(np.float32)).reshape(1, -1, 1)
        with _masque_flux(pp.scheduler, cache["propres"], cache["masque"], cb):
            return pp(prompt_embeds=modeles.texte(ia, _phrase(prompt), garder=not prompt), image=image, height=image.height, width=image.width,
                      num_inference_steps=steps, generator=g, output="images")[0]
    return pp(prompt_embeds=modeles.texte(ia, _phrase(prompt), garder=not prompt), image=image, mask_image=masque, strength=1.0, num_inference_steps=steps,
              guidance_scale=0.0 if fam == "zimage" else 1.0, generator=g, callback_on_step_end=cb).images[0]


def _calcul(zi, on_step, ia, **kw):
    """Un appel a l'IA, decoupe en preparation / debruitage / VAE decode grace aux rappels de fin
    d'etape (synchronises avec le GPU uniquement quand un profil mesure)."""
    p = profil.courant()
    ts = []

    def cb(pp, i, t, kws):
        profil.sync(); ts.append(time.perf_counter())
        if on_step:
            on_step()
        return kws
    pp = modeles.pipe(ia)
    t0 = time.perf_counter()
    out = _appel(ia, pp, cb, **kw)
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


def generate_zone(base, zone, seeds, qualite, prompt, on_step=None, prep=None, zi=None, ia="sdxl"):
    """Genere une variante par graine. Renvoie (original, alpha, {graine: rgb_ia uint8}).
    L'apercu fusionne s'obtient avec apercu(rgb_ia, original, alpha)."""
    side = zone[2]
    q = QUALITES[qualite]
    crop, cm, alpha, pre = prep or prepare_zone(base, zone, zi)
    t = _taille(side, ia)
    with etape("crops", zone=zi):
        bi = Image.fromarray(pre).resize((t, t), Image.LANCZOS)
        mi = Image.fromarray(cm).resize((t, t))
    prompt, steps, cache = prompt.strip(), _pas(qualite, ia), {}
    if ias.fiche(ia)["famille"] != "sdxl" and modeles.ia_chargee() != ia:
        modeles.texte(ia, _phrase(prompt), garder=not prompt)      # le lecteur d'abord, tant que la carte est vide
    modeles.pipe(ia)
    profil.compte("zones_sdxl")
    res = {}
    for s in seeds:
        kw = dict(prompt=prompt, masque=mi, steps=steps, guidance=q["guidance"], cache=cache)
        out, dv = _calcul(zi, on_step, ia, image=bi, strength=0.99, seed=s, **kw)
        if _finition(qualite, ia):  # 2e passe legere : affine les details et les raccords
            out, d2 = _calcul(zi, on_step, ia, image=out, strength=0.35, seed=s, **kw)
            dv += d2
        profil.courant().variantes.append(dv)
        profil.compte("variantes_sdxl")
        with etape("fusion", zone=zi):
            # uint8 : c'est deja le format de sortie de SDXL (sans perte) ; 4x moins de RAM que float32
            res[s] = np.array(out.resize((side, side), Image.LANCZOS))
        profil.courant().memoire()
    modeles.activite()
    return crop, alpha, res


def _taille(side, ia):
    """Cote du calcul. SDXL veut 1024 ; les IA recentes dessinent a la taille de la zone (768 a 1024) : agrandir
    une petite zone double le temps sans rien ajouter."""
    return 1024 if ias.fiche(ia)["famille"] == "sdxl" else min(1024, max(768, (side + 63) // 64 * 64))


def _pas(qualite, ia):
    return PAS.get(ias.fiche(ia)["famille"], {}).get(qualite) or QUALITES[qualite]["steps"]


def _finition(qualite, ia):
    return QUALITES[qualite]["finition"] and ias.fiche(ia)["famille"] == "sdxl"


def steps_per_variant(qualite, ia="sdxl"):
    n = _pas(qualite, ia)
    return n + (int(n * 0.35) if _finition(qualite, ia) else 0)
