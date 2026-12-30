"""Entraine SDXL, RORem et FLUX.2 klein a retrouver le dessin sous le texte, sur les paires de paires.py
(entrainer_flux2.ipynb), puis compare toutes les IA.

Chaque resultat est un petit fichier LoRA (sdxl, rorem ou klein.safetensors) a poser dans models/loras/ : l'app propose
alors l'IA « entraînée » correspondante."""
import gc, hashlib, json, math, os, random, shutil, time

import numpy as np
import torch
from PIL import Image

import essai
import moteur as M
from moteur import generation, ias, modeles

BASE = "black-forest-labs/FLUX.2-klein-base-4B"
# attention des 5 blocs doubles ET des 20 blocs simples (l'essentiel du modele)
CIBLES = (r"(transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
          r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))")


def _vider():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _chapitre(e):
    return " / ".join(e["source"].split(" / ")[:2])


def lire_paires(travail):
    """(dossier, entrainement, test, vraies zones). Aucun chapitre de test ni dessin en double dans l'entrainement."""
    d = os.path.join(travail, "donnees")
    try:
        with open(os.path.join(d, "index.json"), encoding="utf-8") as f:
            etat = json.load(f)
    except OSError:
        raise RuntimeError("Pas de paires sur ton Drive : lance d'abord la case 2.") from None
    test, vus, train = etat["val"], set(), []
    reserves = {_chapitre(e) for e in test}
    for e in etat["train"]:
        if _chapitre(e) in reserves:
            continue
        try:
            with open(os.path.join(d, e["gt"]), "rb") as f:
                h = hashlib.sha1(f.read()).digest()
        except OSError:
            continue
        if h not in vus:
            vus.add(h); train.append(e)
    print(f"{len(train)} paires pour apprendre, {len(test)} pour vérifier, {len(etat['reelles'])} vraies zones "
          f"({len(etat['train']) - len(train)} mises de côté : même chapitre que les tests, ou en double).")
    return d, train, test, etat["reelles"]


def _pipe(dossier, **k):
    from diffusers import Flux2KleinInpaintPipeline
    return Flux2KleinInpaintPipeline.from_pretrained(dossier, **{**dict(text_encoder=None, tokenizer=None, transformer=None, vae=None), **k})


def _encoder(p, d, e, taille, app, miroir=False):
    def im(c, mode, filtre):
        x = Image.open(os.path.join(d, e[c])).convert(mode).resize((taille, taille), filtre)
        return x.transpose(Image.FLIP_LEFT_RIGHT) if miroir else x
    pp = lambda x: p.image_processor.preprocess(x, height=taille, width=taille).to(app, p.vae.dtype)
    vrai = p._encode_vae_image(pp(im("gt", "RGB", Image.LANCZOS)), generator=None)
    cond, cid = p.prepare_image_latents([pp(im("pre", "RGB", Image.LANCZOS))], 1, None, app, torch.bfloat16)
    m = p.mask_processor.preprocess(im("mask", "L", Image.NEAREST), height=taille, width=taille)
    m = p.prepare_mask_latents(m, 1, 1, taille, taille, torch.float32, app)
    ids = torch.cat([p._prepare_latent_ids(vrai).to(app), cid.to(app)], dim=1)
    return [x.cpu() for x in (p._pack_latents(vrai).float(), cond, ids, m)]


def _perte(tr, ex, sigma, bruit, texte, tids, app):
    vrai, cond, ids, m = (x.to(app) for x in ex)
    x = ((1 - sigma) * vrai + sigma * bruit).to(torch.bfloat16)
    with torch.autocast(app, dtype=torch.bfloat16):
        v = tr(hidden_states=torch.cat([x, cond.to(torch.bfloat16)], 1), timestep=sigma.view(1).to(torch.bfloat16),
               guidance=None, encoder_hidden_states=texte, txt_ids=tids, img_ids=ids, return_dict=False)[0][:, :vrai.size(1)]
    # la zone sous le texte compte bien plus que le reste, que l'app garde tel quel
    w = 0.1 + 0.9 * m
    return (((v.float() - (bruit - vrai)) ** 2) * w).sum() / (w.sum() * vrai.size(-1))


class _Klein:
    """FLUX.2 klein : on entraine la version *base*, et le resultat s'applique a la version rapide."""
    cibles, taille, accum = CIBLES, 768, 4
    reperes = (0.35, 0.6, 0.85)

    def __init__(self, ia, app, base):
        self.ia, self.app, self.d = ia, app, ias.dossier(ia)
        if base is None:
            from huggingface_hub import snapshot_download
            print("Téléchargement de la version à entraîner (≈ 8 Go)…", flush=True)
            base = snapshot_download(BASE, allow_patterns=["transformer/*"])
        self.base = base

    def images(self, d, train, test, taille):
        from diffusers import AutoencoderKLFlux2, Flux2KleinInpaintPipeline
        app = self.app
        t = modeles.texte(self.ia, generation._phrase(""), garder=True)
        self.texte = (t[0] if isinstance(t, (list, tuple)) else t).to(app, torch.bfloat16)
        self.tids = Flux2KleinInpaintPipeline._prepare_text_ids(self.texte).to(app)
        p = _pipe(self.d, vae=AutoencoderKLFlux2.from_pretrained(self.d, subfolder="vae", torch_dtype=torch.bfloat16)).to(app)
        return ([_encoder(p, d, e, taille, app, m) for e in train for m in (False, True)],
                [_encoder(p, d, e, taille, app) for e in test])

    def reseau(self):
        from diffusers import Flux2Transformer2DModel
        return Flux2Transformer2DModel.from_pretrained(self.base, subfolder="transformer", torch_dtype=torch.bfloat16)

    def moment(self):
        # l'app calcule en 4 etapes, surtout dans le bruit fort : on y tire plus souvent
        return torch.sigmoid(torch.randn((), device=self.app) + 0.4).clamp(0.02, 0.98)

    def perte(self, net, e, s, bruit, apprend=False):
        return _perte(net, e, torch.as_tensor(s, device=self.app), bruit, self.texte, self.tids, self.app)

    def ecrire(self, dossier, lora, nom):
        from diffusers import Flux2KleinInpaintPipeline
        Flux2KleinInpaintPipeline.save_lora_weights(dossier, transformer_lora_layers=lora, weight_name=nom)


class _Sdxl:
    """SDXL Inpainting et RORem : meme reseau (9 canaux : dessin bruite, masque, dessin troue)."""
    cibles, taille, accum = ["to_q", "to_k", "to_v", "to_out.0"], 1024, 2
    reperes = (300, 550, 800)

    def __init__(self, ia, app, base):
        self.ia, self.app, self.d = ia, app, ias.dossier(ia)
        self.k = dict(variant=ias.fiche(ia)["variante"])

    def images(self, d, train, test, taille):
        from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLInpaintPipeline
        app = self.app
        p = StableDiffusionXLInpaintPipeline.from_pretrained(self.d, unet=None, vae=None, torch_dtype=torch.float32, **self.k).to(app)
        # la phrase de l'app ; parfois celle qu'elle demande d'eviter, car l'app calcule les deux
        self.textes = [[x.to(app, torch.bfloat16) for x in p.encode_prompt(t, device=app, do_classifier_free_guidance=False)[::2]]
                       for t in (generation.DEFAULT_PROMPT, generation.NEG)]
        self.sch = DDPMScheduler.from_config(p.scheduler.config)
        del p; _vider()
        vae = AutoencoderKL.from_pretrained(self.d, subfolder="vae", torch_dtype=torch.float32, **self.k).to(app)
        self.tid = torch.tensor([[taille, taille, 0, 0, taille, taille]], device=app, dtype=torch.bfloat16)

        def une(e, miroir=False):
            def im(c, mode, filtre):
                x = Image.open(os.path.join(d, e[c])).convert(mode).resize((taille, taille), filtre)
                return np.array(x.transpose(Image.FLIP_LEFT_RIGHT) if miroir else x)
            vers = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(app)
            m = torch.from_numpy((im("mask", "L", Image.NEAREST) > 127).astype(np.float32))[None, None]
            z = lambda x: (vae.encode(x).latent_dist.mode() * vae.config.scaling_factor).cpu()
            vrai = z(vers(im("gt", "RGB", Image.LANCZOS)))
            troue = z(vers(im("pre", "RGB", Image.LANCZOS)) * (m.to(app) < 0.5))
            return [vrai, troue, torch.nn.functional.interpolate(m, size=vrai.shape[-2:])]
        return [une(e, m) for e in train for m in (False, True)], [une(e) for e in test]

    def reseau(self):
        from diffusers import UNet2DConditionModel
        return UNet2DConditionModel.from_pretrained(self.d, subfolder="unet", torch_dtype=torch.bfloat16, **self.k)

    def moment(self):
        return int(torch.randint(20, 1000, ()))

    def perte(self, net, e, t, bruit, apprend=False):
        vrai, troue, m = (x.to(self.app) for x in e)
        t = torch.tensor([t], device=self.app)
        x = self.sch.add_noise(vrai, bruit, t)
        texte, resume = self.textes[1 if apprend and random.random() < 0.1 else 0]
        with torch.autocast(self.app, dtype=torch.bfloat16):
            v = net(torch.cat([x, m, troue], 1).to(torch.bfloat16), t, encoder_hidden_states=texte,
                    added_cond_kwargs=dict(text_embeds=resume, time_ids=self.tid), return_dict=False)[0]
        but = self.sch.get_velocity(vrai, bruit, t) if self.sch.config.prediction_type == "v_prediction" else bruit
        w = 0.1 + 0.9 * m
        return (((v.float() - but) ** 2) * w).sum() / (w.sum() * vrai.size(1))

    def ecrire(self, dossier, lora, nom):
        from diffusers import StableDiffusionXLInpaintPipeline
        StableDiffusionXLInpaintPipeline.save_lora_weights(dossier, unet_lora_layers=lora, weight_name=nom)


ENTRAINABLES = dict(sdxl=_Sdxl, rorem=_Sdxl, klein=_Klein)


def _carte():
    if not torch.cuda.is_available():
        raise SystemExit("Pas de carte graphique : Exécution > Modifier le type d'exécution > GPU L4.")
    go = torch.cuda.get_device_properties(0).total_memory / 2**30
    if go < 20:
        raise SystemExit(f"Cette carte n'a que {go:.0f} Go : il faut une L4 (Exécution > Modifier le type d'exécution).")


def entrainer_tous(travail, choix=("klein", "sdxl", "rorem"), **k):
    """L'une apres l'autre. Une IA qui echoue n'arrete pas les autres."""
    if k.get("appareil", "cuda") == "cuda":
        _carte()
    faits = {}
    for n, ia in enumerate(choix, 1):
        print(f"\n=== {ias.fiche(ia)['nom']} ({n}/{len(choix)}) ===", flush=True)
        try:
            faits[ia] = entrainer(travail, ia=ia, **k)
        except Exception as e:
            faits[ia] = None; print(f"ÉCHEC : {type(e).__name__} : {str(e)[:300]}", flush=True)
        with modeles.GPU_LOCK:
            modeles.oublier_ia(ia)
        _vider()
    return faits


def entrainer(travail, pas=600, rang=16, lr=1e-4, taille=None, sauver=50, appareil="cuda", base=None, ia="klein"):
    """Renvoie le chemin du fichier entraine, ou None. Une relance reprend au dernier point sauve."""
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    app = appareil
    if app == "cuda":
        _carte(); torch.cuda.reset_peak_memory_stats()
    d, train, test, _ = lire_paires(travail)
    if len(train) < 40 and app == "cuda":
        raise SystemExit(f"Seulement {len(train)} paires utilisables : il en faut au moins 40, et plutôt 200. Relance la case 2.")
    sortie = os.path.join(travail, "loras"); os.makedirs(sortie, exist_ok=True)
    nom = ia + ".safetensors"
    fichier, reprise = os.path.join(sortie, nom), os.path.join(sortie, f"reprise_{ia}.pt")
    etat = None
    if os.path.exists(reprise):
        etat = torch.load(reprise, map_location="cpu", weights_only=True)
        if etat["rang"] != rang or etat["pas_total"] != pas:
            print("Réglages différents : l'entraînement repart de zéro."); etat = None
        elif etat["pas"] >= pas:
            print("Déjà entraînée avec ces réglages."); return fichier if os.path.exists(fichier) else None

    essai.telecharger(ia)
    f = ENTRAINABLES[ia](ia, app, base)
    print("Préparation des images…", flush=True)
    with torch.no_grad():
        ex, ev = f.images(d, train, test, taille or f.taille)
    _vider()

    tr = f.reseau().to(app)
    tr.requires_grad_(False); tr.enable_gradient_checkpointing()
    tr.add_adapter(LoraConfig(r=rang, lora_alpha=rang, target_modules=f.cibles, init_lora_weights="gaussian"))
    params = [q for q in tr.parameters() if q.requires_grad]
    for q in params:
        q.data = q.data.float()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    accum, chauffe = f.accum, min(30, pas // 10 + 1)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / chauffe) * (0.55 + 0.45 * math.cos(math.pi * min(1, i / pas))))
    debut, meilleur = 0, None
    if etat:
        set_peft_model_state_dict(tr, etat["lora"]); opt.load_state_dict(etat["opt"]); sch.load_state_dict(etat["sch"])
        debut, meilleur = etat["pas"], etat["meilleur"]; print(f"Reprise au pas {debut}/{pas}.")

    def verifier():
        """Erreur sur les tests, toujours avec les memes tirages : comparable d'un passage a l'autre."""
        tr.eval(); g = torch.Generator().manual_seed(0); t = 0.0
        with torch.no_grad():
            for e in ev:
                for s in f.reperes:
                    b = torch.randn(e[0].shape, generator=g).to(app)
                    t += float(f.perte(tr, e, s, b))
        tr.train(); return t / (3 * len(ev))

    def ecrire(chemin, faire):
        faire(chemin + ".tmp"); os.replace(chemin + ".tmp", chemin)

    def sauver_lora():
        t = os.path.join(sortie, "tmp"); shutil.rmtree(t, ignore_errors=True)
        lora = {k: v.detach().cpu().half().contiguous() for k, v in get_peft_model_state_dict(tr).items()}
        f.ecrire(t, lora, nom)
        os.replace(os.path.join(t, nom), fichier); shutil.rmtree(t, ignore_errors=True)

    if meilleur is None:
        depart = verifier(); meilleur = [depart, 0]; print(f"Erreur de départ sur les tests : {depart:.4f}", flush=True)
    rnd = random.Random(debut + 1); torch.manual_seed(debut + 1); tr.train(); t0, cumul = time.time(), []
    for i in range(debut + 1, pas + 1):
        for _ in range(accum):
            e = ex[rnd.randrange(len(ex))]
            l = f.perte(tr, e, f.moment(), torch.randn(e[0].shape, device=app), apprend=True) / accum
            if not torch.isfinite(l):
                raise RuntimeError("calcul invalide (nan) : entraînement arrêté, rien n'est abîmé.")
            l.backward(); cumul.append(float(l) * accum)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if i == debut + 5 or i % sauver == 0 or i == pas:
            m = (time.time() - t0) / (i - debut) * (pas - i) / 60
            if i % sauver and i != pas:
                print(f"Vitesse mesurée : encore ≈ {m:.0f} min", flush=True); continue
            v = verifier(); mieux = v < meilleur[0]
            if mieux:
                meilleur = [v, i]; sauver_lora()
            print(f"pas {i}/{pas} · erreur {np.mean(cumul[-accum * sauver:]):.4f} · tests {v:.4f}{' ← meilleure, gardée' if mieux else ''} · reste ≈ {m:.0f} min", flush=True)
            ecrire(reprise, lambda c: torch.save(dict(lora={k: x.detach().cpu() for k, x in get_peft_model_state_dict(tr).items()},
                   opt=opt.state_dict(), sch=sch.state_dict(), pas=i, pas_total=pas, rang=rang, meilleur=meilleur), c))
    if app == "cuda":
        print(f"Mémoire vidéo au plus : {torch.cuda.max_memory_allocated() / 2**30:.1f} Go")
    del tr, opt, params, ex, ev, f; _vider()
    if not meilleur[1]:
        print("L'entraînement n'a rien amélioré sur les tests : aucun fichier gardé."); return None
    print(f"Meilleur point : pas {meilleur[1]}. Fichier : {fichier}")
    return fichier


TOUTES = ("sdxl", "sdxl_perso", "rorem", "rorem_perso", "klein", "klein_perso", "zimage", "flux3")


def comparer(travail, choix=TOUTES, versions=1, montrer=None, sortie="comparaison"):
    """Avant / apres entrainement, avec le code de dessin de l'app. Planches et mesures sur le Drive."""
    os.environ["CLEAN_LORAS"] = os.path.join(travail, "loras")
    d, _, test, reelles = lire_paires(travail)
    out = os.path.join(travail, sortie); os.makedirs(out, exist_ok=True)
    lire = lambda e, c, m="RGB": np.array(Image.open(os.path.join(d, e[c])).convert(m))
    zones = []
    for e in reelles + test:
        vrai = lire(e, "gt") if "gt" in e else None
        crop, cm, pre = lire(e, "crop" if vrai is None else "dirty"), lire(e, "mask", "L"), lire(e, "pre")
        a = _alpha(cm)
        zones.append((e, crop, cm, a, pre, vrai, [("Avant", crop)] + ([("Vrai dessin", vrai)] if vrai is not None else [])))
    lignes = []
    for ia in choix:
        nom = ias.fiche(ia)["nom"]
        if not ias._presente(ia):
            lignes.append(f"{nom} : pas encore entraînée, passée"); print(lignes[-1], flush=True); continue
        if ias.fiche(ia)["compte"] and not ias.connecte():
            lignes.append(f"{nom} : passée, il faut une clé Hugging Face (voir en haut)"); print(lignes[-1], flush=True); continue
        try:
            essai.telecharger(ia); err, t0 = [], time.time()
            for e, crop, cm, a, pre, vrai, cases in zones:
                _, _, r = M.generate_zone(crop, (0, 0, crop.shape[0], cm), list(range(1, versions + 1)), "normal", "", prep=(crop, cm, a, pre), ia=ia)
                for s, sd in r.items():
                    x = M.apercu(sd, crop, a); cases.append((nom + (f" - {s}" if versions > 1 else ""), x))
                    if vrai is not None:
                        err.append(float(np.abs(x.astype(int) - vrai)[cm > 0].mean()))
            lignes.append(f"{nom} : écart avec le vrai dessin {np.mean(err):.1f}/255, {(time.time() - t0) / len(zones) / versions:.0f} s par zone")
        except Exception as ex:
            lignes.append(f"{nom} : ÉCHEC ({type(ex).__name__} : {str(ex)[:200]})")
        print(lignes[-1], flush=True)
        with modeles.GPU_LOCK:
            modeles.oublier_ia(ia)
        _vider()
        if essai_seul(ia):                     # 20 a 33 Go, et plus besoin d'elle : place pour la suivante
            ias.supprimer(ia)
    for i, z in enumerate(zones):
        im = essai._planche(z[6], os.path.join(out, f"{'test' if z[5] is not None else 'vraie'}_{i + 1:02d}.jpg"))
        if montrer and (z[5] is None or i < len(reelles) + 4):
            print(z[0]["source"]); montrer(im)
    lignes.append("L'écart favorise les images floues : fie-toi d'abord aux planches.")
    with open(os.path.join(out, "mesures.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lignes) + "\n")
    print("\n" + "\n".join(lignes) + f"\nTout est sur ton Drive : {out}")
    return lignes


def essai_seul(ia):
    return torch.cuda.is_available() and ias.fiche(ia).get("essai", False)


def _alpha(cm):
    import cv2
    return cv2.GaussianBlur(cv2.dilate(cm, np.ones((7, 7), np.uint8)).astype(np.float32) / 255, (0, 0), 3)
