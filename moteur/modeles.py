"""Chargement paresseux des modeles (LaMa, SDXL) et verrou du GPU.

Un seul exemplaire de chaque modele pour tout le programme : les autres modules passent par les fonctions
d'ici (pipe(), lama())."""
import threading
import torch
from profil import etape


SDXL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

GPU_LOCK = threading.Lock()
_pipe = _lama = None


def pipe():
    global _pipe
    if _pipe is None:
        with etape("chargement_modeles", sync=True):
            from diffusers import StableDiffusionXLInpaintPipeline, DPMSolverMultistepScheduler
            _pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
                SDXL_ID,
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
