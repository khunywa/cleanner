"""Moteur commun : lecture des PSD, detection du texte, remplissage (LaMa, SDXL Inpainting), ecriture du calque.

Utilise par l'app web (app.py) et par la ligne de commande (clean_texte.py), toujours par `import moteur as M`.

  modeles      chargement des modeles (detecteur, OCR, LaMa, SDXL, legendes) et verrou du GPU
  detection    texte des bulles et titres (detecteur + OCR), liste "ne pas effacer"
  tags         tags et filigranes de sites
  remplissage  bulles unies, fonds simples (LaMa / interpolation), decoupage en zones
  generation   variantes SDXL par zone
  legende      description automatique du decor d'une zone (prompt SDXL)
  psd          lecture et ecriture des PSD

Les reglages modifiables a chaud (DETECT_GPU...) se changent dans leur module (moteur.modeles.DETECT_GPU),
pas ici : ce fichier n'en garde qu'une copie.
"""
import os
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")                     # evite la longue recherche au 1er lancement
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # attention rapide sur GPU AMD
import warnings
warnings.filterwarnings("ignore")

import cv2, torch                       # noqa: E402,F401  (M.cv2, M.torch utilises par app.py)
from scipy import ndimage               # noqa: E402,F401

from . import modeles, detection, tags, remplissage, generation, legende, psd   # noqa: E402,F401
from .modeles import (GPU_LOCK, DETECTOR, TAGS_DIR, MODELS_DIR, _Affine,          # noqa: E402,F401
                      prechauffer_detection, pipe, lama, ia_chargee, oublier_ia, surveiller_repos)
from .detection import (detect_text, grow_effects, keep_line, langue, lignes_latines,  # noqa: E402,F401
                        IGNORE_FILE, read_ignore, ignore_list, _norm)
from .lettres import affiner                                                       # noqa: E402,F401
from .tags import detect_tags, tags_par_couleur                                    # noqa: E402,F401
from .remplissage import (split_bubbles, classer_bulles, finir_bulles, bulles_blanches,  # noqa: E402,F401
                          est_blanche, est_plate, ZoneLisse, zones, prepare_zone, prepare_zone_lisse)
from .generation import (QUALITES, NEG, DEFAULT_PROMPT, generate_zone, apercu,    # noqa: E402,F401
                         steps_per_variant)
from .legende import legende_zone, LEGENDE_ID                                      # noqa: E402,F401
from .psd import (MASK_NAMES, OUT_LAYER, is_mask, load, calque_cible, origine,    # noqa: E402,F401
                  apply_patches, calques, ecrire_tags)
