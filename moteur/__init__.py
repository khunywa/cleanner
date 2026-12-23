"""Moteur commun : lecture des PSD, generation SDXL Inpainting, ecriture du calque.

Utilise par l'app web (app.py) et par la ligne de commande (clean_texte.py), toujours par `import moteur as M`.

  modeles      chargement des modeles (LaMa, SDXL) et verrou du GPU
  zones        decoupage du masque en zones, preparation de chaque zone (LaMa)
  generation   variantes SDXL par zone
  legende      description automatique du decor d'une zone (prompt SDXL)
  psd          lecture et ecriture des PSD
"""
import os
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")                     # evite la longue recherche au 1er lancement
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # attention rapide sur GPU AMD
import warnings
warnings.filterwarnings("ignore")

import torch                            # noqa: E402,F401  (M.torch utilise par app.py)

from . import modeles, generation, legende, psd                                   # noqa: E402,F401
from .modeles import GPU_LOCK, pipe, lama                                         # noqa: E402,F401
from .zones import zones, prepare_zone                                            # noqa: E402,F401
from .generation import (QUALITES, NEG, DEFAULT_PROMPT, generate_zone, apercu,    # noqa: E402,F401
                         steps_per_variant)
from .legende import legende_zone, LEGENDE_ID                                     # noqa: E402,F401
from .psd import (MASK_NAMES, OUT_LAYER, is_mask, load, calque_cible,             # noqa: E402,F401
                  apply_patches)
