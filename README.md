# cleanner

Une application locale pour effacer le texte des pages de webtoon et de manhwa au format PSD. Elle détecte les bulles, les tags de sites et les SFX, remplit les zones effacées, puis écrit le résultat dans un calque du PSD sans toucher aux autres.

Tout tourne sur ta machine : aucune image ne quitte ton PC.

## Ce que fait l'app

- **Détection automatique**
  - Texte des bulles (comic-text-detector + RapidOCR).
  - Tags et filigranes de sites (à partir des images de `models/tags/`).
  - SFX, en option.
- **Masque modifiable** : tu corriges la détection au pinceau ou à la gomme avant de générer.
- **Trois façons de remplir**
  - Bulle unie : remplie directement de la couleur de la bulle, en quelques secondes, sans IA.
  - Fond simple : LaMa, sur le CPU.
  - Fond dessiné : SDXL Inpainting, sur le GPU. Plusieurs versions sont générées par zone et tu choisis la meilleure.
- **Écriture dans le PSD**
  - Le résultat va dans ton calque `Clean - …` s'il existe, sinon dans un calque `Clean texte`.
  - Les autres calques, leurs masques et leurs réglages ne sont pas modifiés.
- **Chapitre entier** : détecter, nettoyer et appliquer toutes les pages d'une liste, puis tout télécharger en `.zip`.
- **Textes protégés** : une liste de textes à ne jamais effacer (titres, logos, crédits), dans `models/ne_pas_effacer.txt`. Le texte coréen n'est pas effacé, sauf si SFX est coché.

## Niveaux de qualité

| Niveau | Versions par zone | Temps indicatif | Remarque |
|---|---|---|---|
| Bulles blanches | – | quelques secondes par page | remplit seulement les bulles blanches unies, sans IA |
| Rapide | 2 | ≈ 35 s par zone | |
| Normal | 4 | ≈ 1 min par zone | réglage par défaut |
| Max | 6 | ≈ 2 min 40 par zone | avec une passe de finition |

Les temps ont été mesurés sur une Radeon RX 9060 XT. Ils dépendent de ta carte graphique et de la taille des zones.

## Installation

Testé sur Windows 11 avec Python 3.12 et une carte AMD (PyTorch ROCm). Le code charge SDXL sur le périphérique `cuda` de PyTorch : il devrait fonctionner aussi avec une carte NVIDIA, mais ce n'est pas testé.

1. **Crée un environnement Python.** Les scripts `.bat` l'attendent dans `%USERPROFILE%\sdenv\.venv` ; modifie le chemin dans `lancer_app.bat` et `nettoyer.bat` si tu le mets ailleurs.

2. **Installe PyTorch pour ta carte graphique**, en suivant [pytorch.org](https://pytorch.org/get-started/locally/) (version ROCm pour AMD, CUDA pour NVIDIA).

3. **Installe les autres dépendances :**

   ```powershell
   pip install fastapi uvicorn pydantic psd-tools numpy pillow scipy psutil onnx onnxruntime rapidocr-onnxruntime simple-lama-inpainting diffusers transformers accelerate
   pip install onnx2torch --no-deps
   ```

4. **Ajoute le modèle de détection.** Place `comictextdetector.pt.onnx` (le modèle de [comic-text-detector](https://github.com/dmMaze/comic-text-detector), au format ONNX) dans `models/`. Les fichiers `.onnx` ne sont pas inclus dans le dépôt.

5. **Premier lancement.** Le modèle SDXL Inpainting (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`) et LaMa sont téléchargés automatiquement à leur première utilisation. Prévois plusieurs Go.

## Utilisation

Lance `lancer_app.bat`. L'app s'ouvre dans le navigateur sur http://127.0.0.1:7860 ; laisse la fenêtre de commande ouverte tant que tu l'utilises.

1. **Fichiers** : glisse tes PSD dans la fenêtre, ou indique un dossier.
2. **Masque** : clique sur *Détecter automatiquement*, puis corrige au pinceau ce qui manque et à la gomme ce qu'il faut garder.
3. **Qualité** : choisis un niveau.
4. **Décor** (facultatif) : décris en anglais ce qu'il y a derrière le texte. Ça évite que l'IA invente des personnages.
5. **Générer**, puis choisis une version par zone dans le panneau de droite (*Original* garde la zone telle quelle).
6. **Appliquer au PSD.**

Tu peux aussi renseigner un *dossier où enregistrer* pour que chaque page terminée y soit copiée.

### Raccourcis

| Action | Raccourci |
|---|---|
| Pinceau / gomme | `B` / `E` |
| Taille de l'outil | `[` et `]`, ou clic droit maintenu + glisser à gauche ou à droite |
| Afficher ou cacher le masque | `M` |
| Avant / après | `A` |
| Annuler le dernier trait | `Ctrl+Z` |
| Zoomer autour du curseur | `Alt` + molette |
| Défiler horizontalement | `Ctrl` + molette |
| Défiler verticalement | molette |

### En ligne de commande

Sans interface : crée dans Photoshop un calque nommé `masque` et peins sur les textes à effacer, ou utilise `--auto`.

```powershell
nettoyer.bat page01.psd page02.psd --qualite normal
nettoyer.bat page01.psd --auto --sfx
nettoyer.bat page01.psd --appliquer 3
```

- Des planches de comparaison des versions sont enregistrées dans `variantes/`.
- La version 1 est écrite dans le PSD ; `--appliquer N` en applique une autre.
- `--prompt "..."` décrit le décor, et `--variantes N` / `--steps N` remplacent les valeurs du niveau choisi.

## Réglages

Ces réglages se font par variables d'environnement, à définir avant de lancer l'app.

| Variable | Effet |
|---|---|
| `CLEAN_DETECT_GPU=0` | fait toujours la détection sur le CPU (par défaut, le GPU est utilisé quand il est libre) |
| `CLEAN_CACHE_PAGES=N` | nombre de pages gardées en mémoire (par défaut entre 3 et 12, selon la RAM) |
| `CLEAN_BACKUP=1` | copie l'original dans un dossier `backup/` avant d'écrire dans le PSD (désactivé par défaut) |
| `CLEAN_NO_BROWSER=1` | n'ouvre pas le navigateur au démarrage |

Le bouton **Perf** de l'app détaille le temps passé à chaque étape (lecture du PSD, détection, LaMa, SDXL…) et la mémoire utilisée.

## Structure

```
app.py               serveur web local (FastAPI)
moteur.py            détection, masques, remplissage, écriture PSD
profil.py            mesure du temps et de la mémoire par étape
clean_texte.py       version en ligne de commande
static/index.html    interface
models/              modèle de détection, images des tags, liste « ne jamais effacer »
tests/               tests
bench/               scripts de benchmark (sur un jeu de pages de test dédié)
```

## Tests

```powershell
python -m pytest tests -q
```

Sans carte graphique, le test du détecteur sur GPU est ignoré. Les tests sur un vrai PSD utilisent `bench/data/ranker_11.psd`, qui n'est pas inclus dans le dépôt : sans ce fichier, ils sont ignorés aussi.
