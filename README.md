# cleanner

Une application locale pour effacer le texte des pages de webtoon et de manhwa au format PSD. Elle détecte les bulles, les tags de sites et les SFX, remplit les zones effacées, puis écrit le résultat dans un calque du PSD sans toucher aux autres.

Tout tourne sur ta machine : aucune image ne quitte ton PC.

## Ce que fait l'app

- **Détection automatique**
  - Texte des bulles (comic-text-detector + RapidOCR).
  - Tags et filigranes de sites (à partir des images de `models/tags/`), trouvés à toutes les tailles et effacés à leur forme exacte. Pour ajouter un tag, mets son PNG dans ce dossier, avec le décor autour rendu transparent.
  - Dialogues coréens, en option (case *Coréen*).
  - SFX, en option : sans la case *SFX*, les onomatopées dessinées sont gardées, coréennes ou en alphabet latin (« BOOM », « TAP TAP »). Un titre ou une phrase stylisés restent du texte.
- **Tags de ta team** : le bouton *Mes tags* (`T`) montre ceux du dossier `tags_equipe/` ; un clic pose le tag sur la page, *Ajouter* en range un nouveau. Un tag en bandeau (comme un watermark) se pose tout seul là où était le tag du site (Asura...), même déjà nettoyé. *Mettre sur toutes les pages* (panneau Calques, tag choisi) le pose sur toute la liste : à la place du tag du site, sinon au même endroit que sur la page affichée. Rien n'est écrit avant *Enregistrer les tags*, et *Retirer des autres pages* revient en arrière. Ce dossier reste sur ton PC : git l'ignore. Tu peux aussi glisser un PNG ou un JPEG sur la page, ou le coller avec `Ctrl+V`. Déplace-le ensuite, ou tire un coin pour changer sa taille. Chaque tag est enregistré dans son propre calque « Tag équipe - … », au-dessus des autres, et reste déplaçable quand tu rouvres le PSD.
- **Panneau Calques** : en bas à droite, il montre les calques du PSD et celui sur lequel tu travailles.
- **Masque modifiable** : tu corriges la détection au pinceau ou à la gomme avant de générer.
- **Trois façons de remplir**
  - Bulle unie : remplie directement de la couleur de la bulle, en quelques secondes, sans IA.
  - Fond simple : LaMa, sur le CPU.
  - Fond dessiné : SDXL Inpainting, sur le GPU. Plusieurs versions sont générées par zone et tu choisis la meilleure.
- **Décor automatique** : si tu ne décris pas le décor, un tagger d'anime reconnaît ce qu'il y a autour de chaque zone (ciel, nuages, flammes, lignes de vitesse…) et l'ajoute au prompt de SDXL. Les personnages ne sont jamais décrits.
- **Écriture dans le PSD**
  - Le résultat va dans ton calque `Clean - …` s'il existe, sinon dans un calque `Clean texte`.
  - Les autres calques, leurs masques et leurs réglages ne sont pas modifiés.
- **Chapitre entier** : détecter, nettoyer et appliquer toutes les pages d'une liste, puis tout télécharger en `.zip`.
- **File d'attente** : le serveur traite des chapitres entiers l'un après l'autre, onglet fermé (la nuit, par exemple), puis affiche une notification Windows.
- **Textes protégés** : une liste de textes à ne jamais effacer (titres, logos, crédits), dans `models/ne_pas_effacer.txt`. Les dialogues coréens (japonais, chinois) ne sont effacés que si *Coréen* est coché, et les onomatopées que si *SFX* est coché. Les crédits coréens en petits caractères sont toujours gardés.

## Niveaux de qualité

| Niveau | Versions par zone | Temps indicatif | Remarque |
|---|---|---|---|
| Bulles blanches | – | quelques secondes par page | remplit seulement les bulles blanches unies, sans IA |
| Rapide | 2 | ≈ 35 s par zone | |
| Normal | 4 | ≈ 1 min par zone | réglage par défaut |
| Max | 6 | ≈ 2 min 40 par zone | avec une passe de finition |

Les temps ont été mesurés sur une Radeon RX 9060 XT. Ils dépendent de ta carte graphique et de la taille des zones.

## Installation

Testé sur Windows 11 avec Python 3.12, sur une carte AMD (PyTorch ROCm). Les cartes NVIDIA (PyTorch CUDA) devraient fonctionner aussi, mais ce n'est pas testé.

Lance **`installer.bat`**. Il :

1. crée l'environnement Python dans `.venv` (ou réutilise `%USERPROFILE%\sdenv\.venv` s'il existe). Avec [uv](https://docs.astral.sh/uv/), Python 3.12 est téléchargé au besoin ; sinon il faut Python 3.12 installé ;
2. installe PyTorch pour ta carte : CUDA pour NVIDIA, ROCm pour les Radeon RX 6000 à 9000 (dépôt d'AMD), sinon la version CPU ;
3. installe les autres dépendances (`requirements.txt`) ;
4. télécharge le modèle de détection `comictextdetector.pt.onnx` dans `models/` et vérifie son empreinte.

Tu peux le relancer sans risque : ce qui est déjà en place est gardé. Options :

```powershell
installer.bat -Torch cuda          # force PyTorch CUDA
installer.bat -Torch gfx110X-all   # force une famille AMD (gfx120X-all, gfx110X-all, gfx103X-all…)
installer.bat -Torch cpu           # sans carte graphique : seuls les modes sans SDXL marchent
installer.bat -Venv D:\envs\clean  # environnement ailleurs
installer.bat -ReinstallerTorch    # remplace le PyTorch installé
```

Au premier usage, SDXL Inpainting (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, ≈ 7 Go), LaMa et le tagger du décor (≈ 1,2 Go) se téléchargent tout seuls.

### Choisir l'IA de dessin

Sans PC sous la main, `colab/essai_ias.ipynb` compare SDXL, RORem et FLUX.2 sur tes pages avec la carte graphique gratuite de Google Colab : [ouvrir dans Colab](https://colab.research.google.com/github/khunywa/cleanner/blob/essai-colab/colab/essai_ias.ipynb).

Dans « 3 · Qualité », le bouton **Changer d'IA** ouvre la liste des IA. « Télécharger » la met sur le PC (on peut annuler), « Utiliser » la choisit pour les prochaines générations, la file d'attente et « + 6 versions ». On peut donc générer une zone avec une IA, en choisir une autre, puis cliquer sur « + 6 versions » : les versions des deux IA s'affichent côte à côte.

| IA | Téléchargement | Remarque |
|---|---|---|
| SDXL Inpainting | ≈ 7 Go | par défaut |
| RORem | ≈ 7 Go | SDXL entraîné pour effacer |
| FLUX.2 klein 4B | ≈ 16 Go | 2026, 4 étapes de calcul |
| Z-Image Turbo | ≈ 33 Go | pas encore essayée |
| FLUX 3 Image Klein | ≈ 20 Go | pas encore essayée ; compte Hugging Face gratuit et licence à accepter |

Les IA sont rangées dans le cache Hugging Face (`~/.cache/huggingface`), et la clé du compte au même endroit : elle n'est jamais écrite dans le projet. FLUX et Z-Image demandent `diffusers` 0.43 ou plus : relance `installer.bat` après une mise à jour. La partie qui lit la phrase (8 Go) n'est chargée que le temps de la lire, puis seule la partie qui dessine reste sur la carte (≈ 8 Go pour FLUX.2, 11 Go pour FLUX 3, 12 Go pour Z-Image) : 16 Go de mémoire vidéo doivent suffire. Sans décor écrit à la main, la phrase est toujours la même et n'est lue qu'une fois (`models/phrases/`). Les Go du tableau sont de la place sur le disque.

<details><summary>Installation à la main</summary>

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url <dépôt PyTorch de ta carte>
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --no-deps simple-lama-inpainting onnx2torch
```

`--no-deps` est nécessaire : `simple-lama-inpainting` réclame d'anciennes versions de numpy et pillow, et `onnx2torch` remplacerait PyTorch. Place ensuite [`comictextdetector.pt.onnx`](https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx) dans `models/`.

Les scripts `.bat` cherchent Python dans `.venv`, puis dans `%USERPROFILE%\sdenv\.venv`. La variable `CLEAN_PYTHON` permet d'en indiquer un autre.
</details>

**IA entraînées sur tes pages :** `colab/entrainer_flux2.ipynb` ([ouvrir dans Colab](https://colab.research.google.com/github/khunywa/cleanner/blob/essai-colab/colab/entrainer_flux2.ipynb)) apprend tes chapitres à SDXL, RORem et FLUX.2, puis compare toutes les IA. Pose les fichiers obtenus (`sdxl`, `rorem` ou `klein.safetensors`) dans `models/loras/`, relance `installer.bat` une fois, et les versions « entraînées » apparaissent dans le menu, à côté des originales.

## Utilisation

Lance `lancer_app.bat`. L'app s'ouvre dans le navigateur sur http://127.0.0.1:7860 ; laisse la fenêtre de commande ouverte tant que tu l'utilises.

1. **Fichiers** : glisse tes PSD dans la fenêtre, ou indique un dossier.
2. **Masque** : clique sur *Détecter automatiquement*, puis corrige au pinceau ce qui manque et à la gomme ce qu'il faut garder. Pas besoin de tout colorier : fais le tour d'un texte ou d'un élément, l'intérieur se remplit tout seul (avec la gomme, il s'efface). Pour un texte posé sur un décor, coche *…et n'y garder que les lettres* : seules les lettres, leur contour et leur lueur sont sélectionnés, et l'IA a moins de décor à refaire.
3. **Qualité** : choisis un niveau.
4. **Décor** (facultatif) : décris en anglais ce qu'il y a derrière le texte. Ça évite que l'IA invente des personnages. Si tu le laisses vide, le décor de chaque zone est décrit automatiquement (case cochée par défaut). Ce qui a été reconnu s'affiche au-dessus des versions de la zone.
5. **Générer**, puis choisis une version par zone dans le panneau de droite (*Original* garde la zone telle quelle).
6. **Appliquer au PSD.**

Tu peux aussi renseigner un *dossier où enregistrer* pour que chaque page terminée y soit copiée.

### File d'attente

Pour traiter un ou plusieurs chapitres sans rester devant l'écran :

1. Mets les pages du chapitre dans la liste. Tu peux détecter et corriger les masques d'abord : les masques déjà faits sont gardés, les autres pages seront détectées.
2. Choisis la qualité, le décor et les options de détection, puis *Mettre en file d'attente…*. Deux modes :
   - **Préparer les versions** : rien n'est écrit. Le lendemain, *Ouvrir les pages* recharge le chapitre avec ses versions, et tu choisis comme d'habitude.
   - **Appliquer directement la version 1** : chaque page est écrite dans son PSD, puis copiée dans le *dossier où enregistrer* s'il est rempli.
3. Tu peux fermer l'onglet, mais laisse la fenêtre de commande ouverte. À la fin de chaque chapitre, une notification Windows s'affiche.

Le bouton **File** du haut montre l'avancement page par page. Il permet aussi d'annuler un chapitre, de reprendre les pages restantes ou en erreur, ou de retirer un chapitre. Si l'app est fermée en cours de route, le chapitre passe en « interrompue » au prochain lancement : *Reprendre* le relance, et les pages déjà préparées restent disponibles. Les versions préparées sont rangées dans `attente/` (quelques Mo par page) et supprimées dès qu'elles sont appliquées ; un chapitre terminé depuis plus de 7 jours est retiré.

### Raccourcis

| Action | Raccourci |
|---|---|
| Pinceau / gomme | `B` / `E` |
| Déplacer les tags de ta team | `V`, puis glisser ; flèches = 1 px (`Maj` = 10 px), `Suppr` = enlever |
| Coller un tag de ta team | `Ctrl+V` |
| Transformer un tag (étirer, tourner) | `Ctrl+T` ; `Maj` = proportions libres (ou angle par 15°), `Alt` = depuis le centre, `Entrée` = valider, `Échap` = annuler |
| Taille de l'outil | `[` et `]`, ou clic droit maintenu + glisser à gauche ou à droite |
| Afficher ou cacher le masque | `M` |
| Avant / après | `A` |
| Annuler le dernier trait (s'il entoure : d'abord la sélection des lettres, puis le remplissage) | `Ctrl+Z` |
| Zoomer autour du curseur | `Alt` + molette |
| Défiler horizontalement | `Ctrl` + molette |
| Défiler verticalement | molette |

`Ctrl+T` marche dans la fenêtre ouverte par `lancer_app.bat` (Chrome, Edge ou Brave). Dans un onglet normal, le navigateur garde ce raccourci pour lui : utilise `Ctrl+Alt+T` ou le bouton *Transformer*. Pour revenir à un onglet au lancement : variable `CLEAN_ONGLET=1`.

### En ligne de commande

Sans interface : crée dans Photoshop un calque nommé `masque` et peins sur les textes à effacer, ou utilise `--auto`.

```powershell
nettoyer.bat page01.psd page02.psd --qualite normal
nettoyer.bat page01.psd --auto --sfx
nettoyer.bat page01.psd --auto --coreen
nettoyer.bat page01.psd --auto --decor-auto
nettoyer.bat page01.psd --appliquer 3
```

- Des planches de comparaison des versions sont enregistrées dans `variantes/`.
- La version 1 est écrite dans le PSD ; `--appliquer N` en applique une autre.
- `--prompt "..."` décrit le décor ; sans lui, `--decor-auto` le décrit automatiquement pour chaque zone.
- `--variantes N` / `--steps N` remplacent les valeurs du niveau choisi.

## Réglages

Ces réglages se font par variables d'environnement, à définir avant de lancer l'app.

| Variable | Effet |
|---|---|
| `CLEAN_DETECT_GPU=0` | fait toujours la détection sur le CPU (par défaut, le GPU est utilisé quand il est libre) |
| `CLEAN_LIBERER_MIN=N` | minutes sans génération avant de rendre la mémoire de SDXL et du tagger du décor (5 par défaut ; 0 = jamais). Ils se rechargent seuls à la génération suivante, qui démarre donc un peu plus lentement |
| `CLEAN_CACHE_PAGES=N` | nombre de pages gardées en mémoire (par défaut entre 3 et 12, selon la RAM) |
| `CLEAN_NO_BROWSER=1` | n'ouvre pas le navigateur au démarrage |
| `CLEAN_NOTIF=0` | pas de notification Windows à la fin d'un chapitre de la file d'attente |
| `CLEAN_ATTENTE_DIR=…` | dossier de la file d'attente (par défaut `attente/` dans le projet) |
| `CLEAN_TAGGER=…` | modèle du décor automatique, sur Hugging Face (par défaut `SmilingWolf/wd-eva02-large-tagger-v3` ; `SmilingWolf/wd-swinv2-tagger-v3` est 3 fois plus léger, mais moins précis) |
| `CLEAN_PYTHON=…` | Python utilisé par les scripts `.bat` |

Le bouton **Perf** de l'app détaille le temps passé à chaque étape (lecture du PSD, détection, LaMa, SDXL…) et la mémoire utilisée.

## Structure

```
app.py               serveur web local (FastAPI)
file_attente.py      file d'attente des chapitres (ordre, état, reprise, notification)
moteur/              moteur, utilisé par l'app et la ligne de commande (import moteur as M)
  modeles.py           chargement des modèles et verrou du GPU
  detection.py         texte des bulles et titres (détecteur + OCR), liste « ne jamais effacer »
  tags.py              tags et filigranes de sites
  remplissage.py       bulles unies, fonds simples (LaMa, interpolation), découpage en zones
  generation.py        versions SDXL par zone
  legende.py           description automatique du décor
  psd.py               lecture et écriture des PSD
profil.py            mesure du temps et de la mémoire par étape
clean_texte.py       version en ligne de commande
static/index.html    interface
models/              modèle de détection, images des tags, liste « ne jamais effacer »
installer.bat/.ps1   installation ; requirements.txt : dépendances hors PyTorch
tests/               tests
bench/               scripts de benchmark (sur un jeu de pages de test dédié)
```

## Tests

```powershell
python -m pytest tests -q
```

Sans carte graphique, le test du détecteur sur GPU est ignoré. Les tests sur un vrai PSD utilisent `bench/data/ranker_11.psd`, qui n'est pas inclus dans le dépôt : sans ce fichier, ils sont ignorés aussi.
