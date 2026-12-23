# Clean SDXL

Version allégée de cleanner, centrée sur la génération. Tu peins une zone d'une page PSD, SDXL Inpainting la redessine en plusieurs versions, tu choisis la meilleure et elle est écrite dans un calque du PSD.

Il n'y a ni détection de texte, ni détection de tags, ni remplissage des bulles blanches : tout ce qui est peint passe par SDXL.

Tout tourne sur ta machine : aucune image ne quitte ton PC.

## Ce que fait l'app

- **Masque** : peint au pinceau dans l'app, ou chargé depuis un calque `masque` du PSD.
- **Génération SDXL** : plusieurs versions par zone, et un bouton *+ 6 versions* pour en ajouter. LaMa efface d'abord le texte de la zone pour donner un point de départ propre à SDXL ; son résultat n'est jamais utilisé seul.
- **Décor automatique** : si tu ne décris pas le décor, un tagger d'anime reconnaît ce qu'il y a autour de chaque zone (ciel, nuages, flammes…) et l'ajoute au prompt. Les personnages ne sont jamais décrits.
- **Écriture dans le PSD** : dans ton calque `Clean - …` s'il existe, sinon dans un calque `Clean texte`. Les autres calques ne sont pas modifiés.
- **Chapitre entier et file d'attente** : seules les pages qui ont un masque sont générées.

## Niveaux de qualité

| Niveau | Versions par zone | Temps indicatif | Remarque |
|---|---|---|---|
| Rapide | 2 | ≈ 35 s par zone | |
| Normal | 4 | ≈ 1 min par zone | réglage par défaut |
| Max | 6 | ≈ 2 min 40 par zone | avec une passe de finition |

Les temps ont été mesurés sur une Radeon RX 9060 XT. Ils dépendent de ta carte graphique et de la taille des zones.

## Installation

Testé sur Windows 11 avec Python 3.12, sur une carte AMD (PyTorch ROCm). Les cartes NVIDIA (PyTorch CUDA) devraient fonctionner aussi, mais ce n'est pas testé.

Lance **`installer.bat`**. Il :

1. crée l'environnement Python dans `.venv` (ou réutilise `%USERPROFILE%\sdenv\.venv` s'il existe). Avec [uv](https://docs.astral.sh/uv/), Python 3.12 est téléchargé au besoin ; sinon il faut Python 3.12 installé ;
2. installe PyTorch pour ta carte : CUDA pour NVIDIA, ROCm pour les Radeon RX 6000 à 9000 (dépôt d'AMD), sinon la version CPU ;
3. installe les autres dépendances (`requirements.txt`).

Tu peux le relancer sans risque : ce qui est déjà en place est gardé. Options :

```powershell
installer.bat -Torch cuda          # force PyTorch CUDA
installer.bat -Torch gfx110X-all   # force une famille AMD (gfx120X-all, gfx110X-all, gfx103X-all…)
installer.bat -Torch cpu           # sans carte graphique : SDXL ne marchera pas, utile pour les tests
installer.bat -Venv D:\envs\clean  # environnement ailleurs
installer.bat -ReinstallerTorch    # remplace le PyTorch installé
```

Au premier usage, SDXL Inpainting (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, ≈ 7 Go), LaMa et le tagger du décor (≈ 1,2 Go) se téléchargent tout seuls.

<details><summary>Installation à la main</summary>

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url <dépôt PyTorch de ta carte>
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --no-deps simple-lama-inpainting
```

`--no-deps` est nécessaire : `simple-lama-inpainting` réclame d'anciennes versions de numpy et pillow.

Les scripts `.bat` cherchent Python dans `.venv`, puis dans `%USERPROFILE%\sdenv\.venv`. La variable `CLEAN_PYTHON` permet d'en indiquer un autre.
</details>

## Utilisation

Lance `lancer_app.bat`. L'app s'ouvre dans le navigateur sur http://127.0.0.1:7861 ; laisse la fenêtre de commande ouverte tant que tu l'utilises.

1. **Fichiers** : glisse tes PSD dans la fenêtre, ou indique un dossier.
2. **Masque** : peins au pinceau ce que SDXL doit refaire, contour des lettres compris ; corrige à la gomme.
3. **Qualité** : choisis un niveau.
4. **Décor** (facultatif) : décris en anglais ce qu'il y a derrière le texte. Ça évite que l'IA invente des personnages. Si tu le laisses vide, le décor de chaque zone est décrit automatiquement (case cochée par défaut). Ce qui a été reconnu s'affiche au-dessus des versions de la zone.
5. **Générer**, puis choisis une version par zone dans le panneau de droite (*Original* garde la zone telle quelle).
6. **Appliquer au PSD.**

Tu peux aussi renseigner un *dossier où enregistrer* pour que chaque page terminée y soit copiée.

### File d'attente

Pour traiter un ou plusieurs chapitres sans rester devant l'écran :

1. Mets les pages du chapitre dans la liste et peins leurs masques. Les pages sans masque sont ignorées.
2. Choisis la qualité et le décor, puis *Mettre en file d'attente…*. Deux modes :
   - **Préparer les versions** : rien n'est écrit. Le lendemain, *Ouvrir les pages* recharge le chapitre avec ses versions, et tu choisis comme d'habitude.
   - **Appliquer directement la version 1** : chaque page est écrite dans son PSD, puis copiée dans le *dossier où enregistrer* s'il est rempli.
3. Tu peux fermer l'onglet, mais laisse la fenêtre de commande ouverte. À la fin de chaque chapitre, une notification Windows s'affiche.

Le bouton **File** du haut montre l'avancement page par page. Il permet aussi d'annuler un chapitre, de reprendre les pages restantes ou en erreur, ou de retirer un chapitre. Si l'app est fermée en cours de route, le chapitre passe en « interrompue » au prochain lancement : *Reprendre* le relance, et les pages déjà préparées restent disponibles. Les versions préparées sont rangées dans `attente/` (quelques Mo par page) et supprimées dès qu'elles sont appliquées ; un chapitre terminé depuis plus de 7 jours est retiré.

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

Sans interface : crée dans Photoshop un calque nommé `masque` et peins sur les textes à effacer.

```powershell
nettoyer.bat page01.psd page02.psd --qualite normal
nettoyer.bat page01.psd --decor-auto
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
| `CLEAN_CACHE_PAGES=N` | nombre de pages gardées en mémoire (par défaut entre 3 et 12, selon la RAM) |
| `CLEAN_NO_BROWSER=1` | n'ouvre pas le navigateur au démarrage |
| `CLEAN_NOTIF=0` | pas de notification Windows à la fin d'un chapitre de la file d'attente |
| `CLEAN_ATTENTE_DIR=…` | dossier de la file d'attente (par défaut `attente/` dans le projet) |
| `CLEAN_TAGGER=…` | modèle du décor automatique, sur Hugging Face (par défaut `SmilingWolf/wd-eva02-large-tagger-v3` ; `SmilingWolf/wd-swinv2-tagger-v3` est 3 fois plus léger, mais moins précis) |
| `CLEAN_PYTHON=…` | Python utilisé par les scripts `.bat` |

Le bouton **Perf** de l'app détaille le temps passé à chaque étape (lecture du PSD, LaMa, SDXL…) et la mémoire utilisée.

## Structure

```
app.py               serveur web local (FastAPI)
file_attente.py      file d'attente des chapitres (ordre, état, reprise, notification)
moteur/              moteur, utilisé par l'app et la ligne de commande (import moteur as M)
  modeles.py           chargement des modèles et verrou du GPU
  zones.py             découpage du masque en zones, préparation par LaMa
  generation.py        versions SDXL par zone
  legende.py           description automatique du décor
  psd.py               lecture et écriture des PSD
profil.py            mesure du temps et de la mémoire par étape
clean_texte.py       version en ligne de commande
static/index.html    interface
installer.bat/.ps1   installation ; requirements.txt : dépendances hors PyTorch
tests/               tests
```

## Tests

```powershell
python -m pytest tests -q
```

Les tests sur un vrai PSD utilisent `bench/data/ranker_11.psd`, qui n'est pas inclus dans le dépôt : sans ce fichier, ils sont ignorés.
