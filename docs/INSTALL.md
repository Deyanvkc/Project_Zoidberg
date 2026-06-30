# Installation et premier lancement

> Guide pas-à-pas pour installer le projet de zéro sur Windows, Linux ou macOS.
> Prévoir **~30 minutes** la première fois (deps + 2.4 GB de dataset à télécharger).

---

## 1. Prérequis

| Outil | Version | Pourquoi |
|---|---|---|
| **Python** | 3.10+ (3.12 recommandé) | Cœur du projet, scripts ML, notebooks |
| **Node.js** | 18+ | Frontend React (Vite) |
| **npm** | (livré avec Node) | Install des deps frontend |
| **Git** | récent | Cloner et travailler le dépôt |
| **CUDA toolkit ≤ 12.x** *(optionnel)* | 12.x | Backend Numba/GPU pour le CNN — non nécessaire si tu utilises le backend Python pur |

> ⚠️ **Python 3.13 et Numba** : à l'heure actuelle, Numba ne supporte pas Python 3.13. Si tu n'as que Python 3.13, tu peux quand même travailler sur la baseline / le MLP / les notebooks — il faudra juste skipper `numba` à l'install. Pour faire tourner le CNN sur GPU, prévoir Python 3.12 dans un second venv.

### Comptes / accès externes

- **Kaggle** (gratuit) — nécessaire pour télécharger le dataset Chest X-Ray Pneumonia : https://www.kaggle.com/

---

## 2. Cloner le dépôt

```bash
git clone https://github.com/EpitechMscProPromo2027/T-DEV-810-NCY_2.git
cd T-DEV-810-NCY_2
git checkout develop
```

`develop` est le tronc actif. Ne jamais travailler directement dessus — toute nouvelle modif passe par une branche (voir conventions dans `README.md`).

---

## 3. Setup Python — environnement virtuel et dépendances

L'idée : un dossier `.venv/` à la racine du projet, isolé du Python système.

### 3.1 — Créer le venv

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Windows (PowerShell)

```powershell
py -m venv .venv
# Activation optionnelle (parfois bloquée par la politique d'exécution Windows) :
.venv\Scripts\Activate.ps1
```

> Si l'activation est bloquée par PowerShell, tu peux l'autoriser une fois :
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Ou simplement appeler les exécutables avec leur chemin complet : `.venv\Scripts\pip ...`, `.venv\Scripts\python ...`, etc. — c'est ce qu'on fait dans le reste du guide.

### 3.2 — Mettre à jour pip

#### Linux / macOS

```bash
.venv/bin/pip install --upgrade pip
```

#### Windows (PowerShell)

```powershell
.venv\Scripts\python -m pip install --upgrade pip
```

### 3.3 — Installer les dépendances

#### Cas standard (Python 3.10–3.12, Numba supporté)

```bash
# Linux / macOS
.venv/bin/pip install -r apps/api/requirements.txt
```

```powershell
# Windows
.venv\Scripts\pip install -r apps\api\requirements.txt
```

#### Cas Python 3.13 (Numba non disponible)

Installe les deps une par une, sans `numba` :

```powershell
.venv\Scripts\pip install jupyter jupyterlab ipykernel matplotlib seaborn pandas pillow numpy fastapi "uvicorn[standard]" pydantic kaggle
```

> Ce sous-ensemble suffit pour : notebooks EDA, baseline, MLP, dashboard avec backend CPU, télé-chargement Kaggle. Le seul truc indisponible est le **backend GPU du CNN** (qui dépend de Numba).

### 3.4 — Vérifier

```bash
.venv/bin/python --version       # Linux/macOS
.venv\Scripts\python --version   # Windows

.venv/bin/jupyter --version      # Linux/macOS
.venv\Scripts\jupyter --version  # Windows
```

Tu dois voir Python 3.10+ et JupyterLab 4.x.

---

## 4. Setup Node — frontend (optionnel si tu ne touches pas le dashboard)

```bash
cd apps/web
npm install
cd ../..
```

---

## 5. Télécharger le dataset Chest X-Ray Pneumonia

Le dataset (~2.4 GB) **n'est pas committé** dans le dépôt. Deux méthodes au choix.

### 5.A — Méthode CLI Kaggle (recommandée)

#### Récupérer un token API Kaggle

1. Va sur **https://www.kaggle.com/settings/account**
2. Section **API** → bouton **Create New API Token**
3. Le token est téléchargé sous forme de fichier `kaggle.json` (ancienne API) ou affiché à l'écran sous forme `KGAT_xxxx` (nouvelle API)

#### Placer le token

**Ancienne API** (`kaggle.json`) :

```bash
# Linux / macOS
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

```powershell
# Windows
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle" | Out-Null
Move-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
```

**Nouvelle API** (`KGAT_xxx`) — écrire la valeur du token dans `~/.kaggle/access_token` :

```bash
# Linux / macOS
mkdir -p ~/.kaggle
echo "KGAT_xxx" > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
```

```powershell
# Windows
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle" | Out-Null
Set-Content -Path "$env:USERPROFILE\.kaggle\access_token" -Value "KGAT_xxx"
```

> ⚠️ Le token est secret. Ne jamais le commit, ne jamais le partager. Si tu suspectes qu'il a fuité, va sur Kaggle settings et clique **Expire API Token**.

#### Lancer le téléchargement

```bash
# Linux / macOS
.venv/bin/kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
```

```powershell
# Windows
.venv\Scripts\kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
```

5–10 minutes selon la connexion. Le `--unzip` extrait directement.

### 5.B — Méthode manuelle (sans token)

1. Va sur **https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia**
2. Clique **Download** (~ 2.4 GB)
3. Dézippe l'archive — tu obtiens un dossier `chest_xray/`
4. Place ce dossier dans `data/` à la racine du projet :

   ```
   data/
   └── chest_xray/
       ├── train/{NORMAL, PNEUMONIA}/
       ├── test/{NORMAL, PNEUMONIA}/
       └── val/{NORMAL, PNEUMONIA}/
   ```

### 5.C — Nettoyage post-extraction

Le zip Kaggle contient parfois deux artéfacts à supprimer :

```bash
# Linux / macOS
rm -rf data/chest_xray/__MACOSX data/chest_xray/chest_xray
```

```powershell
# Windows
Remove-Item -Recurse -Force data\chest_xray\__MACOSX -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force data\chest_xray\chest_xray -ErrorAction SilentlyContinue
```

### 5.D — Vérifier la structure

```bash
# Linux / macOS
ls data/chest_xray/train data/chest_xray/test data/chest_xray/val
```

```powershell
# Windows
Get-ChildItem data\chest_xray\train, data\chest_xray\test, data\chest_xray\val
```

Chaque sous-dossier doit contenir `NORMAL/` et `PNEUMONIA/`. Comptes attendus (dataset Kaggle officiel) :

| Split | NORMAL | PNEUMONIA |
|---|---|---|
| `train` | 1 341 | 3 875 |
| `test`  | 234   | 390 |
| `val`   | 8     | 8 |

> Le code accepte indifféremment `data/chest_xray/` (lowercase, sortie Kaggle) ou `data/chest_Xray/` (avec X majuscule, convention historique du projet) — pas besoin de renommer.

---

## 6. Lancer les composants

### 6.1 — Dashboard complet (API + frontend)

```bash
# Depuis la racine du projet
npm run dev
```

Lance les deux services en parallèle :
- API FastAPI : http://localhost:8000
- Frontend React : http://localhost:5173

Alternative Linux/macOS via Make :

```bash
make dev
```

### 6.2 — Notebooks Jupyter

```bash
# Linux / macOS
.venv/bin/jupyter lab notebooks
make notebook   # raccourci

# Windows
.venv\Scripts\jupyter lab notebooks
```

Ton navigateur s'ouvre sur JupyterLab (`http://localhost:8888/lab`). Si pas d'ouverture auto, copie l'URL avec `?token=` affichée dans le terminal.

Premier notebook recommandé : **`01_eda_pneumonia.ipynb`** — analyse exploratoire complète du dataset.

### 6.3 — Scripts en ligne de commande

Les wrappers CLI sont **fonctionnels**. Chacun expose `--help` :

```bash
# Régression logistique / MLP / CNN
.venv/bin/python scripts/train_baseline.py --help
.venv/bin/python scripts/train_mlp.py --help
.venv/bin/python scripts/train_cnn.py --help          # backend python/numpy

# CNN GPU rapide (CuPy) — modèle de production
.venv/bin/python scripts/train_best_cnn.py --device gpu
.venv/bin/python scripts/train_resplit_cnn.py --device gpu --image-size 96 --n-models 3

# Comparaison K-Fold + rapport
.venv/bin/python scripts/compare_algos.py --k 5 --train-limit 500
.venv/bin/python scripts/generate_report.py            # -> docs/REPORT.html
```

Détails et exemples complets : [`docs/USAGE.md`](USAGE.md).
(Adapter `python` → `.venv\Scripts\python` sur Windows.)

---

## 7. Vérification rapide « tout marche »

```bash
# Linux / macOS
.venv/bin/python -c "
import sys; sys.path.insert(0, '.')
from src.models.baseline import BaselineModel
from src.models.mlp import MLP
import train_mnist, model_io
print('OK')
"
```

Si ça affiche `OK`, les imports principaux sont fonctionnels.

---

## 8. Troubleshooting

| Symptôme | Cause probable | Solution |
|---|---|---|
| `python` non reconnu (Windows) | Python pas dans le PATH | Utiliser `py` à la place, ou réinstaller Python en cochant **Add to PATH** |
| `ModuleNotFoundError: No module named 'X'` | Le venv n'est pas activé OU pip a installé dans le mauvais Python | Vérifier que tu utilises `.venv\Scripts\python` (Windows) ou `.venv/bin/python` (Linux/macOS) |
| `OSError: Could not find kaggle.json` | Token Kaggle pas placé au bon endroit | Voir §5.A — `~/.kaggle/kaggle.json` ou `~/.kaggle/access_token` |
| `numba` install fail sur Python 3.13 | Numba ne supporte pas encore 3.13 | Cf. §3.3 — installer les deps sans numba, ou installer Python 3.12 |
| Activation `.venv\Scripts\Activate.ps1` bloquée | Politique d'exécution PowerShell | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, ou utiliser les exes avec chemin complet |
| `npm run dev` plante avec port occupé | Port 5173 ou 8000 déjà pris | `taskkill /F /IM node.exe` (Windows) ou `lsof -i :5173` (Linux/macOS) pour localiser |
| CUDA / Numba : `NumbaWarning: CUDA driver library cannot be found` | Pas de GPU NVIDIA / driver pas installé / CUDA 13+ | Utiliser le backend Python pur (`use_numba=False` dans `train_mnist.py`) |
| Le notebook dit `[!] Le dataset n'est pas présent` | `data/chest_xray/` ou `data/chest_Xray/` introuvable | Voir §5 — re-télécharger le dataset |

---

## 9. Pour aller plus loin

- Architecture du dashboard → [`ARCHITECTURE.md`](../ARCHITECTURE.md)
- Description du dataset → [`DATASET.md`](./DATASET.md)
- Vue pédagogique des algorithmes → [`ALGORITHMS.md`](./ALGORITHMS.md)
- Décisions structurantes → [`decisions/`](./decisions/)
