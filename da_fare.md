# Piano `feature/dvc-integration` (Milestone 2)

Branch di lavoro: `feature/dvc-integration` (traccia `origin/feature/dvc-integration`).
Al termine: PR verso `milestone-2`, review di Marco. Poi PR `milestone-2` → `main`.

Riferimento: Lanubile, Martínez-Fernández, Quaranta, *Teaching MLOps in Higher Education
through Project-Based Learning* (arXiv 2302.01048). Il Milestone 2 chiede riproducibilità
della pipeline: Cookiecutter, Git/GitHub Flow + DVC, MLflow. Valutazione: poor / fair / good
(good = applicazione estesa, non solo `dvc add`).

## Fase 0: Prerequisiti (da fare tu)
- [ ] 0.1 Creare il repo su DagsHub collegando `marcogarof/plant-disease-diagnosis` da GitHub
- [ ] 0.2 Aggiungere Marco come collaboratore su DagsHub
- [ ] 0.3 Generare un token (DagsHub → Settings → Tokens), da tenere solo in locale
- [ ] 0.4 Allineare l'ambiente con `uv sync` (Makefile dice Python 3.12, il locale è 3.11.9)

## Fase 1: Setup DVC
- [ ] 1.1 `dvc init` (crea `.dvc/`, `.dvcignore`)
- [ ] 1.2 `dvc remote add -d origin https://dagshub.com/<utente>/<repo>.dvc`
- [ ] 1.3 Credenziali con `--local` (finiscono in `.dvc/config.local`, ignorato da Git):
  ```
  dvc remote modify origin --local auth basic
  dvc remote modify origin --local user <utente_dagshub>
  dvc remote modify origin --local password <TOKEN>
  ```
- [ ] 1.4 Verificare che `.dvc/config.local` sia ignorato (`git status`, `git check-ignore`)
- [ ] 1.5 Commit: `chore: initialize DVC with DagsHub remote`

## Fase 2: Correggere il `.gitignore`
Ora c'è `/data/`, che ignora tutto e impedirebbe a Git di vedere i file `.dvc`.
- [ ] 2.1 Sostituire con regole granulari:
  ```
  /data/raw/*
  /data/interim/*
  /data/processed/*
  /data/external/*
  !/data/**/.gitkeep
  !/data/**/*.dvc
  ```
  (oppure lasciare che DVC gestisca i `.gitignore` per ogni output)
- [ ] 2.2 Commit

## Fase 3: Parametri e script dati
`config.py` definisce già `PARAMS_FILE`, `LABELS_FILE` e le cartelle dati: usare quelli.
- [ ] 3.1 `params.yaml`: seed, rapporti 70/15/15, fonte dati (dimensione immagine da concordare con Marco)
- [ ] 3.2 `plant_disease_diagnosis/dataset.py`: download PlantVillage da Hugging Face (`mohanty/PlantVillage`) in `data/raw/`
- [ ] 3.3 `plant_disease_diagnosis/features.py`: manifest CSV (`filepath`, `label`, `class_name`, `crop`, `disease`, vedi `references/data_dictionary.md`) + `labels.json`
- [ ] 3.4 `plant_disease_diagnosis/splitting.py`: split stratificato train/val/test, seed fisso
- [ ] 3.5 Testare gli script a mano: due esecuzioni devono dare lo stesso hash
- [ ] 3.6 Un commit per script (`feat: add dataset download`, ecc.)

## Fase 4: Pipeline `dvc.yaml`
| Stage | cmd | deps | params | outs |
|---|---|---|---|---|
| `download` | `python -m plant_disease_diagnosis.dataset` | `dataset.py` | `data.source` | `data/raw/plantvillage` |
| `manifest` | `... features` | raw, `features.py` | - | `data/interim/manifest.csv`, `data/processed/labels.json` |
| `split` | `... splitting` | manifest, `splitting.py` | `split.seed`, `split.ratios` | `data/processed/{train,val,test}.csv` |

- [ ] 4.1 Scrivere `dvc.yaml`
- [ ] 4.2 `dvc repro`
- [ ] 4.3 Controllare `dvc dag` e `dvc status`
- [ ] 4.4 Commit di `dvc.yaml`, `dvc.lock`, `params.yaml` e dei `.gitignore` generati

## Fase 5: Push dei dati su DagsHub
- [ ] 5.1 `dvc push`
- [ ] 5.2 Verificare che il dataset compaia in DagsHub (tab Data/Files)
- [ ] 5.3 Test di riproducibilità: clone pulito in una cartella temporanea, `dvc pull` + `dvc repro`, hash identici

## Fase 6: Integrazione con il team
- [ ] 6.1 `Makefile`: target `data` (`dvc pull`) e `repro` (`dvc repro`)
- [ ] 6.2 Aggiornare README (Quickstart/DVC) e `references/data_dictionary.md` se cambiano i campi
- [ ] 6.3 Documentare in `docs/`: aggiungere dati, cambiare parametri, usare `dvc diff` / `dvc params diff`
- [ ] 6.4 Concordare con Marco (`feature/mlflow-integration`): `train.py` legge `params.yaml` e logga in MLflow l'hash del dataset (`.dvc`); poi si aggiunge lo stage `train` in `dvc.yaml`

## Fase 7: Chiusura
- [ ] 7.1 `git push` su `feature/dvc-integration`
- [ ] 7.2 PR verso `milestone-2`, review di Marco (GitHub Flow)
- [ ] 7.3 Dopo il merge, Marco prova `dvc pull` su `milestone-2`

## Rischi e note
- Token e credenziali: mai nel repo, solo `--local`.
- ~54k immagini piccole: `dvc push`/`pull` lenti; tracciare la cartella come unica directory.
- Dataset CC-BY-SA-3.0: citarlo nei docs.
- Punti sensibili con Marco: `params.yaml`, `dvc.yaml`, `train.py`. Dividersi chi scrive cosa prima di iniziare.

## Da decidere / servono domani
1. Username DagsHub e nome del repo
2. Repo DagsHub creato e collegato a GitHub?
3. Gli script della Fase 3 li scrive Claude oppure li scrivi tu (e Claude fa solo DVC)?
4. Eventuali requisiti specifici del Milestone 2 (rubrica/consegna del corso SE4AI)
