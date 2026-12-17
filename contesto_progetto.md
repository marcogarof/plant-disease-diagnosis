# Contesto del progetto (aggiornato al 3 dicembre 2026)

Sintesi del lavoro svolto con l'assistente, da far leggere all'inizio di una nuova sessione.
Lo stato può essere cambiato: verificare sempre nel repository.

## Istruzioni per l'assistente
- Rispondere in italiano; codice e commenti in inglese, semplici e brevi.
- I comandi Git e DVC li esegue di norma Luan.
- Non leggere né stampare `.env` e `.dvc/config.local`; nessun token in chat o nei file tracciati.
- Niente notebook o testi lunghi: solo le analisi necessarie.

## Progetto
- Diagnosi di malattie delle piante da foto di foglie (PlantVillage, 38 classi). Progetto MLOps universitario.
- Team: Luan (dati, DVC, riproducibilità) e Marco (MLflow, esperimenti).
- GitHub: `marcogarof/plant-disease-diagnosis`.
- DagsHub in uso: `LuanNurja02/plant-disease-diagnosis` (remote DVC `.dvc`, MLflow `.mlflow`).

## Stato
- PR #12 (`feature/dvc-integration` → `milestone-2`) unita.
- Commit `f802fd8` su `milestone-2`: remote DVC spostato sul nuovo repo DagsHub; `dvc status -c` allineato al momento del push.
- `main` non contiene ancora il lavoro della Milestone 2.

## Cosa è stato fatto
- Pipeline `dvc.yaml`: `download` (`dataset.py`) → `manifest` (`features.py`) → `split` (`splitting.py`).
- `params.yaml`: dataset `mohanty/PlantVillage`, revisione fissata, variante `color`, seed 42, split 70/15/15.
- Notebook `notebooks/1.0-ln-eda.ipynb`, data dictionary aggiornato.
- Rimossa da `pyproject.toml` la riga `license = { file = "LICENSE" }` che faceva fallire `uv sync`.

## Decisioni sui dati
- Split per `leaf_id` e stratificato per classe, per evitare leakage.
- 54.305 immagini; train 38.014, val 8.144, test 8.147.
- Circa 24% delle immagini senza voce in `leaf-map.json`: leakage non escludibile per queste.
- Nessuna pulizia; i duplicati esatti restano (nessuno attraversa gli split). Una immagine è RGBA: usare `convert("RGB")`.
- Classi sbilanciate: usare macro-F1, valutare pesi di classe.
- Preprocessing e augmentation al caricamento, non nella versione DVC.
- Modificare anche solo un commento nei tre script richiede `dvc repro`, `dvc push` e commit di `dvc.lock`.

## Problemi risolti
- Il vecchio repo DagsHub (`marcogarof/...`) mostrava Files vuoto, pur avendo i branch via `git ls-remote`. Causa non accertata. Risolto spostando il remote su un nuovo repo.
- DagsHub: i dati DVC stanno nella scheda Files; le schede Datasets, Experiments e DagsHub Storage (bucket S3) sono altra cosa.

## Da fare
- Verificare che Marco sia collaboratore del nuovo DagsHub e che il suo `dvc pull` funzioni.
- README e `Makefile` non allineati alla pipeline (`dataset download` non esiste).
- README e `docs/introduction.md` citano modelli diversi dal ML Canvas (ResNet50, DenseNet121).
- `LICENSE` mancante, link nel README rotto.
- `.gitignore` esclude `.github/`: da togliere prima di aggiungere la CI.
- PyTorch installato solo CPU: configurare CUDA per addestrare.
- Training e valutazione (non esiste `modeling/`), poi stage `train` ed `evaluate` in `dvc.yaml`.
- `docs/introduction.md` richiede per la M2 anche pipeline Prefect ed esecuzione in CI: decidere con Marco.

## Fasi successive
M3 qualità (Pytest, Great Expectations, copertura ≥ 80%), M4 API FastAPI e server MCP (`diagnose_leaf`), M5 Docker e CI/CD, M6 monitoraggio.
