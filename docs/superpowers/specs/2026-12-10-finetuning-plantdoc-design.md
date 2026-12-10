# Design: fine-tuning su foto di campo (PlantDoc)

## Perché

Il DenseNet121 raggiunge 99% su PlantVillage ma crolla su foto di campo. Vogliamo ridurre il divario e misurarlo in modo riproducibile.

Baseline ricalcolata il 10/12/2026 (classi in comune con PlantDoc):

| Insieme | Accuracy | Macro-F1 |
|---|---|---|
| PlantDoc intero (2.578) | 28,6% | 24,4% |
| PlantDoc test ufficiale (236) | 37,3% | 33,7% |

## Obiettivi

- Migliorare accuracy e macro-F1 sul test ufficiale PlantDoc.
- Mantenere il macro-F1 sul test PlantVillage almeno al 95% (soglia proposta).
- Rendere tutto riproducibile con DVC e tracciato su MLflow.

Non obiettivi: sostituire `models/model.pt`, rimozione dello sfondo, DANN/MMD, nuovi dataset.

Sarebbe un fallimento: scegliere epoche o iperparametri guardando un test set.

## Approcci considerati

1. **Fine-tuning su PlantVillage + PlantDoc insieme (scelto).** Limita il forgetting e mantiene le 38 classi.
2. Fine-tuning solo su PlantDoc: più semplice, ma maggiore perdita su PlantVillage.
3. Solo augmentation su PlantVillage: nessuna etichetta di campo, guadagno atteso minore.

Scartata dopo prova: ricalibrazione della BatchNorm (nessun guadagno, PlantVillage da 99,4% a 89,5%).

## Dati

- Fonte: `geraldmc/plantdoc-full`, revisione `bd2f049c3900606ab5713ac08cc750d52a503eb9`, CC-BY-4.0.
- Test: lo split `test` ufficiale (236).
- Validation: 15% stratificato dello split `train` ufficiale, seed 42.
- Train: il resto.
- Duplicati esatti: tolti da train e validation quelli presenti nel test, e dal train quelli presenti in validation. Le immagini identiche con classi diverse sono escluse da train e validation. Il test resta quello ufficiale.
- Le 28 classi PlantDoc sono mappate sugli id di `labels.json`.
- L'orientamento EXIF viene applicato al caricamento.

## Training

- Si parte dai pesi di `models/model.pt`; le uscite restano 38.
- Sblocco graduale in tre fasi: solo classificatore; ultimo dense block; tutta la rete, con learning rate decrescente.
- Ogni epoca mescola foto di campo e PlantVillage al 50/50 (PlantVillage campionato).
- Augmentation più forte: crop ampio, rotazione, prospettiva, colore, blur.
- Checkpoint migliore scelto sul macro-F1 della validation PlantDoc, tra le epoche in cui la validation PlantVillage resta sopra la soglia.
- Per la validation PlantVillage durante il training basta un sottoinsieme fisso e stratificato.

## Valutazione e tracciamento

- Stesso codice di valutazione per baseline e modello fine-tuned.
- Su PlantDoc: accuracy, macro-F1, balanced accuracy, top-3 sulle 28 classi, più l'accuracy sulle 38.
- Su PlantVillage test: accuracy e macro-F1.
- MLflow, esperimento `plant-disease-diagnosis`: un run per la baseline e uno per ogni fine-tuning, con tag `parent_train_run_id`. Le prove veloci hanno `smoke_test=true`.

## Pipeline

Nuovi stage in `dvc.yaml`: download PlantDoc, split, valutazione baseline, fine-tuning, valutazione fine-tuned. Parametri in nuove sezioni di `params.yaml`. Uscite: `models/finetuned.pt`, i suoi metadati e i report JSON.

**Vincolo:** il codice nuovo va in moduli nuovi. Modificare `data.py`, `model.py`, `train.py`, `evaluate.py` o `config.py` invaliderebbe gli stage esistenti e farebbe riaddestrare la baseline.

## Limiti

- 236 immagini di test: l'incertezza sull'accuracy è di circa ±6 punti.
- Si controllano solo i duplicati esatti, non quelli quasi identici.
- Le 10 classi assenti da PlantDoc non sono valutabili sul campo.

## Ambiente

PyTorch `2.14.1+cu130` installato (solo Windows, in `pyproject.toml` e `uv.lock`).

## A discrezione di chi implementa

Epoche e learning rate per fase, nomi dei moduli, parametri precisi dell'augmentation, test automatici.

I comandi Git e DVC li esegue Luan.
