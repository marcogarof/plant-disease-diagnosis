# Fine-tuning su foto di campo: strategia e risultati

## In breve

Il fine-tuning porta il macro-F1 sulle foto di campo da **0,34 a 0,58**, perdendo circa **1 punto** su PlantVillage. Il divario si è ridotto, ma non è chiuso.

## Il problema

Il DenseNet121 era stato addestrato solo su PlantVillage (foglie singole, sfondo uniforme). Su PlantDoc (foto di campo) le prestazioni crollavano: è il *domain shift*.

## Cosa è stato fatto

Non si è ripartiti da zero: si è preso il modello già addestrato (`models/model.pt`) e lo si è ritoccato aggiungendo foto di campo. Il risultato è `models/finetuned.pt`; il modello originale non è cambiato.

### Dati di campo (PlantDoc)

Fonte `geraldmc/plantdoc-full` (CC-BY-4.0), con versione fissata. Ha 28 classi in comune con le 38 di PlantVillage.

| Insieme | Immagini | A cosa serve |
|---|---|---|
| Train | 1.980 | Il modello impara |
| Validation | 349 | Si sceglie l'epoca migliore |
| Test | 236 | Giudizio finale (split ufficiale) |

Le copie esatte delle foto di test sono state tolte da train e validation, e le foto identiche con etichette diverse sono state escluse.

### Baseline e fine-tuning a confronto

| | Training originale (baseline) | Fine-tuning |
|---|---|---|
| Punto di partenza | Pesi ImageNet | Pesi della baseline |
| Dati | Solo PlantVillage | PlantVillage e PlantDoc, circa 50/50 |
| Epoche | 3 | 12, in tre fasi |
| Layer addestrati | Tutta la rete | Sbloccati gradualmente |
| Learning rate | 0,0001 | 0,001 → 0,0001 → 0,00001 |
| Batch | 16 | 32 |
| Augmentation | Leggera | Più forte |

Le tre fasi:

1. **Solo il classificatore** (2 epoche).
2. **Ultimo dense block** (4 epoche).
3. **Tutta la rete** (6 epoche), con passi molto piccoli.

L'augmentation più forte (tagli ampi, rotazioni, prospettiva, colore, sfocatura) imita la variabilità delle foto reali.

Il modello salvato è quello dell'**epoca 11**: la migliore sulla validation di campo (macro-F1 0,61) tra le epoche con macro-F1 su PlantVillage almeno 0,95.

## Risultati sui test

### Foto di campo (PlantDoc, 236 immagini)

| Metrica | Baseline | Fine-tuned | Differenza |
|---|---|---|---|
| Accuracy | 37,3% | **58,1%** | +20,8 |
| Macro-F1 | 33,7% | **57,6%** | +23,9 |
| Balanced accuracy | 37,7% | **57,9%** | +20,2 |
| Top-3 accuracy | 59,7% | **86,0%** | +26,3 |
| Accuracy su 38 classi | 33,1% | **56,4%** | +23,3 |

Le prime quattro metriche considerano solo le 28 classi presenti in PlantDoc. L'ultima lascia il modello libero di scegliere tra tutte le 38, come nell'uso reale.

### PlantVillage (8.147 immagini)

| Metrica | Baseline | Fine-tuned | Differenza |
|---|---|---|---|
| Accuracy | **99,2%** | 98,4% | −0,8 |
| Macro-F1 | **99,0%** | 98,0% | −1,0 |

## Confronto globale

| | Baseline | Fine-tuned |
|---|---|---|
| Foto di campo corrette | 88 su 236 | **137 su 236** |
| Errori su PlantVillage | **65 su 8.147** | 129 su 8.147 |
| Divario di macro-F1 tra i due test | 65,3 punti | **40,4 punti** |

- **Guadagno:** 49 foto di campo corrette in più, ben oltre l'incertezza di un test così piccolo.
- **Costo (*forgetting*):** gli errori su PlantVillage quasi raddoppiano, pur restando l'1,6% del totale.
- **Giudizio:** per foto scattate sul campo il modello fine-tuned è nettamente preferibile. Per foglie su sfondo uniforme la baseline resta leggermente migliore.

## Risultati per classe (foto di campo)

La tabella riporta la *recall*: quante foto di una classe vengono riconosciute. 20 classi migliorano, 3 restano uguali, 4 peggiorano.

| Classe | Foto | Baseline | Fine-tuned |
|---|---|---|---|
| Strawberry healthy | 8 | 25% | 100% |
| Raspberry healthy | 7 | 86% | 100% |
| Grape Black rot | 8 | 25% | 88% |
| Grape healthy | 12 | 67% | 83% |
| Squash Powdery mildew | 6 | 83% | 83% |
| Apple healthy | 9 | 33% | 78% |
| Tomato Septoria leaf spot | 11 | 36% | 73% |
| Corn Common rust | 10 | 30% | 70% |
| Tomato Late blight | 10 | 50% | 70% |
| Tomato Early blight | 9 | 100% | 67% |
| Peach healthy | 9 | 33% | 67% |
| Pepper healthy | 8 | 63% | 63% |
| Apple Cedar rust | 10 | 40% | 60% |
| Blueberry healthy | 11 | 64% | 55% |
| Potato Late blight | 8 | 0% | 50% |
| Potato Early blight | 8 | 38% | 50% |
| Tomato Leaf Mold | 6 | 17% | 50% |
| Apple scab | 10 | 20% | 50% |
| Tomato Yellow Leaf Curl Virus | 6 | 50% | 50% |
| Pepper Bacterial spot | 9 | 67% | 44% |
| Corn Northern Leaf Blight | 12 | 33% | 42% |
| Soybean healthy | 8 | 0% | 38% |
| Tomato healthy | 8 | 0% | 38% |
| Cherry healthy | 10 | 10% | 30% |
| Corn Gray leaf spot | 4 | 50% | 25% |
| Tomato Bacterial spot | 9 | 0% | 22% |
| Tomato mosaic virus | 10 | 0% | 20% |

Con 4–12 foto per classe, questi valori sono solo indicativi.

## Limiti

- Circa 4 foto di campo su 10 sono ancora sbagliate: non basta per fidarsi di una singola diagnosi.
- Con 236 immagini l'incertezza sull'accuracy è di circa ±6 punti.
- Sono stati rimossi solo i duplicati esatti, non le immagini quasi identiche.
- Le 10 classi assenti da PlantDoc non sono valutabili sul campo.
- È stata provata una sola configurazione di fine-tuning, con un solo seed.

## Possibili passi successivi

- Mostrare all'utente le tre diagnosi più probabili (top-3 all'86%).
- Rifiutare le predizioni con confidenza bassa.
- Raccogliere più foto di campo per le classi deboli.
- Confrontare nuove configurazioni sulla validation, non sul test.

## Come riprodurre

```powershell
uv run dvc repro field_baseline field_finetuned
```

- Codice: `plant_disease_diagnosis/field/`
- Parametri: sezioni `field_data` e `finetune` di `params.yaml`
- Metriche: `reports/field_baseline.json` e `reports/field_finetuned.json`
- MLflow su [DagsHub](https://dagshub.com/LuanNurja02/plant-disease-diagnosis.mlflow), esperimento `plant-disease-diagnosis`:
  - `densenet121-eval-field-baseline` (ID `e37bb52673704946b619e9588fa89d28`)
  - `densenet121-finetune-plantdoc` (ID `0689c67687fb4896977a875c7b036f5a`)

Una seconda esecuzione, con lo stesso seed e sullo stesso PC, ha dato risultati identici. Su un'altra GPU possono esserci piccole differenze.
