# Data dictionary — PlantVillage

| Column | Type | Description |
|---|---|---|
| `filepath` | string | Path relative to `data/raw/plantvillage` (e.g. `color/Tomato___healthy/img.jpg`). |
| `label` | int | Integer class id (0–37), consistent with `labels.json`. |
| `class_name` | string | Original PlantVillage folder name (`Crop___Disease` or `Crop___healthy`). |
| `crop` | string | Crop species parsed from `class_name` (e.g. `Tomato`, `Apple`). |
| `disease` | string | Disease name parsed from `class_name`; `healthy` for healthy controls. |
| `leaf_id` | string | Group of images of the same physical leaf. A leaf belongs to one split only. |
| `leaf_source` | string | `map` if `leaf_id` comes from `leaf-map.json`; `filename` if the map has no entry and the id is derived from the file name. |

## Classes

38 mutually exclusive classes across 14 crops:

Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Bell Pepper,
Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.

## Splits

70/15/15 train/validation/test split, stratified by class and grouped by `leaf_id`,
with a fixed seed (`params.yaml`). Whole leaves are never divided, so the image
shares are close to the ratios but not exact. The official 80/20 split of the
dataset is not used.

### Known limitations

- Leakage cannot be ruled out for images with `leaf_source = filename`: the map
  does not say which of them show the same leaf. Some classes have no map entry.
- Some classes have few leaf groups, so their validation and test metrics are unstable.
- Photos show a single leaf on a plain background; results may not carry over to
  photos taken in the field.

## Provenance

- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for
  Image-Based Plant Disease Detection*. Frontiers in Plant Science.
- Hugging Face: `mohanty/PlantVillage` (license CC-BY-SA-3.0).
