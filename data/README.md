# Final study datasets

These are the numerical datasets used by the final Iter4 displacement-prediction run. The two datasets contain 175 simulation cases in total. Run numbers restart in each dataset, so identify a case using both the dataset name and run number.

| Dataset | Cases | Young's modulus | Thickness | Force |
| --- | ---: | --- | --- | --- |
| Original50 | 50 | 68.1, 69.9, 71.7, 73.5, 75.3 GPa | 2.5 mm | 1100–11000 N |
| Expanded125 | 125 | The same five modulus levels | 0.75, 1.5, 2.5, 4, 6 mm | Thickness-dependent levels, 721–29268 N overall |

The force range is coupled to thickness by the original DOE. These bounds do not establish support for every combination inside a rectangular parameter range. All cases share the same plate geometry, supports, load direction, and Poisson's ratio.

## Folder contents

Each dataset contains:

- `processed_fields/arrays/Run_###_ML.npy`: the final processed numerical field for each case.
- `raw_fields/Run_###.csv`: the original ANSYS nodal exports used in the final run.
- `metadata.csv`: the normalized run-to-input labels saved by the final Iter4 notebook.
- `source_metadata/`: the original design-point log and, for Expanded125, the source dataset metadata.

The NumPy array shape is `(4, 128, 256)`. Channels are `UX`, `UY`, displacement magnitude `UMAG`, and the binary material mask. Displacements and coordinates are expressed in mm. A mask value of 1 denotes plate material; 0 denotes the hole. The numerical arrays are the learning targets for field prediction; exported RGB screenshots are not model inputs. The model inputs are force in N, modulus in GPa, and thickness in mm.

Original runs 1–8 use the confirmed original DOE input labels and recover their missing scalar displacement targets from the supplied raw nodal files. This reproduces the final run's target provenance: 167 ANSYS-metadata peaks and 8 raw-nodal peaks. Keep both the raw and processed folders when reproducing the recorded evaluation. Stress and strain values retained in source metadata are not trained outputs of this displacement model.

## Validate the included data

From the repository root, after installing the dependencies used by the notebook:

```bash
python src/combined_model.py --mode validate \
  --old data/Original50 --new data/Expanded125 \
  --old-log data/Original50/metadata.csv \
  --new-log data/Expanded125/metadata.csv \
  --recover-original-doe --confirm-compatible --non-interactive \
  --output local_runs/validation
```

Use a new output directory for each invocation. To train on the same data, change `--mode validate` to `--mode train` and choose another output directory. The repository's original notebook remains available under `notebooks/MLxFEA_Iter4.ipynb`.

The archived combined case identifiers, target sources, and train/validation/test assignments are recorded in [the final dataset manifest](../results/Iter4/training/dataset_manifest.csv). Its absolute paths identify the original Colab run; use the relative paths in this repository for a new run.

Byte sizes, source file IDs, SHA-256 checksums, and Git blob hashes are recorded in [FINAL_ARTIFACTS.csv](../FINAL_ARTIFACTS.csv). All archived data and results were copied from the selected Drive sources without changing their bytes.
