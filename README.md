# Image-Based Machine Learning for Mechanical Characterization of a Plate Using FEM Simulations

MLxFEA is a Python and Google Colab workflow that predicts how a plate with a circular hole deforms under load. It learns from 2D ANSYS Static Structural finite-element simulations of a 100 × 50 mm plate with a 10 mm hole radius. It takes three numerical inputs and returns both a peak displacement and a full displacement field. Each simulated field is represented as an image-like numerical grid, with a mask that excludes the hole from field fitting and scoring.

- **Inputs** are total applied force in N, Young's modulus in GPa, and uniform plate thickness in mm.
- **Outputs** are peak total displacement, horizontal and vertical displacement fields (`UX` and `UY`), and the displacement magnitude field (`UMAG`), all in mm. The notebook also generates contour plots.

The study assumes a fixed geometry, support and loading configuration, and Poisson's ratio. The ANSYS cases use linear elasticity, plane stress, and small deformation. The workflow covers forward displacement prediction within that simulation family. Stress prediction and inverse material identification are outside its scope.

## Run in Google Colab

[Open the Iter4 notebook in Colab](https://colab.research.google.com/github/Viveknagaral3611/Image-Based-Machine-Learning-for-Mechanical-Characterization-of-Plate-Using-FEM-Simulations/blob/main/notebooks/MLxFEA_Iter4.ipynb) · [View the notebook on GitHub](notebooks/MLxFEA_Iter4.ipynb)

1. Use the bundled datasets described below, or keep your own copies in Google Drive. Use a **CPU runtime** in Colab and run Steps 1–2 to mount Drive and install the notebook's Python dependencies.
2. In Step 3, set `ORIGINAL_FOLDER`, `EXPANDED_FOLDER`, and `RESULTS_PARENT`. Set the metadata file paths if your filenames differ from the notebook defaults. Review the assumptions before confirming that the datasets are compatible.
3. Run Steps 4–9 in order to load the embedded code, check all cases, validate the arrays, train the models, and compare predictions with held-out ANSYS results.
4. For a new prediction, enter force, modulus, and thickness in Step 10 and set `PREDICTIONS_PARENT`. The notebook uses the model from the current run or an existing `displacement_model.joblib` file you specify.

### Dataset inputs

The study uses **175 simulation cases** across **Original50** (50 cases at 2.5 mm thickness) and **Expanded125** (125 cases with thickness variation). For each dataset, point the notebook at the folder containing:

- `processed_fields/arrays/Run_###_ML.npy` with one `(4, 128, 256)` array per run. The channels are `[UX, UY, UMAG, mask]`. Displacements are in mm. The mask uses 1 for plate material and 0 for the hole.
- A metadata CSV or ANSYS design-point log that maps each run to force, modulus, and thickness. A prepared CSV can use `Run`, `Force_N`, `E_GPa`, and `Thickness_mm`, plus optional `ANSYS_Umax_mm` and `ArrayFile`. When a peak is missing from the log, the workflow uses the raw nodal peak when available or the gridded peak.
- Raw ANSYS nodal CSV exports in `raw_fields/` when available. The code uses these to check coordinate bounds and recover missing nodal peaks.

The repository includes the **final 175-case datasets** under [data/](data/README.md) and the **archived Iter4 results and models** under [results/Iter4/](results/Iter4/README.md). Raw nodal CSVs, processed arrays, and final normalized metadata are supplied for both datasets. The notebook embeds the modules under [src/](src/) so it can run directly in Colab with access to the data. Source checksums and provenance are listed in [FINAL_ARTIFACTS.csv](FINAL_ARTIFACTS.csv).

## Models and evaluation

- **Peak displacement** compares polynomial Ridge regression and Gaussian process regression with a mechanics baseline proportional to `F / (E × t)`.
- **Full displacement field** compresses the `UX` and `UY` fields using proper orthogonal decomposition (POD). Ridge or Gaussian process regression predicts the mode coefficients, and the reconstructed components give the magnitude. A mechanics baseline scales a fitted reference field by `F / (E × t)`.
- **Evaluation** groups nearby `F / t` values to keep similar load levels together across the train, validation, and test sets. Validation selects the learned methods. The evaluation models are refitted on train and validation data before scoring on the held-out test set. A separate deployment model is refitted on all usable cases for future predictions.

In the recorded Iter4 run, the split was **85 training, 55 validation, and 35 test cases**. Gaussian process regression and POD with Gaussian process regression were the selected learned models. The mechanics baselines achieved the lowest errors for this fixed linear-elastic study.

| Model | Held-out test metric | Value |
| --- | --- | ---: |
| Gaussian process regression | Peak displacement RMSE | 1.26 × 10⁻⁶ mm |
| POD with Gaussian process regression | Mean relative field L2 error | 0.00171% |
| Mechanics scaling baseline | Peak displacement RMSE | 4.36 × 10⁻⁹ mm |
| Mechanics field baseline | Mean relative field L2 error | 0.000002% |

These results measure agreement with held-out ANSYS simulations. Predictions outside the training domain are flagged in the prediction summary.

## Outputs

Each run writes metadata and validation reports, metric CSVs, parity plots, displacement contour comparisons, and evaluation and deployment models to a timestamped Drive folder. Predictions produce a peak summary CSV, full-field NumPy arrays and contour plots, and a JSON summary.

## Use the bundled datasets in Colab

After running notebook Steps 1–2, clone the repository in a new code cell:

```python
!git clone --depth 1 https://github.com/Viveknagaral3611/Image-Based-Machine-Learning-for-Mechanical-Characterization-of-Plate-Using-FEM-Simulations.git /content/MLxFEA
```

In Step 3, use these dataset paths and keep the recorded split settings for a comparable evaluation:

```python
PROJECT_FOLDER = "/content/MLxFEA/data"
ORIGINAL_FOLDER = "/content/MLxFEA/data/Original50"
EXPANDED_FOLDER = "/content/MLxFEA/data/Expanded125"
ORIGINAL_METADATA_FILE = "/content/MLxFEA/data/Original50/metadata.csv"
EXPANDED_METADATA_FILE = "/content/MLxFEA/data/Expanded125/metadata.csv"
RESULTS_PARENT = "/content/drive/MyDrive/MLxFEA_New_Runs"
```

The included data and archived outputs total approximately 427 MB before Git compression. Only the final study datasets and Iter4 output run are included. The saved source files retain their original bytes and their archived absolute Colab paths; new runs should use the paths above.

For local validation, training, and prediction commands, see the [dataset guide](data/README.md) and [Iter4 results guide](results/Iter4/README.md). The original notebook and Python modules are unchanged.
