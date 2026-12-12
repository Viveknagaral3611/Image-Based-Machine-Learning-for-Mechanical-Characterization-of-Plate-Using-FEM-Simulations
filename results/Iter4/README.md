# Final Iter4 results

This folder archives the completed run `Colab_run_20261202_113846_619800_UTC`, its training output `training_113902_101121`, and the saved prediction `prediction_20261202_113930_552001_UTC`.

## Contents

| Folder | Contents |
| --- | --- |
| `training/` | Training summary, combined metadata, split manifest, validation and test metrics, case-level errors, parity and contour figures, numerical warnings, and saved models |
| `validation/` | The completed dataset-validation and merge outputs from the same run |
| `run/` | Final Colab settings, normalized metadata, runtime versions, preflight report, and console logs |
| `prediction/` | Peak predictions, all three saved field predictions and contours, and the prediction-domain summary for one new parameter combination |

These are the original final-run files. Absolute Colab paths inside JSON, CSV, and log files describe the archived execution environment and are not expected to resolve on another computer. Use `data/Original50` and `data/Expanded125` when reproducing the study.

## Model provenance

- Model selection used **85 training cases** and **55 validation cases**.
- `training/evaluation_model.joblib` was fitted on **140 training-plus-validation cases** and assessed on **35 held-out test cases**. The archived test metrics refer to this evaluation.
- `training/displacement_model.joblib` was subsequently fitted on **all 175 cases** for new predictions. The 35 test cases are not an independent test of this deployment model.
- Nearby `F/t` values were grouped before partitioning, using the recorded 2% group tolerance and seeds.
- Gaussian process regression and POD–Gaussian process regression were selected as the learned methods. Polynomial/Ridge and the mechanics references remain included for comparison.

| Test quantity | GPR / POD–GPR | Mechanics reference |
| --- | ---: | ---: |
| Peak displacement RMSE (mm) | 1.263404 × 10^-6 | 4.362138 × 10^-9 |
| Peak displacement MAPE (%) | 0.001708908 | 0.000002849009 |
| Mean relative field L2 error (%) | 0.001713806 | 0.000002453150 |

The mechanics references achieved the lowest errors for this fixed-geometry, linear-elastic dataset. One retained POD mode represented essentially all field variation. Validation errors were larger than test errors; the fitting subsets and held-out groups differ. Read `training/numerical_warnings.txt` and the full metric tables alongside the selected-model scores. The saved runtime versions are documented in `training/training_summary.json` and `run/runtime_versions.json`; use the recorded software environment when loading saved models or comparing numerical results.

## Saved new-case prediction

The saved prediction uses **F = 6050 N, E = 71.7 GPa, t = 2.5 mm**. The GPR scalar prediction is approximately **0.08393175 mm** and the POD–GPR field maximum is approximately **0.08393113 mm**. The archived domain checks classified this input as within the fitted input domain.

There is no matching independent ANSYS solution in this prediction folder. Agreement with the mechanics baseline is a consistency check and does not establish this new case's prediction error.

To make another prediction from the saved deployment model, use a compatible Python environment and run:

```bash
python src/combined_model.py --mode predict \
  --model results/Iter4/training/displacement_model.joblib \
  --force 6050 --modulus 71.7 --thickness 2.5 \
  --non-interactive --output local_runs/prediction
```

The images below are original saved outputs, not a new training run.

![Held-out FEA and POD–GPR field comparison](training/test_field_pod_gaussian_process_Run_001.png)

![Saved new-parameter POD–GPR displacement prediction](prediction/pod_gaussian_process_prediction.png)
