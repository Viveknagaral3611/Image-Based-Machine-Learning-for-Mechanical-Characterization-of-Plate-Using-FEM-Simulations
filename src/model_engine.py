"""Three-input model engine derived from the original displacement package."""
import json, platform, re
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.spatial import Delaunay
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
VERSION="2.0-combined"
FEATURES=["Force_N","E_GPa","Thickness_mm"]

def partition(data, group_by, seed):
    col={"normalized_load":"NormalizedLoadGroup","modulus":"E_GPa","thickness":"Thickness_mm"}[group_by]
    groups=data[col].to_numpy()
    if len(np.unique(groups))<4:
        raise ValueError("Need at least four distinct split groups.")
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(data,groups=groups))
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1).split(data.iloc[dev],groups=groups[dev]))
    split=np.full(len(data),"test",dtype=object)
    split[dev[tr]]="train";split[dev[va]]="validation"
    return split

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def run_id(value):
    text = str(value).strip()
    m = re.search(r"run[_\s-]*0*(\d+)", text, re.I)
    if m:
        return int(m[1])
    m = re.fullmatch(r"\+?(\d+)(?:\.0+)?", text)
    return int(m[1]) if m else None


def encoded_inputs(value):
    s = str(value)
    e = re.search(r"(?:^|_)E(\d+(?:[p.]\d+)?)", s, re.I)
    f = re.search(r"(?:^|_)F(\d+(?:[p.]\d+)?)", s, re.I)
    return (float(f[1].replace("p", ".")) if f else None,
            float(e[1].replace("p", ".")) if e else None)

def pick_path(title, directory=False):
    """Use native Tk dialog when available, with a terminal fallback."""
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if directory:
            value = filedialog.askdirectory(title=title, parent=root)
        else:
            value = filedialog.askopenfilename(title=title, parent=root)
        if value:
            return Path(value).expanduser().resolve()
    except Exception:
        pass
    finally:
        if root is not None:
            root.destroy()
    value = input(title + "\nPaste path (or Enter to cancel): ").strip().strip('"').strip("'")
    return Path(value).expanduser().resolve() if value else None

def choose(title, items):
    if len(items) == 1:
        return items[0]
    print(title)
    for i, value in enumerate(items, 1):
        print(f"  {i}: {value}")
    return items[int(input("Select number: ")) - 1]

def find_column(columns, aliases):
    wanted = {norm(a) for a in aliases}
    return next((c for c in columns if norm(c) in wanted), None)

def coordinate_factor(x, y, unit):
    spans = np.array([np.ptp(x), np.ptp(y)])
    if unit == "m":
        return 1000.0
    if unit == "mm":
        return 1.0
    # Specific to the documented 100 x 50 mm plate. Do not trust misleading headers.
    if np.allclose(spans, [0.1, 0.05], rtol=0.03, atol=1e-8):
        return 1000.0
    if np.allclose(spans, [100, 50], rtol=0.03, atol=1e-6):
        return 1.0
    raise ValueError(f"Cannot infer coordinate units from spans {spans}. "
                     "Pass --coordinate-unit m or mm after checking the export.")

def read_raw(path, coordinate_unit):
    df = pd.read_csv(path, sep=None, engine="python")
    cols = []
    for aliases in (["Node", "Node_ID", "Node Number"], ["X_mm", "X", "X_m"],
                    ["Y_mm", "Y", "Y_m"], ["UX_mm", "UX", "U_X"],
                    ["UY_mm", "UY", "U_Y"], ["U_MAG_mm", "U_MAG", "UMAG"]):
        c = find_column(df.columns, aliases)
        if c is None:
            raise ValueError(f"Missing raw column {aliases[0]}; found {list(df.columns)}")
        cols.append(c)
    values = df[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Raw field contains NaN or infinity.")
    if len(np.unique(values[:, 0])) != len(values):
        raise ValueError("Duplicate node IDs in raw field.")
    values = values[np.argsort(values[:, 0])]
    factor = coordinate_factor(values[:, 1], values[:, 2], coordinate_unit)
    values[:, 1:3] *= factor
    if np.any(values[:, 5] < 0):
        raise ValueError("Raw displacement magnitude is negative.")
    peak = float(values[:, 5].max())
    residual = float(np.max(np.abs(np.hypot(values[:, 3], values[:, 4]) - values[:, 5])))
    if residual > max(1e-9, peak * 1e-4):
        raise ValueError(f"Raw UMAG disagrees with sqrt(UX²+UY²): residual {residual:g} mm.")
    return values, residual, factor

def load_array(path):
    a = np.load(path, allow_pickle=False)
    if a.ndim != 3 or a.shape[0] != 4 or min(a.shape[1:]) < 2:
        raise ValueError(f"Expected (4, H, W) with channels UX, UY, UMAG, mask; found {a.shape}.")
    if not np.isfinite(a).all():
        raise ValueError("Array contains NaN or infinity; regenerate it rather than filling blindly.")
    if not np.all(np.isclose(a[3], 0, atol=1e-6) | np.isclose(a[3], 1, atol=1e-6)):
        raise ValueError("Mask channel is not binary.")
    mask = a[3] > 0.5
    if mask.all() or not mask.any():
        raise ValueError("Expected a plate mask with both material and hole pixels.")
    if np.any(a[2, mask] < 0):
        raise ValueError("Array displacement magnitude is negative.")
    scale = max(float(np.max(np.abs(a[:3]))), 1e-12)
    if np.max(np.abs(a[:3, ~mask]), initial=0.0) > max(1e-9, scale * 1e-6):
        raise ValueError("Hole contains nonzero displacement values.")
    return a.astype(np.float64), mask

def write_json(path, obj):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    path.write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False), encoding="utf-8")

def make_regressor(name, seed):
    if name == "polynomial_ridge":
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
                             StandardScaler(), Ridge(alpha=1e-6))
    if name == "gaussian_process":
        kernel = ConstantKernel(1.0, (1e-3, 1e4)) * RBF(np.ones(len(FEATURES)), (1e-2, 1e3))
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, alpha=1e-8,
                             normalize_y=True, n_restarts_optimizer=1, random_state=seed))
    raise ValueError(name)

def scalar_fit(name, x, y, seed):
    if name == "physics_scaling":
        q = x[:, 0] / (x[:, 1] * x[:, 2])
        return dict(kind=name, coefficient=float(q @ y / (q @ q)))
    model = make_regressor(name, seed)
    model.fit(x, y)
    return dict(kind=name, estimator=model)

def scalar_predict(model, x):
    if model["kind"] == "physics_scaling":
        return model["coefficient"] * x[:, 0] / (x[:, 1] * x[:, 2])
    return model["estimator"].predict(x)

def metrics(actual, predicted):
    diff = np.asarray(predicted) - np.asarray(actual)
    percent = 100 * np.abs(diff) / np.maximum(np.abs(actual), 1e-12)
    ss = float(np.sum((actual - np.mean(actual)) ** 2))
    return dict(MAE_mm=float(np.mean(np.abs(diff))), RMSE_mm=float(np.sqrt(np.mean(diff**2))),
                MAPE_percent=float(percent.mean()), MaxError_percent=float(percent.max()),
                R2=(float(1 - np.sum(diff**2) / ss) if ss > 1e-20 else None))

def fit_pod(y, max_modes=20, energy=0.9999):
    """Centered POD via a small sample covariance matrix. Fit on training fields only."""
    mean = y.mean(axis=0)
    a = y - mean
    eigvals, eigvecs = np.linalg.eigh(a @ a.T)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = np.maximum(eigvals[order], 0), eigvecs[:, order]
    total = float(np.sum(a * a))
    if total < 1e-24:
        return dict(mean=mean, basis=np.zeros((0, y.shape[1])), energy=1.0)
    usable = eigvals > max(total * 1e-12, 1e-24)
    eigvals, eigvecs = eigvals[usable], eigvecs[:, usable]
    k = min(max_modes, len(eigvals), int(np.searchsorted(np.cumsum(eigvals) / total, energy) + 1))
    basis = eigvecs[:, :k].T @ a / np.sqrt(eigvals[:k])[:, None]
    return dict(mean=mean, basis=basis, energy=float(eigvals[:k].sum() / total))

def field_fit(name, x, y, seed):
    if name == "physics_field":
        q = x[:, 0] / (x[:, 1] * x[:, 2])
        return dict(kind=name, pattern=(q @ y) / (q @ q))
    pod = fit_pod(y)
    estimator = None
    if len(pod["basis"]):
        coeff = (y - pod["mean"]) @ pod["basis"].T
        estimator = make_regressor("gaussian_process" if name == "pod_gaussian_process" else "polynomial_ridge", seed)
        estimator.fit(x, coeff)
    return dict(kind=name, pod=pod, estimator=estimator)

def field_predict(model, x):
    if model["kind"] == "physics_field":
        return (x[:, 0] / (x[:, 1] * x[:, 2]))[:, None] * model["pattern"][None, :]
    pod = model["pod"]
    if model["estimator"] is None:
        return np.tile(pod["mean"], (len(x), 1))
    coefficients = np.asarray(model["estimator"].predict(x)).reshape(len(x), -1)
    return coefficients @ pod["basis"] + pod["mean"]

def field_metrics(y, predicted):
    rel = 100 * np.linalg.norm(predicted - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-12)
    n = y.shape[1] // 2
    true_mag, pred_mag = np.hypot(y[:, :n], y[:, n:]), np.hypot(predicted[:, :n], predicted[:, n:])
    peaks = 100 * np.abs(pred_mag.max(axis=1) - true_mag.max(axis=1)) / np.maximum(true_mag.max(axis=1), 1e-12)
    return dict(material_component_RMSE_mm=float(np.sqrt(np.mean((predicted - y)**2))),
                mean_field_L2_percent=float(rel.mean()), worst_field_L2_percent=float(rel.max()),
                mean_grid_peak_error_percent=float(peaks.mean()), worst_grid_peak_error_percent=float(peaks.max()))

def parity_plot(actual, predicted, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(actual, predicted)
    lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    axes[0].plot([lo, hi], [lo, hi], "k--", linewidth=1)
    axes[0].set(xlabel="FEA peak displacement (mm)", ylabel="Predicted peak displacement (mm)")
    axes[1].scatter(actual, 100 * (predicted - actual) / np.maximum(np.abs(actual), 1e-12))
    axes[1].axhline(0, color="k", linestyle="--", linewidth=1)
    axes[1].set(xlabel="FEA peak displacement (mm)", ylabel="Signed error (%)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def field_grid(vector, mask):
    grids = np.zeros((4, *mask.shape), dtype=np.float64)
    grids[:2, mask] = vector.reshape(2, -1)
    grids[2] = np.hypot(grids[0], grids[1])
    grids[3] = mask
    return grids

def field_plot(truth, predicted, mask, extent, path, title):
    fig, axes = plt.subplots(1, 3 if truth is not None else 1,
                             figsize=(13, 4) if truth is not None else (8, 4), squeeze=False)
    fields = [predicted] if truth is None else [truth, predicted, np.abs(predicted - truth)]
    labels = ["Predicted displacement (mm)"] if truth is None else ["FEA grid displacement (mm)", "Predicted displacement (mm)", "Absolute error (mm)"]
    vmax = max(np.max(predicted[mask]), np.max(truth[mask]) if truth is not None else 0, 1e-12)
    for i, (ax, values, label) in enumerate(zip(axes.flat, fields, labels)):
        vmax_i = vmax if i < 2 else max(float(values[mask].max()), 1e-12)
        im = ax.imshow(np.ma.array(values, mask=~mask), origin="lower", extent=extent,
                       aspect="equal", cmap="turbo" if i < 2 else "magma", vmin=0, vmax=vmax_i)
        ax.set_title(label + f"\nPeak {values[mask].max():.6g}")
        ax.set_xlabel("X (mm)" if extent else "Grid column")
        ax.set_ylabel("Y (mm)" if extent else "Grid row")
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def train_models(data, field_ids, fields, mask, extent, out, args):
    data = data.copy()
    data["split"] = partition(data, args.split_by, args.seed)
    data.to_csv(out / "dataset_manifest.csv", index=False)
    x, y = data[FEATURES].to_numpy(float), data.Umax_mm.to_numpy(float)
    split = data.split.to_numpy()
    tr, va, te = split == "train", split == "validation", split == "test"
    dev = tr | va
    print("\nSplit:", {s: int(sum(split == s)) for s in ["train", "validation", "test"]})
    names = ["physics_scaling", "polynomial_ridge", "gaussian_process"]
    val_models, val_rows = {}, []
    for name in names:
        print("Training scalar:", name, flush=True)
        model = scalar_fit(name, x[tr], y[tr], args.seed)
        val_models[name] = model
        val_rows.append(dict(model=name, **metrics(y[va], scalar_predict(model, x[va]))))
    chosen = min((r for r in val_rows if r["model"] != "physics_scaling"), key=lambda r: r["RMSE_mm"])["model"]
    pd.DataFrame(val_rows).to_csv(out / "scalar_validation_metrics.csv", index=False)
    test_rows, predictions, eval_models, final_models = [], [], {}, {}
    for name in names:
        # Validation chooses the ML algorithm; test data are evaluated only after that choice.
        model = scalar_fit(name, x[dev], y[dev], args.seed)
        p = scalar_predict(model, x[te])
        eval_models[name] = model
        test_rows.append(dict(model=name, selected_ml=(name == chosen), **metrics(y[te], p)))
        for idx, pred in zip(np.flatnonzero(te), p):
            predictions.append(dict(Run_ID=int(data.iloc[idx].Run_ID), Force_N=x[idx, 0], E_GPa=x[idx, 1], Thickness_mm=x[idx, 2],
                                    model=name, actual_Umax_mm=y[idx], predicted_Umax_mm=float(pred)))
        parity_plot(y[te], p, out / f"test_parity_{name}.png", f"Held-out {args.split_by} levels — {name}")
        final_models[name] = scalar_fit(name, x, y, args.seed)
    pd.DataFrame(test_rows).to_csv(out / "scalar_test_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "scalar_test_predictions.csv", index=False)
    print("\nScalar test comparison:\n", pd.DataFrame(test_rows).to_string(index=False))

    field_eval, field_final = {}, {}
    field_choice = None
    if fields is not None and not args.no_fields:
        fdata = data.set_index("Run_ID").loc[field_ids]
        fx, fs = fdata[FEATURES].to_numpy(float), fdata.split.to_numpy()
        ft, fv, ftest = fs == "train", fs == "validation", fs == "test"
        if min(sum(ft), sum(fv), sum(ftest)) < 2:
            print("Field training skipped: need at least two array cases in each split.")
        else:
            fdev = ft | fv
            val_scores, test_scores = [], []
            for name in ["physics_field", "pod_ridge", "pod_gaussian_process"]:
                print("Training displacement fields:", name, flush=True)
                m = field_fit(name, fx[ft], fields[ft], args.seed)
                val_scores.append(dict(model=name, **field_metrics(fields[fv], field_predict(m, fx[fv]))))
            # Select the learned field method on validation only, before testing.
            field_choice = min((r for r in val_scores if r["model"] != "physics_field"),
                               key=lambda r: r["mean_field_L2_percent"])["model"]
            for name in ["physics_field", "pod_ridge", "pod_gaussian_process"]:
                m = field_fit(name, fx[fdev], fields[fdev], args.seed)
                field_eval[name] = m
                predicted = field_predict(m, fx[ftest])
                test_scores.append(dict(model=name, **field_metrics(fields[ftest], predicted)))
                per_case = []
                for j, idx in enumerate(np.flatnonzero(ftest)):
                    per_case.append(dict(Run_ID=int(field_ids[idx]), model=name,
                                         **field_metrics(fields[idx:idx+1], predicted[j:j+1])))
                    if j < 3:
                        true_grid = field_grid(fields[idx], mask)
                        pred_grid = field_grid(predicted[j], mask)
                        field_plot(true_grid[2], pred_grid[2], mask, extent,
                                   out / f"test_field_{name}_Run_{field_ids[idx]:03d}.png",
                                   f"Run {field_ids[idx]:03d}, F={fx[idx, 0]:g} N, E={fx[idx, 1]:g} GPa, t={fx[idx, 2]:g} mm")
                pd.DataFrame(per_case).to_csv(out / f"field_test_cases_{name}.csv", index=False)
                field_final[name] = field_fit(name, fx, fields, args.seed)
            pd.DataFrame(val_scores).to_csv(out / "field_validation_metrics.csv", index=False)
            pd.DataFrame(test_scores).to_csv(out / "field_test_metrics.csv", index=False)
            print("\nField test comparison:\n", pd.DataFrame(test_scores).to_string(index=False))
    ranges = dict(F_min=float(x[:, 0].min()), F_max=float(x[:, 0].max()),
                  E_min=float(x[:, 1].min()), E_max=float(x[:, 1].max()),
                  t_min=float(x[:, 2].min()), t_max=float(x[:, 2].max()))
    ftrain = data[data.Run_ID.isin(field_ids)] if fields is not None else data.iloc[:0]
    field_points = ftrain[FEATURES].to_numpy(float) if not ftrain.empty else None
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, joblib=joblib.__version__)
    common = dict(version=VERSION, selected_scalar_ml=chosen, selected_field_ml=field_choice,
                  mask=mask, extent_mm=extent, training_ranges=ranges, training_points=x,
                  field_training_points=field_points, feature_names=FEATURES, units=dict(F="N", E="GPa", t="mm", U="mm"), versions=versions)
    eval_bundle = dict(common, scalar_models=eval_models, field_models=field_eval,
                       fit_scope="train_plus_validation_only", training_run_ids=data.loc[dev, "Run_ID"].tolist(),
                       test_run_ids=data.loc[te, "Run_ID"].tolist())
    eval_bundle["training_points"] = x[dev]
    if field_eval:
        eval_bundle["field_training_points"] = fx[fdev]
    final_bundle = dict(common, scalar_models=final_models, field_models=field_final,
                        fit_scope="all_usable_cases_for_future_predictions", training_run_ids=data.Run_ID.tolist())
    joblib.dump(eval_bundle, out / "evaluation_model.joblib", compress=3)
    joblib.dump(final_bundle, out / "displacement_model.joblib", compress=3)
    write_json(out / "training_summary.json", dict(selected_scalar_ml=chosen, selected_field_ml=field_choice,
               split_by=args.split_by, seed=args.seed, versions=versions, training_ranges=ranges,
               train_runs=data.loc[tr, "Run_ID"].tolist(), validation_runs=data.loc[va, "Run_ID"].tolist(),
               test_runs=data.loc[te, "Run_ID"].tolist(),
               final_model_note="Refit on all usable data AFTER testing. Do not evaluate it on those same cases as unseen data.",
               field_note="POD with Ridge or GP predicts UX and UY; magnitude is derived. Field method selected on validation only. Stress is not predicted.",
               scalar_target_sources=data.target_source.value_counts().to_dict()))
    return final_bundle

def outside_domain(points, point):
    if points is None or len(points) < 3:
        return True
    points = np.unique(np.asarray(points), axis=0)
    scale = np.ptp(points, axis=0)
    for j in np.flatnonzero(scale == 0):
        if not np.isclose(point[j], points[0, j]):
            return True
    active = scale > 0
    if active.sum() == 0:
        return not np.allclose(point, points[0])
    if active.sum() == 1:
        j = np.flatnonzero(active)[0]
        return bool(point[j] < points[:, j].min() or point[j] > points[:, j].max())
    q = (points - points.min(axis=0)) / scale
    p = (np.asarray(point) - points.min(axis=0)) / scale
    try:
        return bool(Delaunay(q).find_simplex(p, tol=1e-9) < 0)
    except Exception:
        return True
