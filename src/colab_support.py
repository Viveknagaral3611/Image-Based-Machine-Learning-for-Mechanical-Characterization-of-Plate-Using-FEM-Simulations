"""Colab orchestration: explicit state, metadata snapshots, visible process failures."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import subprocess
import sys
import numpy as np
import pandas as pd
import combined_model as combined
import model_engine as engine

RELEASE = '3.0-colab-fixed'


def signature(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _find_log(root, explicit, original, recover):
    if explicit.strip():
        path = Path(explicit.strip()).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Metadata file not found: {path}. Edit Step 3.')
        return path
    names = (['dataset_metadata.csv', 'DesignPointsLog_Initial_50_Datasets.xlsx'] if original else
             ['dataset_metadata.csv', 'DesignPointLog_expanded_dataset_125.csv'])
    for name in names:
        if (root / name).is_file():
            return root / name
    if original:
        files = [p for p in root.glob('*.xlsx') if not p.name.startswith('~$')]
        if len(files) == 1:
            return files[0]
        if len(files) > 1:
            raise ValueError('Several original Excel logs found. Set ORIGINAL_METADATA_FILE in Step 3.')
        if recover:
            return None
    raise FileNotFoundError(f'No {"original" if original else "expanded"} metadata found in {root}. '
                            'Set its full metadata path in Step 3.')


def preflight(settings, code_dir, embedded_sources, hashes):
    if not settings['confirm_compatible']:
        raise ValueError('Review the geometry/units assumptions in Step 3 and confirm dataset compatibility.')
    old = Path(settings['original_folder']).expanduser().resolve()
    new = Path(settings['expanded_folder']).expanduser().resolve()
    results = Path(settings['results_parent']).expanduser().resolve()
    for name, path in [('Original', old), ('Expanded', new)]:
        if not path.is_dir():
            raise FileNotFoundError(f'{name} dataset folder not found: {path}. Edit Step 3.')
    if old == new:
        raise ValueError('Select different original and expanded dataset folders.')
    if settings['split_by'] not in {'normalized_load', 'modulus', 'thickness'}:
        raise ValueError('Invalid split strategy.')
    if not 0 <= settings['load_group_tolerance'] < 1:
        raise ValueError('Load-group tolerance must be between 0 and 1.')
    prepared, checks = [], []
    all_paths = set()
    for label, root, explicit, original, count in [
        ('Original50', old, settings['original_metadata_file'], True, 50),
        ('Expanded125', new, settings['expanded_metadata_file'], False, 125),
    ]:
        arrays = combined.index_files(root, '.npy')
        overlap = all_paths.intersection(p.resolve() for p in arrays.values())
        if overlap:
            raise ValueError('The two dataset selections contain the same arrays. Check Step 3 folders.')
        all_paths.update(p.resolve() for p in arrays.values())
        wanted = set(range(1, count + 1))
        if set(arrays) != wanted:
            raise ValueError(f'{label}: expected runs 1–{count}. Missing arrays: '
                             f'{sorted(wanted - set(arrays))}; unexpected: {sorted(set(arrays) - wanted)}. '
                             'Select the dataset root containing processed_fields/arrays.')
        # Keep outputs outside the array/raw folders even when results live in the project root.
        for array in arrays.values():
            if results == array.parent or array.parent in results.parents:
                raise ValueError('RESULTS_PARENT must be outside the folder containing case arrays.')
        log = _find_log(root, explicit, original, settings['recover_original_doe'])
        labels = combined.metadata_records(log, original=original,
                    documented_order=bool(original and settings['recover_original_doe']))
        missing = sorted(set(arrays) - set(labels))
        if missing:
            raise ValueError(f'{label}: metadata missing runs {missing}. Selected metadata: {log}')
        for rid, array in arrays.items():
            if labels[rid]['ArrayFile'] != array.name:
                raise ValueError(f'{label} run {rid}: metadata names {labels[rid]["ArrayFile"]}, '
                                 f'but the array is {array.name}. Check the mapping.')
        recovered = sum(r['label_source'].startswith('confirmed_original_DOE') for r in labels.values())
        checks.append(dict(dataset=label, expected_arrays=count, found_arrays=len(arrays),
            labeled_arrays=len(set(arrays) & set(labels)), recovered_input_rows=recovered,
            missing_label_runs='[]', metadata_file=str(log) if log else 'confirmed original DOE'))
        prepared.append((label, root, log, labels))
    run_root = results / ('Colab_run_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC'))
    run_root.mkdir(parents=True, exist_ok=False)
    archive = run_root / 'code_used'
    archive.mkdir()
    for name, source in embedded_sources.items():
        (archive / name).write_text(source, encoding='utf-8')
    normalized = {}
    for label, root, log, labels in prepared:
        records = [dict(Run=f'Run_{rid:03d}', E_GPa=r['E_GPa'], Force_N=r['Force_N'],
            Thickness_mm=r['Thickness_mm'], ANSYS_Umax_mm=r['Log_Umax_mm'],
            ArrayFile=r['ArrayFile'], Label_source=r['label_source']) for rid, r in sorted(labels.items())]
        path = run_root / f'{label}_metadata_normalized.csv'
        pd.DataFrame(records).to_csv(path, index=False)
        checked = combined.metadata_records(path, original=label == 'Original50')
        if set(checked) != set(labels):
            raise RuntimeError(f'Normalized metadata verification failed for {label}.')
        normalized[label] = str(path)
    report = pd.DataFrame(checks)
    report.to_csv(run_root / 'preflight_report.csv', index=False)
    saved = dict(settings, release=RELEASE, source_hashes=hashes,
                 source_logs={label: str(log) if log else None for label, _, log, _ in prepared},
                 normalized_logs=normalized)
    engine.write_json(run_root / 'colab_settings.json', saved)
    import joblib, scipy, sklearn
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__)
    engine.write_json(run_root / 'runtime_versions.json', versions)
    state = dict(settings=dict(settings), signature=signature(settings), run_root=str(run_root),
                 old=str(old), new=str(new), normalized_logs=normalized)
    engine.write_json(run_root / 'notebook_state.json', state)
    print('Metadata snapshots and code saved with this run.')
    print('Results:', run_root)
    return state, report


def check_state(state, settings):
    if not state:
        raise RuntimeError('Run Step 5 in this session before validation or training.')
    if state['signature'] != signature(settings):
        raise RuntimeError('Step 3 settings changed. Rerun Step 5, then Step 6.')


def dataset_arguments(state):
    s = state['settings']
    return ['--old', state['old'], '--new', state['new'],
        '--old-log', state['normalized_logs']['Original50'],
        '--new-log', state['normalized_logs']['Expanded125'],
        '--confirm-compatible', '--non-interactive', '--split-by', s['split_by'],
        '--load-group-tolerance', str(s['load_group_tolerance']), '--seed', str(s['seed'])]


def run_program(command, code_dir, log_path, output_dir, expected_files):
    log_path, output_dir = Path(log_path), Path(output_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    with log_path.open('w', encoding='utf-8') as log:
        log.write('COMMAND: ' + json.dumps(list(map(str, command))) + '\n')
        log.flush()
        process = subprocess.Popen(list(map(str, command)), cwd=code_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        log.write(f'\nEXIT STATUS: {status}\n')
    if status:
        tail = log_path.read_text(encoding='utf-8', errors='replace')[-12000:]
        raise RuntimeError(f'Program failed (exit {status}). Full log: {log_path}\n{tail}')
    missing = [name for name in expected_files if not (output_dir / name).is_file()]
    if missing:
        tail = log_path.read_text(encoding='utf-8', errors='replace')[-12000:]
        raise RuntimeError(f'Program exited without expected outputs {missing}. '
                           f'Full log: {log_path}. Rerun Step 4 and this step.\n{tail}')
    return output_dir


def validate(state, settings, code_dir):
    check_state(state, settings)
    root = Path(state['run_root'])
    output = root / ('validation_' + datetime.now(timezone.utc).strftime('%H%M%S_%f'))
    run_program([sys.executable, str(Path(code_dir) / 'combined_model.py'), '--mode', 'validate',
                 '--output', str(output), *dataset_arguments(state)], code_dir,
                root / (output.name + '.log'), output,
                ['combined_metadata.csv', 'merge_audit.csv', 'normalized_load_groups.csv', 'combined_run_settings.json'])
    audit = pd.read_csv(output / 'merge_audit.csv')
    if audit.status.astype(str).str.startswith('excluded').any():
        raise ValueError(f'Excluded cases found. Review {output / "merge_audit.csv"} before training.')
    state['validation_dir'] = str(output)
    engine.write_json(root / 'notebook_state.json', state)
    return output


def train(state, settings, code_dir):
    check_state(state, settings)
    if not state.get('validation_dir') or not (Path(state['validation_dir']) / 'combined_metadata.csv').is_file():
        raise RuntimeError('Run Step 6 successfully before training.')
    root = Path(state['run_root'])
    output = root / ('training_' + datetime.now(timezone.utc).strftime('%H%M%S_%f'))
    run_program([sys.executable, str(Path(code_dir) / 'combined_model.py'), '--mode', 'train',
                 '--output', str(output), *dataset_arguments(state)], code_dir,
                root / (output.name + '.log'), output,
                ['training_summary.json', 'displacement_model.joblib', 'evaluation_model.joblib',
                 'scalar_test_metrics.csv', 'field_test_metrics.csv', 'dataset_manifest.csv'])
    state['training_dir'] = str(output)
    state['model_file'] = str(output / 'displacement_model.joblib')
    engine.write_json(root / 'notebook_state.json', state)
    print('Training completed. Deployment model:', state['model_file'])
    return output


def predict(model_file, parent, f, e, t, code_dir):
    model_file = Path(model_file).expanduser()
    if not model_file.is_file():
        raise FileNotFoundError(f'Model not found: {model_file}. Train it or select its saved full path.')
    output = Path(parent) / ('prediction_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC'))
    output.parent.mkdir(parents=True, exist_ok=True)
    run_program([sys.executable, str(Path(code_dir) / 'combined_model.py'), '--mode', 'predict',
        '--model', str(model_file), '--force', str(f), '--modulus', str(e), '--thickness', str(t),
        '--output', str(output), '--non-interactive'], code_dir,
        output.parent / (output.name + '.log'), output, ['peak_predictions.csv', 'prediction_summary.json'])
    return output
