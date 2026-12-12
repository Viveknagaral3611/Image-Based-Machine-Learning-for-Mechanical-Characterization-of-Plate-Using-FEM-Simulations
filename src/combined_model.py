"""Train the original regression/POD algorithms on old + expanded datasets.
Run: python combined_model.py
Inputs are always total tensile force (N), E (GPa), uniform thickness (mm).
"""
import argparse
from datetime import datetime
from pathlib import Path
import warnings
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import model_engine as engine


"""Metadata and case-file readers embedded into the complete model program."""
import csv
import io
import re


def metadata_tables(path):
    path = Path(path)
    if path.suffix.lower() in {'.xlsx', '.xlsm'}:
        return pd.read_excel(path, sheet_name=None)
    if path.suffix.lower() not in {'.csv', '.txt', '.tsv'}:
        raise ValueError(f'Use a CSV or XLSX metadata file: {path}')
    # Workbench logs contain comments, repeated updates and DP 0 entries.
    text = path.read_text(encoding='utf-8-sig')
    text = '\n'.join(line for line in text.splitlines()
                     if line.strip() and not line.lstrip().startswith('#'))
    if not text.strip():
        raise ValueError(f'No metadata table found in {path}')
    first = text.splitlines()[0]
    try:
        delimiter = csv.Sniffer().sniff(first, delimiters=',;\t').delimiter
    except csv.Error:
        delimiter = ','
    try:
        table = pd.read_csv(io.StringIO(text), sep=delimiter)
    except pd.errors.ParserError as exc:
        raise ValueError(f'Cannot read the metadata table in {path}: {exc}') from exc
    return {'CSV': table}


def metadata_records(path, original=False, documented_order=False):
    tables = metadata_tables(path) if path else {}
    rows = {}
    seen_columns = []

    def number(value, field, run):
        if value is None or pd.isna(value) or str(value).strip() == '':
            return None
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Run {run}: {field} must be numeric, found {value!r}') from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'Run {run}: {field} must be finite and positive.')
        return value

    for sheet, tab in tables.items():
        tab = tab.copy()
        tab.columns = [str(c).strip().lstrip('\ufeff') for c in tab.columns]
        seen_columns.extend(map(str, tab.columns))
        run_aliases = {'run', 'runnumber', 'runid', 'runname', 'name'}
        run_cols = [c for c in tab.columns if engine.norm(c) in run_aliases]
        if not run_cols:
            continue
        cols = {
            'E_GPa': engine.find_column(tab.columns, ['E_GPa', 'E (GPa)', "Young's Modulus", "Young's Modulus (GPa)", 'P14']),
            'Force_N': engine.find_column(tab.columns, ['Force_N', 'Force (N)', 'Force', 'F_N', 'P13']),
            'Thickness_mm': engine.find_column(tab.columns, ['Thickness_mm', 'Thickness (mm)', 'Thickness', 't_mm', 'P15']),
            'Log_Umax_mm': engine.find_column(tab.columns, ['ANSYS_Umax_mm', 'Umax_mm', 'Total Deformation', 'P4']),
        }
        array_col = engine.find_column(tab.columns, ['ArrayFile', 'Array_File'])
        source_col = engine.find_column(tab.columns, ['Label_source'])
        for _, row in tab.iterrows():
            identifiers = [engine.run_id(row[c]) for c in run_cols]
            identifiers = [i for i in identifiers if i is not None]
            if not identifiers:
                continue  # Units, comments, and Workbench DP 0 are not training cases.
            if len(set(identifiers)) != 1:
                raise ValueError(f'Conflicting run numbers in {path}, sheet {sheet}: {identifiers}')
            rid = identifiers[0]
            if rid <= 0:
                raise ValueError(f'Invalid run number {rid} in {path}')
            r = {key: number(row[col], key, rid) if col is not None else None
                 for key, col in cols.items()}
            # Encoded E/F/t are actual labels, not an assumed DOE ordering.
            for col in run_cols:
                label = str(row[col])
                for key, letter in [('E_GPa', 'E'), ('Force_N', 'F'), ('Thickness_mm', 'T')]:
                    match = re.search(r'(?:^|_)' + letter + r'(\d+(?:[p.]\d+)?)', label, re.I)
                    if match:
                        encoded = number(match[1].replace('p', '.').replace('P', '.'), key, rid)
                        if r[key] is not None and not np.isclose(r[key], encoded, rtol=1e-7, atol=1e-9):
                            raise ValueError(f'Run {rid}: {key} conflicts with its encoded run name.')
                        r[key] = encoded
            if original and r['Thickness_mm'] is None:
                r['Thickness_mm'] = 2.5
            if original and not np.isclose(r['Thickness_mm'], 2.5):
                raise ValueError(f'Original run {rid}: expected the documented 2.5 mm thickness.')
            a = row[array_col] if array_col is not None else None
            r['ArrayFile'] = str(a).strip() if a is not None and pd.notna(a) and str(a).strip() else f'Run_{rid:03d}_ML.npy'
            s = row[source_col] if source_col is not None else None
            r['label_source'] = str(s) if s is not None and pd.notna(s) else 'metadata'
            if rid in rows:
                # Identical repeated Workbench updates are safe to collapse.
                # Conflicting results require review instead of taking the last row.
                old = rows[rid]
                for key in cols:
                    if old[key] is not None and r[key] is not None and not np.isclose(old[key], r[key], rtol=1e-7, atol=1e-10):
                        raise ValueError(f'Conflicting repeated metadata for run {rid}: {key}.')
                    if old[key] is None:
                        old[key] = r[key]
                if old['ArrayFile'] != r['ArrayFile']:
                    raise ValueError(f'Conflicting array filenames for run {rid}.')
            else:
                rows[rid] = r

    if path and not rows:
        raise ValueError(f'No run labels recognized in {path}. Columns: {sorted(set(seen_columns))}. '
                         'Prefer dataset_metadata.csv for the expanded dataset.')
    if original and documented_order:
        levels = [68.1, 69.9, 71.7, 73.5, 75.3]
        if set(rows) - set(range(1, 51)):
            raise ValueError('Original metadata contains runs outside 1–50; check the selected file.')
        for rid in range(1, 51):
            expected = dict(E_GPa=levels[(rid - 1) // 10],
                            Force_N=1100 * ((rid - 1) % 10 + 1), Thickness_mm=2.5)
            r = rows.setdefault(rid, dict(E_GPa=None, Force_N=None, Thickness_mm=None,
                Log_Umax_mm=None, ArrayFile=f'Run_{rid:03d}_ML.npy', label_source='metadata'))
            filled = []
            for key, value in expected.items():
                if r[key] is None:
                    r[key] = value
                    filled.append(key)
                elif not np.isclose(r[key], value, rtol=1e-7, atol=1e-9):
                    raise ValueError(f'Original run {rid}: {key} contradicts the documented DOE. Recovery stopped.')
            if filled:
                r['label_source'] = 'confirmed_original_DOE_inputs_only:' + ','.join(filled)
    for rid, r in rows.items():
        missing = [key for key in engine.FEATURES if r[key] is None]
        if missing:
            raise ValueError(f'Run {rid}: missing actual input values {missing}. Check its metadata.')
    return rows


def index_files(root, suffix):
    """Scope scans to case folders, so a project can also contain results/expanded data."""
    root = Path(root)
    if suffix == '.npy':
        containers = [root / 'processed_fields' / 'arrays', root / 'arrays', root / 'processed_fields', root]
    else:
        containers = [root / 'raw_fields', root]
    result = {}
    for container in containers:
        if not container.is_dir():
            continue
        candidates = container.glob('*' + suffix) if container == root else container.rglob('*' + suffix)
        for path in sorted(candidates):
            if any(part.startswith(('Combined_results_', 'ML_results_', 'Colab_run_', 'training_', 'validation_', 'prediction_')) for part in path.relative_to(root).parts):
                continue
            rid = engine.run_id(path.stem)
            if rid is None:
                continue
            if rid in result:
                raise ValueError(f'Duplicate run {rid} {suffix} files: {result[rid]} and {path}. Select one dataset copy.')
            result[rid] = path
        if result:
            return result
    return result



def normalized_groups(q,tolerance=.02):
    if not 0<=tolerance<1:raise ValueError('Load-group tolerance must be between 0 and 1.')
    groups=np.zeros(len(q),dtype=int);lower=None;label=-1
    for idx in np.argsort(q):
        if lower is None or q[idx]>lower*(1+tolerance):label+=1;lower=q[idx]
        groups[idx]=label
    return groups


def assemble(old,new,old_log,new_log,recover,out,tolerance):
    rows=[];snapshots=[];audit=[];mask_ref=None;extent=None;seen={}
    for source,root,log in [('Original50',old,old_log),('Expanded125',new,new_log)]:
        original=source=='Original50'
        labels=metadata_records(log,original,recover if original else False)
        arrays=index_files(root,'.npy');raw=index_files(root,'.csv')
        if not arrays:raise ValueError(f'No Run_*.npy arrays found in {root}.')
        expected=50 if original else 125
        missing=sorted(set(range(1,expected+1))-set(arrays))
        if missing:print(f'WARNING: {source} missing expected array run numbers: {missing}')
        for rid,path in sorted(arrays.items()):
            case=f'{source}_Run_{rid:03d}'
            if rid == min(arrays) or rid % 25 == 0:
                print(f'Validating {case} ({len(arrays)} arrays in this dataset)', flush=True)
            if rid not in labels:
                audit.append(dict(Case_ID=case,status='excluded_missing_labels',reason='No verified F/E/t labels'))
                continue
            r=labels[rid]
            if path.name!=r['ArrayFile']:
                raise ValueError(f'{case}: metadata array filename {r["ArrayFile"]} does not match {path.name}.')
            a,mask=engine.load_array(path)
            if a.shape!=(4,128,256):raise ValueError(f'{case}: expected (4,128,256), got {a.shape}.')
            if mask_ref is not None and not np.array_equal(mask,mask_ref):raise ValueError(f'{case}: incompatible material mask.')
            if mask_ref is None:mask_ref=mask.copy()
            xg,yg=np.meshgrid(np.linspace(-50,50,256),np.linspace(-25,25,128))
            if not np.array_equal(mask,np.hypot(xg,yg)>=10):raise ValueError(f'{case}: mask differs from documented plate geometry.')
            raw_peak=None
            # Raw files provide provenance. Read the first available mesh in each
            # dataset, and missing scalar targets. NPY files supply training fields.
            if rid in raw and (r['Log_Umax_mm'] is None or not any(v['source']==source for v in rows)):
                nodal,_,_=engine.read_raw(raw[rid],'auto')
                bounds=[nodal[:,1].min(),nodal[:,1].max(),nodal[:,2].min(),nodal[:,2].max()]
                if not np.allclose(bounds,[-50,50,-25,25],rtol=0,atol=1e-5):raise ValueError(f'{case}: incompatible coordinate bounds.')
                raw_peak=float(nodal[:,5].max());extent=list(map(float,bounds))
            peak=r['Log_Umax_mm'];target_source='ANSYS_metadata'
            if peak is None:
                peak=raw_peak if raw_peak is not None else float(a[2,mask].max())
                target_source='raw_nodal_max' if raw_peak is not None else 'processed_grid_max'
            if peak<=0:raise ValueError(f'{case}: nonpositive displacement.')
            grid_pct=100*abs(float(a[2,mask].max())-peak)/peak
            if grid_pct>1:raise ValueError(f'{case}: array/log peak disagreement {grid_pct:.4g}%; check units and mapping.')
            key=tuple(round(float(r[c]),7) for c in engine.FEATURES)
            if key in seen:
                previous,previous_array=seen[key]
                delta=np.linalg.norm(a[:2,mask].ravel()-previous_array)/max(np.linalg.norm(previous_array),1e-12)
                if delta>.001:raise ValueError(f'{case} and {previous}: identical F/E/t but fields differ by >0.1%; investigate.')
                audit.append(dict(Case_ID=case,status='duplicate_inputs_removed',reason=f'Same F/E/t as {previous}'))
                continue
            vector=a[:2,mask].reshape(-1)
            seen[key]=(case,vector.copy())
            entry=dict(Run_ID=len(rows)+1,Case_ID=case,source=source,Original_Run=rid,
                Force_N=r['Force_N'],E_GPa=r['E_GPa'],Thickness_mm=r['Thickness_mm'],Umax_mm=peak,
                target_source=target_source,label_source=r['label_source'],array_file=str(path),
                raw_file=str(raw.get(rid,'')),grid_vs_target_percent=grid_pct)
            rows.append(entry);snapshots.append(vector)
            audit.append(dict(Case_ID=case,status='usable',reason=target_source))
    pd.DataFrame(audit).to_csv(out/'merge_audit.csv',index=False)
    if len(rows)<12:raise ValueError('Too few usable cases. Inspect merge_audit.csv.')
    df=pd.DataFrame(rows)
    df['F_over_t']=df.Force_N/df.Thickness_mm
    df['NormalizedLoadGroup']=normalized_groups(df.F_over_t.to_numpy(),tolerance)
    df.to_csv(out/'combined_metadata.csv',index=False)
    df.groupby('NormalizedLoadGroup').agg(cases=('Run_ID','size'),q_min=('F_over_t','min'),q_max=('F_over_t','max')).to_csv(out/'normalized_load_groups.csv')
    print('\nUsable cases:',df.source.value_counts().to_dict(),'Total:',len(df))
    return df,np.vstack(snapshots),mask_ref,extent


def select_log(root,original):
    if not original and (root/'dataset_metadata.csv').is_file():return root/'dataset_metadata.csv'
    files=[p for p in root.glob('*.xlsx') if not p.name.startswith('~$')]
    if len(files)==1:return files[0]
    return engine.pick_path('Select ORIGINAL metadata CSV/XLSX (cancel only if confirming original DOE order)' if original else 'Select EXPANDED dataset_metadata.csv')


def predict(bundle,out,f,e,t):
    if bundle.get('version')!=engine.VERSION:raise ValueError('Select a model created by this combined package.')
    x=np.array([[f,e,t]],float)
    if not np.isfinite(x).all() or np.any(x<=0):raise ValueError('F, E and thickness must be finite and positive.')
    out.mkdir(parents=True,exist_ok=False)
    print('Selected peak ML:',bundle['selected_scalar_ml'],'; selected field ML:',bundle['selected_field_ml'])
    print('Extrapolation check:', 'OUTSIDE scalar training domain' if engine.outside_domain(bundle['training_points'],x[0]) else 'inside scalar training domain')
    records=[]
    for name,m in bundle['scalar_models'].items():
        value=float(engine.scalar_predict(m,x)[0]);print(name,'peak:',value,'mm')
        if value<0:print('WARNING: negative predicted peak is physically invalid; inspect this model.')
        records.append(dict(model=name,selected_ml=(name==bundle['selected_scalar_ml']),Force_N=f,E_GPa=e,Thickness_mm=t,predicted_Umax_mm=value))
    pd.DataFrame(records).to_csv(out/'peak_predictions.csv',index=False)
    if bundle['field_models'] and engine.outside_domain(bundle['field_training_points'],x[0]):print('WARNING: outside field training domain.')
    for name,m in bundle['field_models'].items():
        a=engine.field_grid(engine.field_predict(m,x)[0],bundle['mask'])
        np.save(out/f'{name}_prediction.npy',a.astype(np.float32))
        engine.field_plot(None,a[2],bundle['mask'],bundle['extent_mm'],out/f'{name}_prediction.png',
                          f'F={f:g} N, E={e:g} GPa, t={t:g} mm')
    engine.write_json(out/'prediction_summary.json',dict(Force_N=f,E_GPa=e,Thickness_mm=t,
        selected_scalar_ml=bundle['selected_scalar_ml'],selected_field_ml=bundle['selected_field_ml'],
        scalar_extrapolation=engine.outside_domain(bundle['training_points'],x[0]),
        field_extrapolation=engine.outside_domain(bundle['field_training_points'],x[0]) if bundle['field_models'] else None))
    print('Predictions saved:',out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['train','validate','predict'])
    ap.add_argument('--old');ap.add_argument('--new');ap.add_argument('--old-log');ap.add_argument('--new-log')
    ap.add_argument('--output');ap.add_argument('--model')
    ap.add_argument('--force',type=float);ap.add_argument('--modulus',type=float);ap.add_argument('--thickness',type=float)
    ap.add_argument('--recover-original-doe',action='store_true')
    ap.add_argument('--confirm-compatible',action='store_true')
    ap.add_argument('--non-interactive',action='store_true')
    ap.add_argument('--split-by',choices=['normalized_load','modulus','thickness'],default='normalized_load')
    ap.add_argument('--load-group-tolerance',type=float,default=.02)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--no-fields',action='store_true')
    args=ap.parse_args()
    if args.mode is None:
        if args.non_interactive:ap.error('--mode required')
        print('1. Validate and train both datasets\n2. Predict from a saved combined model\n3. Validate/merge only')
        args.mode={'1':'train','2':'predict','3':'validate'}.get(input('Choose [1]: ').strip() or '1')
        if args.mode is None:ap.error('Choose 1, 2 or 3.')
    if args.mode=='predict':
        path=Path(args.model) if args.model else engine.pick_path('Select saved combined displacement_model.joblib')
        if path is None:raise ValueError('No model selected.')
        vals=[]
        for name,label in [('force','Force F (N)'),('modulus','Young modulus E (GPa)'),('thickness','Thickness t (mm)')]:
            value=getattr(args,name)
            if value is None:
                if args.non_interactive:ap.error('Prediction needs --force --modulus --thickness')
                value=float(input(label+': '))
            vals.append(value)
        out=Path(args.output) if args.output else path.parent/('prediction_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        predict(joblib.load(path),out,*vals);return
    roots=[]
    for name,title in [('old','Select ORIGINAL 50-case dataset folder'),('new','Select EXPANDED 125-case dataset folder')]:
        value=getattr(args,name)
        if not value and args.non_interactive:ap.error('--old and --new are required')
        root=Path(value).resolve() if value else engine.pick_path(title,directory=True)
        if root is None or not root.is_dir():raise ValueError('Valid dataset folders are required.')
        roots.append(root)
    old,new=roots
    if old==new:raise ValueError('Select different original and expanded dataset folders.')
    if not args.confirm_compatible:
        if args.non_interactive:ap.error('--confirm-compatible required after reviewing README assumptions')
        print('\nConfirm same 100x50 mm geometry, R10 hole, supports, force convention, Poisson ratio,\nsmall-deformation linear elasticity, mm displacement units, array orientation and grid convention.\nOriginal uniform thickness must be 2.5 mm. This confirmation is not a substitute for FEA checks.')
        if input('Type yes if verified: ').strip().lower()!='yes':raise ValueError('Compatibility not confirmed.')
    old_log=Path(args.old_log) if args.old_log else (select_log(old,True) if not args.non_interactive else None)
    new_log=Path(args.new_log) if args.new_log else new/'dataset_metadata.csv'
    if not new_log.is_file():raise ValueError('Expanded metadata file not found; specify --new-log.')
    recover=args.recover_original_doe
    if not recover and not args.non_interactive:
        print('\nOptional missing ORIGINAL inputs recovery only: runs 1-10 E68.1, 11-20 E69.9,\n21-30 E71.7, 31-40 E73.5, 41-50 E75.3 GPa, each with F1100..11000 in steps of1100 N.')
        recover=input('Is this EXACTLY the original order? Type yes to confirm, otherwise Enter: ').strip().lower()=='yes'
    out=Path(args.output).resolve() if args.output else old.parent/('Combined_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    with warnings.catch_warnings(record=True) as captured,threadpool_limits(limits=2):
        warnings.simplefilter('always')
        df,fields,mask,extent=assemble(old,new,old_log,new_log,recover,out,args.load_group_tolerance)
        if args.mode=='train':
            engine.train_models(df,df.Run_ID.to_numpy(),fields,mask,extent,out,args)
        (out/'numerical_warnings.txt').write_text('\n'.join(sorted({str(w.message) for w in captured})) or 'No numerical warnings.',encoding='utf-8')
    engine.write_json(out/'combined_run_settings.json',dict(features=engine.FEATURES,old_root=str(old),new_root=str(new),
        original_doe_recovery_confirmed=recover,compatibility_confirmed=True,split_by=args.split_by,
        load_group_tolerance=args.load_group_tolerance,expected_cases=175,usable_cases=len(df),
        note='Reports assess one combined grouped holdout. This is not an independent comparison with the old trained model.'))
    print('\nFinished. Results:',out)
    if args.mode=='train':print('For a prediction: rerun this script and choose option 2.')


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,EOFError,KeyError,TypeError) as exc:
        raise SystemExit('ERROR: '+str(exc))
