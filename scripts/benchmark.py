"""Étape 3 : benchmark baseline vs variante, mêmes requêtes, même périmètre.

Mesure, pour chaque modèle : latence unitaire (modèle seul, service sans monitoring, service avec
monitoring), débit unitaire et par lots, taille, mémoire pic du processus et accuracy.
Échauffement de 20 appels, puis --n requêtes x --repeats répétitions (ordre alterné)."""
import argparse
import datetime
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import psutil

import _paths  # noqa: F401
from p11 import data, env, model as mdl
from p11.service import PredictionService

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--models', nargs='+', default=['baseline', 'variante'])
p.add_argument('--n', type=int, default=500, help='requêtes chronométrées par répétition (>= 30)')
p.add_argument('--repeats', type=int, default=3)
p.add_argument('--quick', action='store_true', help='benchmark réduit : 100 requêtes x 2 répétitions')
p.add_argument('--models-dir', default=os.path.join(_paths.ROOT, 'models'))
p.add_argument('--data-dir', default=os.path.join(_paths.ROOT, 'data'))
p.add_argument('--out-dir', default=os.path.join(_paths.ROOT, 'results', 'local'))
a = p.parse_args()
if a.quick:
    a.n, a.repeats = 100, 2

proc = psutil.Process()
train, test = data.load(a.data_dir)
_, X_val, _, y_val = data.split(train)
idx = np.random.default_rng(42).choice(len(X_val), a.n, replace=False)
rows = [X_val.iloc[[i]] for i in idx]
reqs = [r.iloc[0].to_dict() for r in rows]
batch = X_val.iloc[:1000]
models = {m: mdl.load(os.path.join(a.models_dir, f'{m}.joblib')) for m in a.models}

configs = {}
for m, model in models.items():
    configs[f'{m} | modèle seul'] = lambda i, model=model: model.predict_proba(rows[i])
    for mon in (False, True):
        svc = PredictionService(model, data.FEATURES, data.CAT, monitoring=mon)
        configs[f"{m} | service {'avec' if mon else 'sans'} monitoring"] = lambda i, s=svc: s.predict(reqs[i])

for f in configs.values():          # échauffement
    for i in range(20):
        f(i % a.n)

raw = []
for rep in range(a.repeats):
    order = list(configs) if rep % 2 == 0 else list(configs)[::-1]   # ordre alterné
    for name in order:
        f = configs[name]
        for i in range(a.n):
            t0 = time.perf_counter()
            f(i)
            raw.append({'config': name, 'repetition': rep, 'requete': i, 'latence_ms': (time.perf_counter() - t0) * 1000})
raw = pd.DataFrame(raw)

per_rep = raw.groupby(['config', 'repetition'])['latence_ms'].agg(p50=lambda s: s.quantile(.5), p95=lambda s: s.quantile(.95))
lat = per_rep.groupby('config').agg(['mean', 'std']).round(3)
lat.columns = ['p50_ms', 'p50_std', 'p95_ms', 'p95_std']
lat['debit_unitaire_req_s'] = (1000 / raw.groupby('config')['latence_ms'].mean()).round(1)

summary = {}
for m, model in models.items():
    t0 = time.perf_counter()
    for _ in range(5):
        model.predict_proba(batch)
    dt = (time.perf_counter() - t0) / 5
    summary[m] = {
        'accuracy_val_pct': round(float((model.predict(X_val) == y_val).mean() * 100), 3),
        'accuracy_test_pct': round(float((model.predict(test[data.FEATURES]) == test['label']).mean() * 100), 3),
        'debit_lot1000_req_s': round(1000 / dt),
        'taille_Mo': round(len(pickle.dumps(model)) / 1e6, 3),
    }
try:   # pic de RSS du processus (Linux : Kio, macOS : octets) ; Windows : RSS courant
    import resource
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if os.uname().sysname == 'Linux' else 2**20)
except ImportError:
    mem = proc.memory_info().rss / 2**20

stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
os.makedirs(a.out_dir, exist_ok=True)
raw.to_csv(os.path.join(a.out_dir, f'benchmark_brut_{stamp}.csv'), index=False)
out = {'date': stamp, 'protocole': {'requetes': a.n, 'repetitions': a.repeats, 'echauffement': 20, 'threads_inference': 1},
       'environnement': env.describe(), 'latence': lat.reset_index().to_dict('records'), 'modeles': summary,
       'memoire_pic_processus_Mio': round(float(mem), 1),
       'memoire_perimetre': 'RSS pic du processus Python complet (données + 2 modèles + service), ru_maxrss'}
json.dump(out, open(os.path.join(a.out_dir, f'benchmark_{stamp}.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

print(lat.to_string())
print(pd.DataFrame(summary).T.to_string())
print(f"Mémoire pic du processus : {out['memoire_pic_processus_Mio']} Mio")
if len(models) == 2:
    b, v = list(models)
    sp = lat.loc[f'{b} | service avec monitoring', 'p95_ms'] / lat.loc[f'{v} | service avec monitoring', 'p95_ms']
    print(f"Speedup p95 (service avec monitoring) {b} -> {v} : x{sp:.2f} ; "
          f"compression : x{summary[b]['taille_Mo'] / summary[v]['taille_Mo']:.1f}")
print('Résultats écrits dans', a.out_dir)
