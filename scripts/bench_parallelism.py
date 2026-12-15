"""Complément G2 (séance 3) : effet du parallélisme (n_jobs) et du batching sur l'inférence.

Pour un modèle : latence d'une requête seule avec 1 thread puis tous les cœurs, et débit selon la
taille du lot (1 à 10 000). Échauffement, puis 50 répétitions par point (médiane)."""
import argparse
import datetime
import json
import os
import time

import numpy as np

import _paths  # noqa: F401
from p11 import data, env, model as mdl

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', default='variante')
p.add_argument('--reps', type=int, default=50)
p.add_argument('--models-dir', default=os.path.join(_paths.ROOT, 'models'))
p.add_argument('--data-dir', default=os.path.join(_paths.ROOT, 'data'))
p.add_argument('--out-dir', default=os.path.join(_paths.ROOT, 'results', 'local'))
a = p.parse_args()

model = mdl.load(os.path.join(a.models_dir, f'{a.model}.joblib'))
train, _ = data.load(a.data_dir)
_, X_val, _, _ = data.split(train)
rf = model.named_steps['rf']


def timed(X, reps):
    for _ in range(5):
        model.predict_proba(X)
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); model.predict_proba(X); t.append(time.perf_counter() - t0)
    return float(np.median(t))


rows = []
for jobs in (1, -1):
    rf.n_jobs = jobs
    for bs in (1, 10, 100, 1000, 10000):
        dt = timed(X_val.iloc[:bs], a.reps if bs <= 1000 else 10)
        rows.append({'n_jobs': 'tous les cœurs' if jobs == -1 else 1, 'taille_lot': bs,
                     'temps_lot_ms': round(dt * 1000, 3), 'ms_par_requete': round(dt * 1000 / bs, 4), 'debit_req_s': round(bs / dt)})
        print(rows[-1])
os.makedirs(a.out_dir, exist_ok=True)
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
json.dump({'modele': a.model, 'environnement': env.describe(), 'mesures': rows},
          open(os.path.join(a.out_dir, f'parallelisme_{a.model}_{stamp}.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
