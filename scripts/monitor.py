"""Étape 4 : rejoue un scénario de dérive dans le service, calcule les indicateurs et applique les alertes.

Scénarios : S0 (sans dérive), S1 (décalage des features), S2 (proportion d'attaques), S3 (dérive naturelle,
trafic KDDTest+). Écrit les logs du service (CSV), les indicateurs par fenêtre et le journal d'alertes,
et compare l'heure de l'alerte modèle au moment où l'accuracy passe sous 95 %."""
import argparse
import json
import os

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from p11 import data, drift as dr, model as mdl
from p11.alerts import AlertManager, first_alert
from p11.service import PredictionService

SC = {'S0': 'S0_sans_derive', 'S1': 'S1_decalage_features', 'S2': 'S2_proportion_attaques', 'S3': 'S3_derive_naturelle'}

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', default='variante')
p.add_argument('--scenarios', nargs='+', default=['S0', 'S3'], choices=list(SC))
p.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
p.add_argument('--quick', action='store_true', help='une seule graine')
p.add_argument('--config', default=os.path.join(_paths.ROOT, 'configs', 'monitoring.json'))
p.add_argument('--models-dir', default=os.path.join(_paths.ROOT, 'models'))
p.add_argument('--data-dir', default=os.path.join(_paths.ROOT, 'data'))
p.add_argument('--logs-dir', default=os.path.join(_paths.ROOT, 'logs'))
p.add_argument('--out-dir', default=os.path.join(_paths.ROOT, 'results', 'local'))
a = p.parse_args()
if a.quick:
    a.seeds = a.seeds[:1]

cfg = json.load(open(a.config, encoding='utf-8'))
start = cfg['debut_derive']
model = mdl.load(os.path.join(a.models_dir, f'{a.model}.joblib'))
ref = pd.read_csv(os.path.join(a.models_dir, 'reference_val.csv'))
_, test = data.load(a.data_dir)
base, pool = dr.split_reference(ref, seed=42)
detector = dr.DriftDetector(base, data.NUM, data.CAT, ref_proba=model.predict_proba(base[data.FEATURES])[:, 1], alpha=cfg['alpha_ks'])
service = PredictionService(model, data.FEATURES, data.CAT)
os.makedirs(a.logs_dir, exist_ok=True)
os.makedirs(a.out_dir, exist_ok=True)

summary, journals = [], []
for sc in a.scenarios:
    for seed in a.seeds:
        df = dr.make_scenario(SC[sc], pool, test, data.FEATURES, n=cfg['n_requetes'], start=start, end=cfg['fin_montee'], seed=seed)
        logs = dr.run_scenario(service, df, data.FEATURES, data.NUM, error_rate=cfg['taux_requetes_malformees'], seed=seed)
        tag = f'{a.model}_{sc}_graine{seed}'
        logs.drop(columns=[c for c in logs if c.startswith('in_')]).to_csv(os.path.join(a.logs_dir, f'logs_{tag}.csv'), index=False)

        am = AlertManager(cfg['regles'], cfg['hysteresis_fenetres'])
        events, scores = [], {}
        for w in sorted({r['fenetre'] for r in cfg['regles']}):
            s = dr.window_scores(logs, detector, data.FEATURES, data.CAT, w)
            # latence p95 de la fenêtre (en rejeu micro-lots, c'est la latence amortie, voir README)
            s['lat_p95_ms'] = [logs['latency_ms'].iloc[i * w:(i + 1) * w].quantile(.95) for i in range(len(s))]
            s['end_req'] = (s['window'] + 1) * w
            s.to_csv(os.path.join(a.logs_dir, f'indicateurs_{tag}_fenetre{w}.csv'), index=False)
            scores[w] = s
            events += [(int(r['end_req']), w, r.to_dict()) for _, r in s.iterrows()]
        for end_req, w, m in sorted(events, key=lambda e: (e[0], e[1])):
            am.update(w, end_req, m)
        journals += [{**e, 'scenario': sc, 'graine': seed} for e in am.journal]

        i = first_alert(scores[200]['pred_psi'].to_numpy(), 0.10, 2)
        alert = None if i is None else int(scores[200]['end_req'].iloc[i])
        ok = (model.predict(df[data.FEATURES]) == df['label']).to_numpy()
        acc = ok[:len(ok) // 500 * 500].reshape(-1, 500).mean(1) * 100
        below = next((k for k in range(len(acc)) if acc[k] < 95), None)
        cross = None if below is None else (below + 1) * 500
        row = {'scenario': sc, 'graine': seed, 'erreurs_pct': round(float((logs['status'] == 'error').mean() * 100), 2),
               'alerte_modele_requete': alert, 'accuracy_sous_95_requete': cross,
               'fausse_alerte': alert is not None and (sc == 'S0' or alert <= start),
               'alerte_a_temps': None if cross is None else (alert is not None and start < alert < cross)}
        summary.append(row)
        print(row)

summary = pd.DataFrame(summary)
journal = pd.DataFrame(journals)
summary.to_csv(os.path.join(a.out_dir, f'monitoring_{a.model}_resume.csv'), index=False)
journal.to_csv(os.path.join(a.out_dir, f'monitoring_{a.model}_journal_alertes.csv'), index=False)
print('\nJournal des alertes :')
print(journal.to_string(index=False) if len(journal) else 'aucune alerte')
print('\nRésultats écrits dans', a.out_dir, 'et logs dans', a.logs_dir)
