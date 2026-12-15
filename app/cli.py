"""Interface d'inférence en ligne de commande.

Exemples :
    python -m app.cli predict --input examples/requete_normale.json
    python -m app.cli predict --input examples/requetes_lot.json --model baseline
    python -m app.cli predict --input examples/requete_invalide.json      # test d'erreur
Chaque requête est validée, prédite et journalisée dans logs/requetes_cli.csv."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from p11 import data, model as mdl  # noqa: E402
from p11.service import PredictionService  # noqa: E402

LABELS = {0: 'normal', 1: 'attaque'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('predict', help='prédire une requête (objet JSON) ou un lot (liste JSON)')
    q.add_argument('--input', required=True, help='fichier JSON, ou - pour lire l\'entrée standard')
    q.add_argument('--model', default='variante', help='nom du modèle dans models/ (variante ou baseline)')
    q.add_argument('--models-dir', default=os.path.join(ROOT, 'models'))
    q.add_argument('--log', default=os.path.join(ROOT, 'logs', 'requetes_cli.csv'))
    a = p.parse_args(argv)

    path = os.path.join(a.models_dir, f'{a.model}.joblib')
    if not os.path.exists(path):
        print(f'Modèle {path} absent : lancer `python scripts/train.py --config configs/{a.model}.json`', file=sys.stderr)
        return 2
    raw = sys.stdin.read() if a.input == '-' else open(a.input, encoding='utf-8').read()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as e:
        print(json.dumps({'status': 'error', 'error': f'JSON invalide : {e}'}, ensure_ascii=False))
        return 1
    requests = payload if isinstance(payload, list) else [payload]

    svc = PredictionService(mdl.load(path), data.FEATURES, data.CAT, log_inputs=False)
    out = []
    for r in requests:
        if not isinstance(r, dict):
            out.append({'status': 'error', 'prediction': None, 'confidence': None, 'error': 'TypeError'})
            continue
        res = svc.predict(r)
        res['label'] = LABELS.get(res['prediction'])
        res['latency_ms'] = round(svc.logs[-1]['latency_ms'], 3)
        out.append(res)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    svc.logs_dataframe().to_csv(a.log, mode='a', header=not os.path.exists(a.log), index=False)
    print(json.dumps(out if isinstance(payload, list) else out[0], indent=2, ensure_ascii=False))
    return 0 if all(o['status'] == 'ok' for o in out) else 1


if __name__ == '__main__':
    sys.exit(main())
