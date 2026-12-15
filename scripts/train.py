"""Étape 2 : entraîne un modèle à partir d'une config (baseline ou variante) et écrit sa fiche."""
import argparse
import json
import os

import _paths  # noqa: F401
from p11 import data, model as mdl

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--config', required=True, help='ex. configs/baseline.json')
p.add_argument('--data-dir', default=os.path.join(_paths.ROOT, 'data'))
p.add_argument('--out-dir', default=os.path.join(_paths.ROOT, 'models'))
a = p.parse_args()

cfg = json.load(open(a.config, encoding='utf-8'))
train, test = data.load(a.data_dir)
X_tr, X_val, y_tr, y_val = data.split(train, cfg['validation_size'], cfg['seed'])
model, fit_s = mdl.train(cfg, X_tr, y_tr)
card = {'config': cfg, 'entrainement_s': round(fit_s, 3),
        **mdl.model_card(model, X_val, y_val, test[data.FEATURES], test['label'])}

os.makedirs(a.out_dir, exist_ok=True)
mdl.save(model, os.path.join(a.out_dir, f"{cfg['name']}.joblib"))
json.dump(card, open(os.path.join(a.out_dir, f"{cfg['name']}_fiche.json"), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
# données de référence du monitoring (validation = même distribution que l'entraînement)
X_val.assign(label=y_val.values).to_csv(os.path.join(a.out_dir, 'reference_val.csv'), index=False)
print(json.dumps(card, indent=2, ensure_ascii=False))
