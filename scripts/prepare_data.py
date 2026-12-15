"""Étape 1 : télécharge NSL-KDD dans data/ et affiche un résumé (dont la dérive naturelle du jeu de test)."""
import argparse
import os

import _paths  # noqa: F401
from p11 import data

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-dir', default=os.path.join(_paths.ROOT, 'data'))
a = p.parse_args()

data.download(a.data_dir)
train, test = data.load(a.data_dir)
new = sorted(set(test['attack']) - set(train['attack']))
print(f"KDDTrain+ : {len(train)} lignes, {train['label'].mean()*100:.1f} % d'attaques")
print(f"KDDTest+  : {len(test)} lignes, {test['label'].mean()*100:.1f} % d'attaques")
print(f"Attaques du test jamais vues à l'entraînement : {len(new)} types, "
      f"{test['attack'].isin(new).mean()*100:.1f} % des lignes (dérive naturelle)")
