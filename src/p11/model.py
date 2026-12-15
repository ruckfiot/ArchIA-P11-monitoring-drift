"""Construction, entraînement, évaluation et fiche du modèle (Random Forest)."""
import json
import pickle
import time

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import CAT


def build(n_estimators=100, max_depth=None, seed=42):
    """Pipeline : one-hot des 3 features catégorielles (valeurs inconnues ignorées) + Random Forest."""
    return Pipeline([
        ('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT)], remainder='passthrough')),
        ('rf', RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1)),
    ])


def train(config, X_tr, y_tr):
    model = build(config['n_estimators'], config['max_depth'], config['seed'])
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    model.named_steps['rf'].n_jobs = 1  # inférence requête par requête : 1 thread (voir README, G2)
    return model, fit_s


def model_card(model, X_val, y_val, X_test, y_test):
    """Paramètres, taille, format et qualité du modèle."""
    rf = model.named_steps['rf']
    nodes = sum(e.tree_.node_count for e in rf.estimators_)
    # nombre moyen de comparaisons par prédiction = somme des profondeurs des feuilles atteintes
    Xt = model.named_steps['prep'].transform(X_val.iloc[:2000])
    comps = sum(e.decision_path(Xt).sum(axis=1).mean() - 1 for e in rf.estimators_)
    return {
        'n_arbres': rf.n_estimators,
        'profondeur_max_reglee': rf.max_depth,
        'profondeur_max_observee': int(max(e.tree_.max_depth for e in rf.estimators_)),
        'noeuds': int(nodes),
        'features_apres_encodage': int(Xt.shape[1]),
        'comparaisons_par_prediction': round(float(comps), 1),
        'taille_serialisee_Mo': round(len(pickle.dumps(model)) / 1e6, 3),
        'format': 'pickle/joblib scikit-learn ; seuils float64, entrées float32',
        'accuracy_val_pct': round(accuracy_score(y_val, model.predict(X_val)) * 100, 3),
        'accuracy_test_pct': round(accuracy_score(y_test, model.predict(X_test)) * 100, 3),
    }


def save(model, path):
    joblib.dump(model, path)


def load(path):
    model = joblib.load(path)
    model.named_steps['rf'].n_jobs = 1
    return model
