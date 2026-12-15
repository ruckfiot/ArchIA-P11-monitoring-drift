"""Données synthétiques et petit modèle : les tests tournent en quelques secondes, sans téléchargement."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

from p11 import data, model as mdl  # noqa: E402


def synthetic(n=600, seed=0, shift=0.0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({f: r.normal(10 + shift, 2, n) for f in data.NUM})
    df['protocol_type'] = r.choice(['tcp', 'udp', 'icmp'], n)
    df['service'] = r.choice(['http', 'private', 'ftp_data'], n)
    df['flag'] = r.choice(['SF', 'S0', 'REJ'], n)
    df['label'] = (df['src_bytes'] > 10 + shift).astype(int)
    return df[data.FEATURES + ['label']]


@pytest.fixture(scope='session')
def ref():
    return synthetic()


@pytest.fixture(scope='session')
def small_model(ref):
    m, _ = mdl.train({'n_estimators': 5, 'max_depth': None, 'seed': 42}, ref[data.FEATURES], ref['label'])
    return m


@pytest.fixture(scope='session')
def models_dir(tmp_path_factory, small_model):
    d = tmp_path_factory.mktemp('models')
    mdl.save(small_model, os.path.join(d, 'variante.joblib'))
    return str(d)


@pytest.fixture
def example():
    return json.load(open(os.path.join(ROOT, 'examples', 'requete_normale.json'), encoding='utf-8'))
