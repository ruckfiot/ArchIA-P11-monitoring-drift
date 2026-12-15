"""Test nominal et tests d'erreur du service de prédiction."""
import math

from p11 import data
from p11.service import PredictionService


def make(model):
    return PredictionService(model, data.FEATURES, data.CAT)


def test_nominal(small_model, example):
    svc = make(small_model)
    out = svc.predict(example)
    assert out['status'] == 'ok' and out['prediction'] in (0, 1)
    assert 0.5 <= out['confidence'] <= 1
    log = svc.logs[-1]
    assert log['status'] == 'ok' and log['latency_ms'] > 0 and log['inference_ms'] > 0


def test_feature_manquante(small_model, example):
    req = dict(example); req.pop('src_bytes')
    svc = make(small_model)
    out = svc.predict(req)
    assert out == {'status': 'error', 'prediction': None, 'confidence': None, 'error': 'KeyError'}
    assert svc.logs[-1]['status'] == 'error'          # l'erreur est journalisée, le service ne plante pas


def test_texte_a_la_place_d_un_nombre(small_model, example):
    out = make(small_model).predict({**example, 'duration': 'N/A'})
    assert out['status'] == 'error' and out['error'] == 'TypeError'


def test_nan(small_model, example):
    out = make(small_model).predict({**example, 'count': math.nan})
    assert out['status'] == 'error' and out['error'] == 'ValueError'


def test_categorie_inconnue_acceptee(small_model, example):
    # une valeur jamais vue (nouveau service réseau) ne doit pas faire planter l'inférence
    out = make(small_model).predict({**example, 'service': 'service_inconnu'})
    assert out['status'] == 'ok'


def test_lot_mixte(small_model, example):
    bad = dict(example); bad.pop('flag')
    res = make(small_model).predict_batch([example, bad, example])
    assert [r['status'] for r in res] == ['ok', 'error', 'ok']


def test_sans_monitoring_pas_de_log(small_model, example):
    svc = PredictionService(small_model, data.FEATURES, data.CAT, monitoring=False)
    svc.predict(example)
    assert svc.logs == []
