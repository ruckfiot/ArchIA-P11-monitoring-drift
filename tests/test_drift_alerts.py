"""Indicateurs de dérive et règle d'alerte (persistance, hystérésis)."""
from conftest import synthetic
from p11 import data
from p11.alerts import AlertManager, first_alert
from p11.drift import DriftDetector

RULE = [{'niveau': 'MODÈLE', 'gravite': 'CRITIQUE', 'libelle': 'psi', 'indicateur': 'pred_psi',
         'operateur': '>=', 'seuil': 0.1, 'persistance': 2, 'fenetre': 200}]


def test_pas_de_derive_sur_meme_distribution(ref):
    det = DriftDetector(ref, data.NUM, data.CAT)
    s, _ = det.score(synthetic(500, seed=1))
    assert s['ks_share'] == 0 and s['psi_max'] < 0.25


def test_derive_detectee(ref):
    det = DriftDetector(ref, data.NUM, data.CAT)
    s, _ = det.score(synthetic(500, seed=1, shift=3))
    assert s['ks_share'] > 0.9 and s['psi_share_025'] > 0.9


def test_psi_des_predictions(ref, small_model):
    proba = lambda df: small_model.predict_proba(df[data.FEATURES])[:, 1]
    det = DriftDetector(ref, data.NUM, data.CAT, ref_proba=proba(ref))
    same, _ = det.score(synthetic(500, seed=2), proba(synthetic(500, seed=2)))
    moved, _ = det.score(synthetic(500, seed=2, shift=3), proba(synthetic(500, seed=2, shift=3)))
    assert moved['pred_psi'] > 3 * same['pred_psi']


def test_persistance():
    assert first_alert([0.2, 0.0, 0.2, 0.2], 0.1, k=2) == 3   # une fenêtre isolée ne déclenche pas
    assert first_alert([0.2, 0.0, 0.2, 0.0], 0.1, k=2) is None


def test_hysteresis():
    am = AlertManager(RULE, recovery=5)
    for i, v in enumerate([0.2, 0.2, 0.0, 0.2, 0, 0, 0, 0, 0]):
        am.update(200, (i + 1) * 200, {'pred_psi': v})
    assert [e['evenement'] for e in am.journal] == ['ALERTE', 'retour à la normale']
    assert am.journal[1]['requete'] == 1800   # 5 fenêtres calmes de suite après la dernière fenêtre au-dessus
