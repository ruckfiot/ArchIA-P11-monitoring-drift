"""L'interface en ligne de commande : sortie JSON, code de retour, journal."""
import json
import os

from app import cli

EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples')


def run(capsys, tmp_path, models_dir, name):
    log = tmp_path / 'log.csv'
    code = cli.main(['predict', '--input', os.path.join(EX, name), '--models-dir', models_dir, '--log', str(log)])
    return code, json.loads(capsys.readouterr().out), log


def test_cli_nominal(capsys, tmp_path, models_dir):
    code, out, log = run(capsys, tmp_path, models_dir, 'requete_normale.json')
    assert code == 0 and out['status'] == 'ok' and out['label'] in ('normal', 'attaque')
    assert log.exists()


def test_cli_lot(capsys, tmp_path, models_dir):
    code, out, _ = run(capsys, tmp_path, models_dir, 'requetes_lot.json')
    assert code == 0 and len(out) == 5


def test_cli_erreur(capsys, tmp_path, models_dir):
    code, out, _ = run(capsys, tmp_path, models_dir, 'requete_invalide.json')
    assert code == 1 and out['status'] == 'error'
