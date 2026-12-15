"""Téléchargement, chargement et découpage du jeu NSL-KDD."""
import os
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}

COLS = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
        'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
        'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
        'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
        'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
        'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
        'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'attack', 'difficulty']
CAT = ['protocol_type', 'service', 'flag']
FEATURES = [c for c in COLS if c not in ('attack', 'difficulty')]
NUM = [c for c in FEATURES if c not in CAT]


def download(data_dir="data"):
    """Télécharge KDDTrain+ et KDDTest+ s'ils ne sont pas déjà présents."""
    os.makedirs(data_dir, exist_ok=True)
    for f in FILES.values():
        path = os.path.join(data_dir, f)
        if not os.path.exists(path):
            print("Téléchargement de", f)
            urllib.request.urlretrieve(URL + f.replace('+', '%2B'), path)
    return data_dir


def load(data_dir="data"):
    """Renvoie (train, test) avec une colonne label binaire (1 = attaque)."""
    out = []
    for key in ("train", "test"):
        path = os.path.join(data_dir, FILES[key])
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} absent : lancer d'abord `python scripts/prepare_data.py`")
        df = pd.read_csv(path, names=COLS)
        df['label'] = (df['attack'] != 'normal').astype(int)
        out.append(df)
    return tuple(out)


def split(train, validation_size=0.2, seed=42):
    """Découpage stratifié entraînement / validation, identique à celui des notebooks."""
    X, y = train[FEATURES], train['label']
    return train_test_split(X, y, test_size=validation_size, stratify=y, random_state=seed)
