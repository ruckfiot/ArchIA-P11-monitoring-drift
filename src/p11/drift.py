"""Détection de dérive pour le projet P11 : scénarios de flux, KS, PSI et scores par fenêtre."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4


# ---------------------------------------------------------------- référence
def split_reference(ref_df, seed=42):
    """Coupe les données de validation en deux moitiés disjointes :
    - base : la distribution de référence à laquelle on compare chaque fenêtre ;
    - pool : la réserve dans laquelle on tire le trafic « normal » du flux.
    Comparer une fenêtre à des données dont elle est issue fausserait les tests."""
    idx = np.random.default_rng(seed).permutation(len(ref_df))
    half = len(ref_df) // 2
    return ref_df.iloc[idx[:half]].reset_index(drop=True), ref_df.iloc[idx[half:]].reset_index(drop=True)


def _psi(p_ref, p_cur):
    p_ref = np.clip(p_ref, EPS, None)
    p_cur = np.clip(p_cur, EPS, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


class DriftDetector:
    """Profil de référence + calcul des indicateurs KS et PSI pour une fenêtre."""

    def __init__(self, ref_df, num_features, cat_features, ref_proba=None, n_bins=10, alpha=0.05):
        self.num = list(num_features)
        self.cat = list(cat_features)
        self.alpha = alpha
        self.alpha_corr = alpha / len(self.num)  # correction de Bonferroni (tests multiples)
        self.ref_num = {f: ref_df[f].to_numpy(dtype=float) for f in self.num}
        # PSI : intervalles = quantiles de la référence (classes équipeuplées)
        self.edges, self.ref_hist = {}, {}
        for f in self.num:
            e = np.unique(np.quantile(self.ref_num[f], np.linspace(0, 1, n_bins + 1)))
            e[0], e[-1] = -np.inf, np.inf
            if len(e) < 3:  # feature quasi constante : on coupe juste « = valeur dominante » / « > »
                v = np.median(self.ref_num[f])
                e = np.array([-np.inf, v, np.inf])
            self.edges[f] = e
            self.ref_hist[f] = np.histogram(self.ref_num[f], e)[0] / len(self.ref_num[f])
        self.ref_cat = {f: ref_df[f].value_counts(normalize=True) for f in self.cat}
        self.ref_proba = None if ref_proba is None else np.asarray(ref_proba, dtype=float)
        self.proba_edges = np.linspace(0, 1, 11)
        self.proba_edges[-1] += 1e-9
        if self.ref_proba is not None:
            self.ref_proba_hist = np.histogram(self.ref_proba, self.proba_edges)[0] / len(self.ref_proba)

    def psi_feature(self, f, values):
        if f in self.cat:
            cur = pd.Series(values).value_counts(normalize=True)
            cats = self.ref_cat[f].index.union(cur.index)
            return _psi(self.ref_cat[f].reindex(cats, fill_value=0).to_numpy(), cur.reindex(cats, fill_value=0).to_numpy())
        cur = np.histogram(np.asarray(values, dtype=float), self.edges[f])[0] / len(values)
        return _psi(self.ref_hist[f], cur)

    def score(self, window_df, window_proba=None):
        """Renvoie les indicateurs agrégés de la fenêtre et le détail par feature."""
        ks_stat, ks_p, psi = {}, {}, {}
        for f in self.num:
            cur = window_df[f].to_numpy(dtype=float)
            r = ks_2samp(self.ref_num[f], cur)
            ks_stat[f], ks_p[f] = r.statistic, r.pvalue
            psi[f] = self.psi_feature(f, cur)
        for f in self.cat:
            psi[f] = self.psi_feature(f, window_df[f].to_numpy())
        ks_p_s, psi_s = pd.Series(ks_p), pd.Series(psi)
        out = {
            # KS : part des features dont la distribution a significativement changé
            'ks_share': float((ks_p_s < self.alpha_corr).mean()),
            'ks_max_stat': float(max(ks_stat.values())),
            # PSI : moyenne et maximum sur les features, part en dérive significative
            'psi_mean': float(psi_s.mean()),
            'psi_max': float(psi_s.max()),
            'psi_share_025': float((psi_s > 0.25).mean()),
        }
        if window_proba is not None and self.ref_proba is not None:
            wp = np.asarray(window_proba, dtype=float)
            out['pred_psi'] = _psi(self.ref_proba_hist, np.histogram(wp, self.proba_edges)[0] / len(wp))
            out['pred_ks_p'] = float(ks_2samp(self.ref_proba, wp).pvalue)
        return out, {'ks_stat': ks_stat, 'ks_p': ks_p, 'psi': psi}


# ---------------------------------------------------------------- scénarios
SCENARIOS = ['S0_sans_derive', 'S1_decalage_features', 'S2_proportion_attaques', 'S3_derive_naturelle']


def drift_level(n, start, end):
    """Niveau de dérive de chaque requête : 0 avant start, montée linéaire, 1 après end."""
    i = np.arange(n)
    return np.clip((i - start) / (end - start), 0, 1)


def make_scenario(name, pool, test, features, n=15000, start=5000, end=10000, seed=42):
    """Construit un flux de n requêtes (features + label + niveau de dérive)."""
    r = np.random.default_rng(seed)
    lvl = drift_level(n, start, end)
    if name == 'S0_sans_derive':
        df = pool.iloc[r.integers(0, len(pool), n)].reset_index(drop=True)
    elif name == 'S1_decalage_features':
        # le volume et la fréquence des échanges augmentent progressivement (ex. nouvelle appli, pic d'usage)
        df = pool.iloc[r.integers(0, len(pool), n)].reset_index(drop=True).copy()
        for f in ['src_bytes', 'dst_bytes', 'duration']:
            df[f] = np.round(df[f] * (1 + 2 * lvl)).astype(df[f].dtype)
        for f in ['count', 'srv_count']:
            df[f] = np.minimum(np.round(df[f] * (1 + lvl)), 511).astype(df[f].dtype)
    elif name == 'S2_proportion_attaques':
        # la part d'attaques passe de la proportion de référence (~47 %) à 90 % (campagne d'attaque)
        base = pool['label'].mean()
        p_att = base + (0.9 - base) * lvl
        att, nor = pool[pool['label'] == 1], pool[pool['label'] == 0]
        pick = r.random(n) < p_att
        rows = np.where(pick, r.integers(0, len(att), n), r.integers(0, len(nor), n))
        df = _mix(att, nor, pick, rows)
    elif name == 'S3_derive_naturelle':
        # le trafic réel (KDDTest+, nouvelles attaques) remplace progressivement le trafic connu
        from_test = r.random(n) < lvl
        rows = np.where(from_test, r.integers(0, len(test), n), r.integers(0, len(pool), n))
        df = _mix(test, pool, from_test, rows)
    else:
        raise ValueError(name)
    df = df[list(features) + ['label']].reset_index(drop=True)
    df['drift_level'] = lvl
    return df


def _mix(a, b, take_a, rows):
    """Ligne i = a.iloc[rows[i]] si take_a[i], sinon b.iloc[rows[i]] (ordre du flux conservé)."""
    cols = [c for c in b.columns if c in a.columns]
    pa = a.iloc[rows[take_a]][cols].assign(_pos=np.flatnonzero(take_a))
    pb = b.iloc[rows[~take_a]][cols].assign(_pos=np.flatnonzero(~take_a))
    return pd.concat([pa, pb]).sort_values('_pos').drop(columns='_pos').reset_index(drop=True)


def corrupt(req, r, num_features):
    kind = r.integers(3)
    req = dict(req)
    f = num_features[r.integers(len(num_features))]
    if kind == 0:
        req.pop(f)
    elif kind == 1:
        req[f] = 'N/A'
    else:
        req[f] = float('nan')
    return req


def run_scenario(service, scen_df, features, num_features, error_rate=0.005, chunk=500, seed=42):
    """Fait passer le flux dans le service (micro-lots) et renvoie les logs enrichis."""
    r = np.random.default_rng(seed + 1000)
    service.reset_logs()
    records = scen_df[list(features)].to_dict('records')
    records = [corrupt(q, r, num_features) if r.random() < error_rate else q for q in records]
    labels = scen_df['label'].tolist()
    for i in range(0, len(records), chunk):
        service.predict_batch(records[i:i + chunk], labels[i:i + chunk])
    logs = service.logs_dataframe()
    logs['drift_level'] = scen_df['drift_level'].to_numpy()
    return logs


def window_scores(logs, detector, features, cat_features, window):
    """Indicateurs de dérive (données + prédictions) et métriques modèle pour chaque fenêtre."""
    rows = []
    n_win = len(logs) // window
    for w in range(n_win):
        g = logs.iloc[w * window:(w + 1) * window]
        ok = g[g['status'] == 'ok']
        X = pd.DataFrame({f: (ok[f'in_{f}'] if f in cat_features else pd.to_numeric(ok[f'in_{f}'])) for f in features})
        s, _ = detector.score(X, ok['proba_attack'].to_numpy())
        rows.append({'window': w, 'drift_level': g['drift_level'].mean(),
                     'error_rate_pct': (g['status'] == 'error').mean() * 100,
                     'pct_attack_pred': ok['prediction'].mean() * 100,
                     'mean_confidence': ok['confidence'].mean(),
                     'accuracy_pct': (ok['prediction'] == ok['true_label']).mean() * 100,
                     **s})
    return pd.DataFrame(rows)
