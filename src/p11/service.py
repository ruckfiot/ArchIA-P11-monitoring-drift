"""Service de prédiction P11 : validation, inférence et journalisation de chaque requête (monitoring)."""

import time, uuid
import numpy as np
import pandas as pd


class PredictionService:
    """Service de prédiction NSL-KDD avec journalisation de chaque requête."""

    def __init__(self, model, features, cat_features, monitoring=True, log_inputs=True):
        self.model = model
        self.features = list(features)
        self.cat = set(cat_features)
        self.monitoring = monitoring
        self.log_inputs = log_inputs
        self.logs = []

    # --- 1. validation -------------------------------------------------
    def _validate(self, request):
        missing = [f for f in self.features if f not in request]
        if missing:
            raise KeyError(f'features manquantes : {missing[:3]}')
        row = {}
        for f in self.features:
            v = request[f]
            if f in self.cat:
                if not isinstance(v, str):
                    raise TypeError(f'{f} doit être une chaîne')
            else:
                if isinstance(v, (bool, str)) or v is None:
                    raise TypeError(f'{f} doit être numérique')
                if v != v:  # NaN
                    raise ValueError(f'{f} est NaN')
            row[f] = v
        return pd.DataFrame([row], columns=self.features)

    # --- 2. inférence + 3. log ------------------------------------------
    def predict(self, request, true_label=None):
        t0 = time.perf_counter()
        status, error, pred, conf, proba_attack = 'ok', None, None, None, None
        t_valid = t_infer = 0.0
        try:
            x = self._validate(request)
            t1 = time.perf_counter()
            t_valid = t1 - t0
            proba = self.model.predict_proba(x)[0]
            t_infer = time.perf_counter() - t1
            pred = int(np.argmax(proba))
            conf = float(proba[pred])
            proba_attack = float(proba[1])
        except Exception as e:
            status, error = 'error', type(e).__name__
        latency_ms = (time.perf_counter() - t0) * 1000

        if self.monitoring:
            entry = {
                'request_id': uuid.uuid4().hex[:12],
                'timestamp': time.time(),
                'latency_ms': latency_ms,
                'validation_ms': t_valid * 1000,
                'inference_ms': t_infer * 1000,
                'status': status,
                'error_type': error,
                'prediction': pred,
                'confidence': conf,
                'proba_attack': proba_attack,
                'true_label': true_label,   # étiquette connue en différé (ex. analyse SOC)
            }
            if self.log_inputs:
                entry['inputs'] = dict(request)
            self.logs.append(entry)
        return {'status': status, 'prediction': pred, 'confidence': conf, 'error': error}

    def predict_batch(self, requests, true_labels=None):
        """Mode micro-lot : chaque requête est validée et loggée, l'inférence est faite en une fois.
        La latence loggée par requête = sa validation + sa part de l'inférence du lot."""
        n = len(requests)
        true_labels = true_labels if true_labels is not None else [None] * n
        rows, valid_idx, t_valid, errors = [], [], [0.0] * n, [None] * n
        for i, req in enumerate(requests):
            t0 = time.perf_counter()
            try:
                rows.append(self._validate(req).iloc[0])
                valid_idx.append(i)
            except Exception as e:
                errors[i] = type(e).__name__
            t_valid[i] = time.perf_counter() - t0
        t1 = time.perf_counter()
        proba = self.model.predict_proba(pd.DataFrame(rows, columns=self.features)) if rows else np.empty((0, 2))
        t_inf = (time.perf_counter() - t1) / max(len(rows), 1)
        out = [None] * n
        for j, i in enumerate(valid_idx):
            out[i] = proba[j]
        now = time.time()
        results = []
        for i in range(n):
            p = out[i]
            pred = int(np.argmax(p)) if p is not None else None
            res = {'status': 'ok' if p is not None else 'error', 'prediction': pred,
                   'confidence': float(p[pred]) if p is not None else None, 'error': errors[i]}
            results.append(res)
            if self.monitoring:
                entry = {'request_id': uuid.uuid4().hex[:12], 'timestamp': now,
                         'latency_ms': (t_valid[i] + (t_inf if p is not None else 0)) * 1000,
                         'validation_ms': t_valid[i] * 1000, 'inference_ms': (t_inf if p is not None else 0) * 1000,
                         'status': res['status'], 'error_type': errors[i], 'prediction': pred,
                         'confidence': res['confidence'], 'proba_attack': float(p[1]) if p is not None else None,
                         'true_label': true_labels[i]}
                if self.log_inputs:
                    entry['inputs'] = dict(requests[i])
                self.logs.append(entry)
        return results

    def logs_dataframe(self):
        df = pd.DataFrame([{k: v for k, v in e.items() if k != 'inputs'} for e in self.logs])
        if self.log_inputs and self.logs:
            inputs = pd.DataFrame([e.get('inputs', {}) for e in self.logs])
            df = pd.concat([df, inputs.add_prefix('in_')], axis=1)
        return df

    def reset_logs(self):
        self.logs = []
