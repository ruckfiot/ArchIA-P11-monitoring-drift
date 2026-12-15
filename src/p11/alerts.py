"""Règles d'alerte : persistance (k fenêtres de suite) et hystérésis (retour au calme confirmé)."""
import operator

OPS = {'>': operator.gt, '>=': operator.ge, '<': operator.lt}


class AlertManager:
    """Applique les règles au fil des fenêtres et tient un journal des alertes (façon SIEM)."""

    def __init__(self, rules, recovery=5):
        self.rules = rules
        self.recovery = recovery
        n = len(rules)
        self.counters, self.below, self.active = [0] * n, [0] * n, [False] * n
        self.journal = []

    def update(self, window_size, end_req, metrics):
        for i, r in enumerate(self.rules):
            if r['fenetre'] != window_size or r['indicateur'] not in metrics:
                continue
            hit = bool(OPS[r['operateur']](metrics[r['indicateur']], r['seuil']))
            self.counters[i] = self.counters[i] + 1 if hit else 0
            self.below[i] = 0 if hit else self.below[i] + 1
            if self.counters[i] >= r['persistance'] and not self.active[i]:
                self.active[i] = True
                self.journal.append(self._event(end_req, r, 'ALERTE'))
            elif self.active[i] and self.below[i] >= self.recovery:
                self.active[i] = False
                self.journal.append(self._event(end_req, r, 'retour à la normale'))

    @staticmethod
    def _event(end_req, r, kind):
        return {'requete': end_req, 'niveau': r['niveau'], 'gravite': r['gravite'], 'regle': r['libelle'], 'evenement': kind}


def first_alert(values, threshold, k=2):
    """Indice de la première fenêtre qui termine une série de k fenêtres consécutives >= seuil (None sinon)."""
    run = 0
    for i, v in enumerate(values):
        run = run + 1 if v >= threshold else 0
        if run >= k:
            return i
    return None
