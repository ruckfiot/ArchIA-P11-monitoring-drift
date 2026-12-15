"""Rend le paquet src/p11 importable quand on lance un script depuis la racine du dépôt."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
