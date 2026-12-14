from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'output'
FIGURES = OUTPUT / 'figures'


def output(name):
    OUTPUT.mkdir(exist_ok=True)
    return OUTPUT / name


def figure(name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name
