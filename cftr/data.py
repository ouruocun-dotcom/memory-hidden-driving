"""Access to the eight wild-type CFTR recordings at 3 mM ATP (Levring et al., Nature 616, 606 (2023)).

The data are in Levring-2023-CFTR-data.zip, Zenodo record 20823191
(https://doi.org/10.5281/zenodo.20823191). Set CFTR_DATA to that ZIP file or to a folder containing
expt_1.txt ... expt_8.txt from CFTR/raw/WT_3mM_ATP/; by default the ZIP is looked for in cftr/.

Each file has a time column (s, 0.1 s spacing) followed by four columns per molecule:
Fret, Idl (idealized FRET), Donor and Acceptor. Traces are zero-padded after photobleaching.
"""
import hashlib
import io
import os
import zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DT = 0.1
SHA256 = {
    1: '49775dfa374673c07a08a64a5303d535922217f9effd83119aa614acdef2b721',
    2: 'fcd36e73a28e3797c7f887afaf845d01341a36bdcec8f7fc9a308d2e1b73825d',
    3: 'c883e8b682e730217981bdd1b30c7b341c90bc5f212208ecac6fb0ab411c9b38',
    4: '0178ef50d67c7e04eb6b95eb9e741939935e779c44cc9f2559a3211f22db1a3e',
    5: 'eacf0739d70ce8a1e56ad85c151bcea91f21b256d925b45d15b9b8dc6d207487',
    6: '2a3ee8e78b2d1d0e03645ae6157dbaa7b1abd72bd5e457a5d18f045f2d58047a',
    7: 'd0e94c205b387842393a54f4f73455b2eb4250c4b756d69289b2d970a41ee6d2',
    8: '003949716ddd803f70e95551618c0808274fdb644590ce43d954ab77afc3cecb',
}


def _source():
    path = Path(os.environ.get('CFTR_DATA', HERE / 'Levring-2023-CFTR-data.zip'))
    if not path.exists():
        raise SystemExit(f'CFTR data not found at {path}. Download Levring-2023-CFTR-data.zip from '
                         'https://doi.org/10.5281/zenodo.20823191 and set CFTR_DATA to its location.')
    return path


def read(k, max_rows=None):
    """Raw table of experiment k (1-8): rows are frames, columns as described above.
    The file is checked against its SHA-256 checksum before use."""
    path = _source()
    name = f'expt_{k}.txt'
    if path.is_dir():
        content = (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            member = next(m for m in z.namelist() if m.endswith('raw/WT_3mM_ATP/' + name))
            content = z.read(member)
    if hashlib.sha256(content).hexdigest() != SHA256[k]:
        raise SystemExit(f'{name} does not match the published file (SHA-256 mismatch).')
    return np.loadtxt(io.BytesIO(content), skiprows=1, max_rows=max_rows)


def experiment(k):
    """FRET and idealized traces (molecules x frames) and the number of frames before padding."""
    a = read(k)
    fret = a[:, 1::4].T
    idl = a[:, 2::4].T
    nframes = np.arange(1, fret.shape[1] + 1)
    last = np.max(np.where(fret != 0, nframes[None, :], 0), axis=1)
    return dict(time=a[:, 0], fret=fret, idl=idl, last=last)
