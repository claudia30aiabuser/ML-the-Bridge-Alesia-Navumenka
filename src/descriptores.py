# -*- coding: utf-8 -*-
"""
Descriptores moleculares de RDKit para una molécula suelta.

Es el mismo cálculo del notebook 02_chem_data_with_RDKit.ipynb, empaquetado en
funciones para poder usarlo fuera del notebook (la app de Streamlit lo necesita
para predecir sobre un SMILES que escriba el usuario).

Reproduce exactamente las tres partes del notebook:
  1. los 2D de `Descriptors.CalcMolDescriptors`
  2. los 8 BCUT2D recalculados con cargas tolerantes (los de RDKit fallan con metales)
  3. los 11 de `Descriptors3D`, sobre el mejor de 8 confórmeros

Aquí se calculan SIEMPRE los 224: el descarte lo hace el notebook 03 (constantes y
columnas con |r| >= 0.8) y lo que decide qué columnas ve el modelo es la clave `columnas`
del .pkl. `fila_para_modelo` hace el `reindex` por nombre contra esa lista, así que si el
modelo se reentrena con otras columnas este archivo no hay que tocarlo.

Archivo hecho por Claude el 26/11/2026 a partir del notebook 02.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors, rdPartialCharges

RDLogger.DisableLog("rdApp.*")          # sin avisos por consola

CLAVES3D = ["PMI1", "PMI2", "PMI3", "NPR1", "NPR2", "RadiusOfGyration",
            "InertialShapeFactor", "Eccentricity", "Asphericity",
            "SpherocityIndex", "PBF"]
VACIO3D = {k: np.nan for k in CLAVES3D}

NCONF, HILOS, SEMILLA = 8, 4, 42        # confórmeros a probar, núcleos, semilla


# --------------------------------------------------------------------------- #
#  BCUT2D con cargas tolerantes
# --------------------------------------------------------------------------- #
def cargas_tolerantes(mol_graph):
    """Cargas de Gasteiger si están disponibles; si no, la carga formal del átomo.

    RDKit no sabe calcular Gasteiger para metales de transición y devuelve NaN,
    lo que tumbaba los 8 descriptores BCUT2D de esas moléculas.
    """
    mol = Chem.Mol(mol_graph)           # copia: ComputeGasteigerCharges escribe en el mol
    rdPartialCharges.ComputeGasteigerCharges(mol, nIter=12, throwOnParamFailure=False)
    cargas = []
    for atom in mol.GetAtoms():
        q = atom.GetDoubleProp("_GasteigerCharge")
        cargas.append(q if np.isfinite(q) else float(atom.GetFormalCharge()))
    return cargas


def bcut2d_modif(mol_graph):
    """Los 8 BCUT2D, calculados para toda molécula (metales incluidos)."""
    contrib = rdMolDescriptors._CalcCrippenContribs(mol_graph)      # [(logP, MR), ...]
    props = {
        "MW":   [a.GetMass() for a in mol_graph.GetAtoms()],
        "CHG":  cargas_tolerantes(mol_graph),
        "LOGP": [c[0] for c in contrib],
        "MR":   [c[1] for c in contrib],
    }
    sufijo = {"MW": "LOW", "CHG": "LO", "LOGP": "LOW", "MR": "LOW"}  # RDKit los nombra así
    salida = {}
    for clave, valores in props.items():
        hi, low = rdMolDescriptors.BCUT2D(mol_graph, valores)
        salida[f"BCUT2D_{clave}HI"] = hi
        salida[f"BCUT2D_{clave}{sufijo[clave]}"] = low
    return salida


# --------------------------------------------------------------------------- #
#  Descriptores 3D
# --------------------------------------------------------------------------- #
def _embeber(h):
    """Hasta 3 intentos de geometría inicial. Devuelve (mol, ids, etiqueta)."""
    # intento 1: ETKDG por defecto
    ids = AllChem.EmbedMultipleConfs(h, numConfs=NCONF, randomSeed=SEMILLA, numThreads=HILOS)
    if len(ids):
        return h, ids, "ok"

    # intento 2: coordenadas iniciales al azar y más iteraciones
    p = AllChem.ETKDGv3()
    p.randomSeed = SEMILLA
    p.useRandomCoords = True
    p.maxIterations = 500
    p.numThreads = HILOS
    ids = AllChem.EmbedMultipleConfs(h, NCONF, p)
    if len(ids):
        return h, ids, "embed_random"

    # intento 3: sin estereoquímica (para los anillos puenteados)
    plano_mol = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(h), isomericSmiles=False))
    if plano_mol is None:
        return None, None, "embed_failed"
    plano = Chem.AddHs(plano_mol)
    ids = AllChem.EmbedMultipleConfs(plano, NCONF, p)
    if len(ids):
        return plano, ids, "embed_sin_estereo"

    return None, None, "embed_failed"


def descriptores_3d(mol_graph):
    """11 descriptores 3D + 'tags_3d', a partir de un mol SIN hidrógenos."""
    h = Chem.AddHs(Chem.Mol(mol_graph))

    h, ids, et_emb = _embeber(h)
    if h is None:
        return {**VACIO3D, "tags_3d": "embed_failed"}

    # optimización: se pregunta ANTES qué campo de fuerza sirve
    if AllChem.MMFFHasAllMoleculeParams(h):
        res, et_opt = AllChem.MMFFOptimizeMoleculeConfs(h, numThreads=HILOS, maxIters=500), "mmff"
    elif AllChem.UFFHasAllMoleculeParams(h):
        res, et_opt = AllChem.UFFOptimizeMoleculeConfs(h, numThreads=HILOS, maxIters=500), "uff"
    else:
        res, et_opt = None, "sin_campo_de_fuerza"

    # el confórmero de mínima energía
    if res is None:
        id_mejor = ids[0]
    else:
        pos_mejor = int(np.argmin([e for _, e in res]))
        id_mejor = ids[pos_mejor]
        if res[pos_mejor][0] == 1:              # solo el ELEGIDO no convergió
            et_opt += "_no_converge"

    etiqueta = et_opt if et_emb == "ok" else f"{et_emb}+{et_opt}"
    return {**dict(Descriptors3D.CalcMolDescriptors3D(h, confId=id_mejor)), "tags_3d": etiqueta}


# --------------------------------------------------------------------------- #
#  Todo junto
# --------------------------------------------------------------------------- #
def descriptores_de_smiles(smiles: str):
    """Calcula todos los descriptores de un SMILES.

    Devuelve (dict, info). `info` tiene 'canon_smiles' y 'tags_3d', o 'error'
    si el SMILES no se puede leer.
    """
    try:
        canon = Chem.CanonSmiles(smiles.strip())
    except Exception:
        return None, {"error": "El SMILES no se puede leer."}

    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None, {"error": "El SMILES no se puede leer."}

    valores = dict(Descriptors.CalcMolDescriptors(mol))     # 2D

    try:                                                    # BCUT2D tolerante
        valores.update(bcut2d_modif(mol))
    except Exception:
        pass                                                # se quedan los NaN de RDKit

    tres_d = descriptores_3d(mol)                           # 3D
    tag = tres_d.pop("tags_3d")
    valores.update(tres_d)

    return valores, {"canon_smiles": canon, "tags_3d": tag, "n_atomos": mol.GetNumHeavyAtoms()}


def fila_para_modelo(smiles: str, columnas: list[str]):
    """Devuelve un DataFrame de UNA fila con las columnas que espera el modelo.

    `columnas` sale del propio .pkl (la clave 'columnas'), para que el orden sea
    exactamente el del entrenamiento: si llegan en otro orden, `predict` no se
    queja y devuelve predicciones mal en silencio.
    """
    import pandas as pd

    valores, info = descriptores_de_smiles(smiles)
    if valores is None:
        return None, info

    fila = pd.DataFrame([valores]).reindex(columns=columnas)
    info["columnas_sin_calcular"] = [c for c in columnas if c not in valores]
    info["nan"] = int(fila.isna().sum().sum())
    return fila, info
