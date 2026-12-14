# -*- coding: utf-8 -*-
"""De `data/raw_data/` a `data/processed/`.

Es el código de los notebooks 01 y 02, sin las celdas de inspección:

  notebook 01 (01_load_clean)          -> limpieza de la tabla de PubChem
  notebook 02 (02_chem_data_with_RDKit)-> los 224 descriptores de RDKit

Entra:   data/raw_data/AID_1963587_datatable.csv      (39,5 MB, se descarga de PubChem)
Sale:    data/processed/SMILES_and_activity.csv       (CID, SMILES y etiqueta, ya limpios)
         data/processed/02_moleculas_descript_2D3D.csv (+ 224 descriptores)

Uso:
    python src/raw_to_processed.py                 # las 7.671 moléculas (~45 min)
    python src/raw_to_processed.py --limite 200    # solo 200, para probar que funciona
    python src/raw_to_processed.py --solo-limpieza # solo el notebook 01, es instantáneo

El cálculo de los descriptores NO se repite aquí: se importa de `descriptores.py`,
que ya es la versión en funciones del notebook 02 y la que usa la app de Streamlit.
Así no hay dos copias del mismo cálculo que puedan separarse con el tiempo.

Archivo hecho por Claude (tutor) a partir de los notebooks 01 y 02. Sin commit.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from descriptores import bcut2d_modif, descriptores_3d  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RAIZ = Path(__file__).resolve().parent.parent
CRUDO = RAIZ / "data" / "raw_data" / "AID_1963587_datatable.csv"
LIMPIO = RAIZ / "data" / "processed" / "SMILES_and_activity.csv"
DESCRIPTORES = RAIZ / "data" / "processed" / "02_moleculas_descript_2D3D.csv"

# Las 5 primeras filas del fichero de PubChem no son datos: son RESULT_TYPE,
# RESULT_DESCR y demás metadatos del ensayo. La 0 sí es la cabecera.
FILAS_METADATOS = [1, 2, 3, 4, 5]

# Columnas 1 a 4 de la tabla de PubChem (la 0 es un índice que no sirve).
COLUMNAS = ["PUBCHEM_SID", "PUBCHEM_CID", "PUBCHEM_EXT_DATASOURCE_SMILES",
            "PUBCHEM_ACTIVITY_OUTCOME"]
NOMBRES_CORTOS = {"PUBCHEM_CID": "CID",
                  "PUBCHEM_EXT_DATASOURCE_SMILES": "SMILES",
                  "PUBCHEM_ACTIVITY_OUTCOME": "Activity"}


# --------------------------------------------------------------------------- #
#  Notebook 01 · limpieza
# --------------------------------------------------------------------------- #
def limpiar(ruta_crudo: Path = CRUDO) -> pd.DataFrame:
    """Tabla de PubChem -> CID, SMILES y etiqueta, sin nulos ni duplicados."""
    if not ruta_crudo.exists():
        raise SystemExit(
            f"no está {ruta_crudo}\n"
            "Descarga la tabla del ensayo AID 1963587 de PubChem a data/raw_data/ "
            "(el README lo explica)."
        )

    df = pd.read_csv(ruta_crudo, skiprows=FILAS_METADATOS, low_memory=False)
    print(f"  tabla cruda            {df.shape[0]:>6,} filas x {df.shape[1]:>5,} columnas")

    # de 2.289 columnas (hasta 57 lecturas por molécula) solo interesan 4
    df = df[COLUMNAS].copy()

    # sin CID no hay molécula que identificar
    antes = len(df)
    df = df.dropna(subset=["PUBCHEM_CID"])
    print(f"  sin CID                -{antes - len(df):>5,}  ->  {len(df):>6,}")

    # una fila por molécula: los duplicados son la misma molécula reensayada
    antes = len(df)
    df = df.drop_duplicates(subset="PUBCHEM_CID", ignore_index=True)
    print(f"  CID duplicados         -{antes - len(df):>5,}  ->  {len(df):>6,}")

    assert not df["PUBCHEM_CID"].duplicated().any()
    assert not df["PUBCHEM_EXT_DATASOURCE_SMILES"].isna().any()
    return df


# --------------------------------------------------------------------------- #
#  Notebook 02 · descriptores
# --------------------------------------------------------------------------- #
def calcular_descriptores(df: pd.DataFrame, cada: int = 250) -> pd.DataFrame:
    """Los 224 descriptores: 213 de 2D + 8 BCUT2D recalculados + 11 de 3D."""
    df = df.rename(columns=NOMBRES_CORTOS)[["CID", "SMILES", "Activity"]].copy()

    # SMILES canónico: la misma molécula escrita de dos formas da el mismo texto
    df["canon_smiles"] = df["SMILES"].apply(Chem.CanonSmiles)
    df = df.drop(columns="SMILES")
    mols = [Chem.MolFromSmiles(s) for s in df["canon_smiles"]]
    assert all(m is not None for m in mols), "algún SMILES no se puede leer"

    # --- 2D: los 217 de RDKit, menos los 4 de PartialCharge ---
    t0 = time.time()
    dos_d = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols])
    # PartialCharge da NaN en las moléculas con metales y no se puede arreglar;
    # BCUT2D falla por lo mismo pero sí se arregla (abajo), así que ese se queda.
    dos_d = dos_d.drop(columns=[c for c in dos_d.columns if "PartialCharge" in c])
    print(f"  2D   {dos_d.shape[1]:>3} columnas   {time.time() - t0:>6.0f} s")

    # --- BCUT2D: los 8 de RDKit fallan con metales, se recalculan tolerantes ---
    t0 = time.time()
    dos_d = dos_d.drop(columns=[c for c in dos_d.columns if c.startswith("BCUT2D")])
    bcut = pd.DataFrame([bcut2d_modif(m) for m in mols])
    print(f"  BCUT2D {bcut.shape[1]:>1} columnas   {time.time() - t0:>6.0f} s")

    # --- 3D: 8 confórmeros por molécula, se guarda el de menor energía ---
    t0 = time.time()
    filas3d = []
    for i, m in enumerate(mols, 1):
        filas3d.append(descriptores_3d(m))
        if i % cada == 0 or i == len(mols):
            hechas = time.time() - t0
            print(f"    3D {i:>6,}/{len(mols):,}   {hechas:>6.0f} s"
                  f"   (faltan ~{hechas / i * (len(mols) - i) / 60:>5.1f} min)")
    tres_d = pd.DataFrame(filas3d)
    tags = tres_d.pop("tags_3d")

    salida = pd.concat([df.reset_index(drop=True), dos_d, bcut, tres_d], axis=1)
    salida.insert(3, "tags_3d", tags)          # metadato: cómo salió la geometría
    return salida


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limite", type=int, default=None,
                   help="usar solo las N primeras moléculas (para probar)")
    p.add_argument("--solo-limpieza", action="store_true",
                   help="parar después del notebook 01")
    args = p.parse_args()

    print("1 · limpieza (notebook 01)")
    df = limpiar()
    LIMPIO.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LIMPIO, index=False)
    print(f"  -> {os.path.relpath(LIMPIO, RAIZ)}   {LIMPIO.stat().st_size / 1048576:.1f} MB")
    print(f"  reparto: {dict(df['PUBCHEM_ACTIVITY_OUTCOME'].value_counts())}")

    if args.solo_limpieza:
        return

    if args.limite:
        df = df.head(args.limite)
        print(f"\n  (--limite {args.limite}: solo {len(df)} moléculas)")

    print("\n2 · descriptores (notebook 02)")
    t0 = time.time()
    desc = calcular_descriptores(df)
    DESCRIPTORES.parent.mkdir(parents=True, exist_ok=True)
    desc.to_csv(DESCRIPTORES, index=False)

    n_desc = desc.shape[1] - 4                 # CID, Activity, canon_smiles, tags_3d
    print(f"\n  {desc.shape[0]:,} moléculas x {n_desc} descriptores"
          f"   ({(time.time() - t0) / 60:.1f} min en total)")
    print(f"  NaN: {int(desc.isna().sum().sum())}"
          f"   geometrías fallidas: {int((desc['tags_3d'] == 'embed_failed').sum())}")
    print(f"  -> {os.path.relpath(DESCRIPTORES, RAIZ)}"
          f"   {DESCRIPTORES.stat().st_size / 1048576:.1f} MB")


if __name__ == "__main__":
    main()
