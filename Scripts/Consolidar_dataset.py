"""
Consolidación de un ÚNICO dataset para MACCS y Mordred.
Dos compuestos pertenecen al mismo grupo si comparten vector MACCS idéntico O vector Mordred
idéntico (se encadenan: si A=B por MACCS y B=C por Mordred, A, B y C forman un grupo).
Así, entre los compuestos conservados no queda ningún par con vector idéntico en ninguna
de las dos representaciones.

Entradas (las mismas CSV que ya usas):
  MACCS_CSV   : MACCS_c+g_con_actividad.csv      (smiles_std, MACCS_*, Label_FP2)
  MORDRED_CSV : resultados modelos ML/df_descriptores.csv (smiles_std, descriptores, Label_FP2)
Salidas (en OUT_DIR):
  dataset_consolidado.csv      smiles_std, Label_FP2 (+ grupo y tamaño del grupo)
  compuestos_eliminados.csv    smiles_std, motivo
  informe_consolidacion.json   recuento
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MACCS_CSV = "MACCS_c+g_con_actividad.csv"
MORDRED_CSV = "resultados modelos ML/df_descriptores.csv"
OUT_DIR = "dataset_consolidado"
ID_COL = "smiles_std"
LABEL_COL = "Label_FP2"
IC50_COL = None          
ROUND_MORDRED = 6        


def _claves(matriz):
    """Identificador entero por vector idéntico (determinista)."""
    return pd.factorize(matriz.apply(tuple, axis=1))[0]


def _componentes(listas_de_claves, n):
    filas, cols = [], []
    for claves in listas_de_claves:
        primero = {}
        for i, k in enumerate(claves):
            if k in primero:
                filas.append(primero[k])
                cols.append(i)
            else:
                primero[k] = i
    g = coo_matrix((np.ones(len(filas)), (filas, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def consolidar(maccs_csv=MACCS_CSV, mordred_csv=MORDRED_CSV, out_dir=OUT_DIR,
               id_col=ID_COL, label_col=LABEL_COL, ic50_col=IC50_COL,
               round_mordred=ROUND_MORDRED, guardar=True):
    mac = pd.read_csv(maccs_csv)
    mor = pd.read_csv(mordred_csv, float_precision="round_trip")

    # Mismos compuestos y mismas etiquetas en ambos ficheros
    assert mac[id_col].is_unique and mor[id_col].is_unique, "SMILES duplicados"
    assert set(mac[id_col]) == set(mor[id_col]), "Los compuestos de MACCS y Mordred no coinciden"
    mor = mor.set_index(id_col).loc[mac[id_col]].reset_index()
    assert (mac[label_col].values == mor[label_col].values).all(), "Etiquetas distintas"

    maccs_cols = [c for c in mac.columns if c.startswith("MACCS_")]
    mord_cols = [c for c in mor.columns if c not in (id_col, label_col)]
    assert mor[mord_cols].isna().sum().sum() == 0, "Mordred contiene NaN"

    k_maccs = _claves(mac[maccs_cols])
    k_mord = _claves(mor[mord_cols].round(round_mordred))
    n = len(mac)

    comp = _componentes([k_maccs, k_mord], n)          # grupo = unión de ambas identidades
    d = pd.DataFrame({id_col: mac[id_col].values, "y": mac[label_col].astype(int).values,
                      "grupo": comp, "k_maccs": k_maccs, "k_mord": k_mord})
    if ic50_col:
        d["ic50"] = (mac[ic50_col] if ic50_col in mac.columns else mor[ic50_col]).values

    g = d.groupby("grupo")["y"].agg(n="size", n_act="sum")
    g["n_inact"] = g["n"] - g["n_act"]
    g["etiqueta"] = np.where(g.n_act * 2 > g.n, 1, np.where(g.n_act * 2 < g.n, 0, -1))  # -1 = empate

    conservar, motivos = [], {}
    for gid, r in g.iterrows():
        filas = d[d["grupo"] == gid]
        if r.n == 1:
            conservar.append(filas.index[0])
            continue
        if r.etiqueta == -1:                                   # empate -> se elimina el grupo
            for i in filas.index:
                motivos[i] = "grupo con empate activos/inactivos"
            continue
        cand = filas[filas["y"] == r.etiqueta]                 # representante entre la etiqueta mayoritaria
        if ic50_col:
            rep = (cand["ic50"] - cand["ic50"].median()).abs().idxmin()
        else:
            rep = cand.index[0]
        conservar.append(rep)
        for i in filas.index:
            if i != rep:
                motivos[i] = "consolidado en otra observación del grupo"

    out = d.loc[sorted(conservar), [id_col, "y", "grupo"]].rename(columns={"y": label_col})
    out["tamano_grupo"] = out["grupo"].map(g["n"])
    eliminados = pd.DataFrame({id_col: d.loc[list(motivos), id_col].values, "motivo": list(motivos.values())})

    # --- comprobaciones: no queda ningún vector idéntico en las observaciones conservadas ---
    keep = np.array(sorted(conservar))
    assert len(set(k_maccs[keep])) == len(keep), "Quedan vectores MACCS idénticos"
    assert len(set(k_mord[keep])) == len(keep), "Quedan vectores Mordred idénticos"
    assert set(out[label_col]) <= {0, 1}

    # --- informe (y comparación con los recuentos por separado) ---
    sh_m = pd.Series(k_maccs).value_counts()
    sh_o = pd.Series(k_mord).value_counts()
    multi = g[g.n > 1]
    informe = {
        "n_inicial": int(n),
        "n_final": int(len(out)),
        "n_activos_final": int(out[label_col].sum()),
        "n_inactivos_final": int((out[label_col] == 0).sum()),
        "solo_MACCS_grupos": int((sh_m > 1).sum()),
        "solo_MACCS_compuestos": int(sh_m[sh_m > 1].sum()),
        "solo_Mordred_grupos": int((sh_o > 1).sum()),
        "solo_Mordred_compuestos": int(sh_o[sh_o > 1].sum()),
        "grupos_unidos_MACCS_o_Mordred": int(len(multi)),
        "compuestos_en_esos_grupos": int(multi.n.sum()),
        "grupos_con_etiquetas_contradictorias": int(((multi.n_act > 0) & (multi.n_inact > 0)).sum()),
        "grupos_con_empate_eliminados": int((multi.etiqueta == -1).sum()),
        "compuestos_eliminados_por_empate": int(multi.loc[multi.etiqueta == -1, "n"].sum()),
        "compuestos_retirados_en_total": int(n - len(out)),
    }
    if guardar:
        os.makedirs(out_dir, exist_ok=True)
        out.to_csv(f"{out_dir}/dataset_consolidado.csv", index=False)
        eliminados.to_csv(f"{out_dir}/compuestos_eliminados.csv", index=False)
        with open(f"{out_dir}/informe_consolidacion.json", "w", encoding="utf8") as f:
            json.dump(informe, f, indent=2, ensure_ascii=False)
    return out, eliminados, informe
