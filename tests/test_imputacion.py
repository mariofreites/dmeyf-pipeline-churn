"""Variables rotas del mes PUNTUADO: para predecir se imputan con el mes anterior del cliente; para entrenar quedan vacías.
Usan el histórico chico de test_historia (no necesitan la base)."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from churn import datos
from churn.config import rango
from test_historia import armar_historia

COLS = ["v", "mmonto"]


def preparar(tmp_path, monkeypatch, anuladas, ranking=False):
    monkeypatch.setattr(datos.P, "historia", tmp_path / "historia")
    monkeypatch.setattr(datos.P, "variables", tmp_path / "variables")
    armar_historia(tmp_path / "historia")
    disp = set(datos.meses_historia())
    tipo = "rank" if ranking else "crudo"
    for m in rango(201903, 201907):
        t = datos._variables_mes(m, COLS, ranking, anuladas, disp, {}, COLS, {})
        (tmp_path / "variables" / tipo).mkdir(parents=True, exist_ok=True)
        pq.write_table(t, tmp_path / "variables" / tipo / f"{m}.parquet")
        datos._escribir_prediccion(m, tipo, COLS, ranking, anuladas, disp, COLS)
    return tipo


def leer(tipo, mes, prediccion):
    ids, X, f = datos.cargar_variables(tipo, [mes], prediccion=prediccion)
    return pd.DataFrame(X, columns=f, index=ids["numero_de_cliente"])


def test_rota_se_imputa_solo_para_predecir(tmp_path, monkeypatch):
    tipo = preparar(tmp_path, monkeypatch, {201907: {"v"}})
    entrenar, predecir = leer(tipo, 201907, False), leer(tipo, 201907, True)
    # para entrenar: la rota queda vacía (como antes)
    assert entrenar["v"].isna().all()
    # para predecir: el valor del cliente en 201906 (1 -> 6, 2 -> 2, 3 -> 4) y delta1 = 0
    assert predecir.loc[1, "v"] == 6 and predecir.loc[2, "v"] == 2 and predecir.loc[3, "v"] == 4
    assert (predecir["v_delta1"] == 0).all() and (predecir["v_lag1"] == entrenar["v_lag1"]).all()
    # la historia sale del valor imputado: cliente 1 = 2..6 + 6
    assert predecir.loc[1, "v_max6"] == 6 and predecir.loc[1, "v_relc1"] == 0
    # lo que no deriva de la rota es idéntico
    otras = [c for c in entrenar.columns if not c.startswith("v")]
    assert np.allclose(entrenar[otras], predecir[otras], equal_nan=True)


def test_mes_sin_rotas_no_tiene_version_de_prediccion(tmp_path, monkeypatch):
    tipo = preparar(tmp_path, monkeypatch, {201907: {"v"}})
    assert not (datos.carpeta_prediccion(tipo) / "201906.parquet").exists()
    assert np.allclose(leer(tipo, 201906, False), leer(tipo, 201906, True), equal_nan=True)


def test_rota_tambien_el_mes_anterior_queda_vacia(tmp_path, monkeypatch):
    tipo = preparar(tmp_path, monkeypatch, {201906: {"v"}, 201907: {"v"}})
    assert leer(tipo, 201907, True)["v"].isna().all()


def test_monto_rankeado_toma_el_rank_del_mes_anterior(tmp_path, monkeypatch):
    tipo = preparar(tmp_path, monkeypatch, {201907: {"mmonto"}}, ranking=True)
    predecir, previo = leer(tipo, 201907, True), leer(tipo, 201906, False)
    assert np.allclose(predecir["mmonto"], previo.loc[predecir.index, "mmonto"])


def test_borrar_desde_borra_la_version_de_prediccion(tmp_path, monkeypatch):
    tipo = preparar(tmp_path, monkeypatch, {201907: {"v"}})
    assert (datos.carpeta_prediccion(tipo) / "201907.parquet").exists()
    datos.borrar_desde(201907)
    assert not (datos.carpeta_prediccion(tipo) / "201907.parquet").exists()
