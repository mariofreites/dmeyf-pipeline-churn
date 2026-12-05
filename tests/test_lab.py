"""Reglas del laboratorio que no se pueden romper. No necesitan datos ni un bootstrap previo."""
import numpy as np
import pytest

from churn import lab

BASE = {"nombre": "x", "tipo": "crudo", "semillas": [1]}


def exp(**kw):
    return lab.normalizar({**BASE, "ventana_meses": 3, **kw})


def test_no_usa_meses_posteriores_a_201910():
    with pytest.raises(lab.ErrorLab, match="posterior a 201910"):
        exp(meses_evaluacion=[201910, 201911])
    with pytest.raises(lab.ErrorLab, match="posterior a 201910"):
        lab.normalizar({**BASE, "meses_train": [201903, 201911], "meses_evaluacion": [201910]})
    with pytest.raises(lab.ErrorLab, match="posterior a 201910"):
        exp(meses_evaluacion=[202001])


@pytest.mark.parametrize("v", [7, 9, 12])
def test_no_hay_ventanas_de_mas_de_6_meses(v):
    with pytest.raises(lab.ErrorLab, match="ventana_meses"):
        exp(ventana_meses=v)


def test_meses_train_fijos_respetan_el_hueco_de_2_meses():
    with pytest.raises(lab.ErrorLab, match="hueco"):
        lab.normalizar({**BASE, "meses_train": [201903, 201907], "meses_evaluacion": [201908]})
    lab.normalizar({**BASE, "meses_train": [201903, 201906], "meses_evaluacion": [201908]})  # justo


def test_ventana_o_meses_train_pero_no_los_dos_ni_ninguno():
    with pytest.raises(lab.ErrorLab):
        lab.normalizar({**BASE})
    with pytest.raises(lab.ErrorLab):
        lab.normalizar({**BASE, "ventana_meses": 3, "meses_train": [201903]})


def test_campos_desconocidos_cortan():
    with pytest.raises(lab.ErrorLab, match="desconocidos"):
        exp(ventana=3)


def test_entrenamiento_solo_con_meses_etiquetados_y_desde_201903():
    e = exp(ventana_meses=6)
    for t in lab.EVAL_DEFECTO:
        mt = lab.meses_entrenamiento(e, t)
        assert max(mt) == lab.sumar(t, -2) and min(mt) >= 201903 and len(mt) <= 6
    assert lab.meses_entrenamiento(e, 201910) == [201903, 201904, 201905, 201906, 201907, 201908]
    assert lab.meses_entrenamiento(e, 201906) == [201903, 201904]


def test_la_curva_se_calcula_con_el_modelo_de_t_menos_2():
    e = exp(ventana_meses=3)
    # el modelo que puntuó t-2 se entrenó con meses <= t-4, no con los de t
    assert lab.meses_entrenamiento_curva(e, 201910) == [201904, 201905, 201906]
    assert max(lab.meses_entrenamiento_curva(e, 201910)) == lab.sumar(201910, -4)
    assert lab.meses_entrenamiento_curva(e, 201906) is None   # t-4 = 201902: no hay meses con lags
    assert lab.meses_entrenamiento_curva(e, 201907) == [201903]


def test_curva_con_entrenamiento_fijo_solo_si_no_vio_t_menos_2():
    e = lab.normalizar({**BASE, "meses_train": [201903, 201904, 201905, 201906], "meses_evaluacion": [201910]})
    assert lab.meses_entrenamiento_curva(e, 201910) == [201903, 201904, 201905, 201906]  # 201906 <= t-4
    assert lab.meses_entrenamiento_curva(e, 201909) is None  # el modelo vio 201906 > t-4 = 201905


def test_corte_de_la_curva_cae_cerca_del_punto_de_equilibrio():
    # la tasa de bajas baja de 12 % a 0 con el score; la ganancia marginal es 0 cuando la tasa es ~2,5 % (en i ~ 4750 de 6000)
    rng = np.random.default_rng(0)
    n = 6000
    prob = np.linspace(1, 0, n)
    baja2 = rng.random(n) < np.linspace(0.12, 0.0, n)
    k = lab.corte_de_la_curva(baja2, prob)
    assert abs(k - 4750) < 900
