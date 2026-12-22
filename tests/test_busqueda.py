"""Pruebas sin internet: un "embedding" falso que solo cuenta palabras."""

from pathlib import Path

import pytest

from rag_tienda.busqueda import buscar, coseno, crear_indice, posicion, recall
from rag_tienda.embeddings import con_cache
from rag_tienda.fragmentos import partir_por_encabezado

VOCABULARIO = ["envío", "costo", "puntos"]
DOCUMENTO = "# T\n\n## A\nenvío costo\n\n## B\npuntos\n\n## C\nenvío"


def embeber_falso(texto: str) -> list[float]:
    return [float(texto.count(palabra)) for palabra in VOCABULARIO]


def test_coseno() -> None:
    assert coseno([1, 0], [2, 0]) == pytest.approx(1)  # misma dirección
    assert coseno([1, 0], [0, 3]) == pytest.approx(0)  # nada que ver
    assert coseno([1, 0], [-1, 0]) == pytest.approx(-1)  # opuestos
    assert coseno([0, 0], [1, 0]) == 0


def test_coseno_rechaza_tamanos_distintos() -> None:
    with pytest.raises(ValueError):
        coseno([1], [1, 2])


def test_buscar_ordena_de_mas_a_menos_parecido() -> None:
    indice = crear_indice(partir_por_encabezado("t.md", DOCUMENTO), embeber_falso)
    resultados = buscar("costo de envío", indice, embeber_falso, k=2)
    assert [r.fragmento.seccion for r in resultados] == ["A", "C"]
    assert resultados[0].puntaje > resultados[1].puntaje


def test_recall_y_posicion() -> None:
    encontrados = ["x", "b", "a"]
    assert recall(["a", "b"], encontrados, k=2) == 0.5
    assert recall(["a", "b"], encontrados, k=3) == 1
    assert posicion(["a", "b"], encontrados) == 2
    assert posicion(["z"], encontrados) is None


def test_cache_no_vuelve_a_pedir_lo_mismo(tmp_path: Path) -> None:
    pedidos: list[str] = []

    def contar(texto: str) -> list[float]:
        pedidos.append(texto)
        return [1.0]

    archivo = tmp_path / "cache.json"
    assert con_cache(contar, archivo, "m1")("hola") == [1.0]
    assert con_cache(contar, archivo, "m1")("hola") == [1.0]  # se lee del disco
    assert len(pedidos) == 1
    con_cache(contar, archivo, "m2")("hola")  # otro modelo: no se reutiliza
    assert len(pedidos) == 2
