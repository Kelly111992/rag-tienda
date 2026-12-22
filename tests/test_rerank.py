from pathlib import Path

import pytest

from rag_tienda.busqueda import Resultado
from rag_tienda.fragmentos import Fragmento
from rag_tienda.rerank import Orden, reordenar
from rag_tienda.respuesta import RespuestaModelo, con_cache


def candidato(n: int) -> Resultado:
    f = Fragmento(id=f"a.md#{n}", documento="a.md", titulo="A", seccion=str(n), texto=f"texto {n}")
    return Resultado(fragmento=f, puntaje=1 - n / 10)


CANDIDATOS = [candidato(n) for n in range(1, 6)]


def orden(*mejores: int, k: int = 3) -> list[str]:
    lista = reordenar("¿?", CANDIDATOS, lambda _: Orden(mejores=list(mejores)), k)
    return [r.fragmento.seccion for r in lista]


def test_sube_los_que_eligio_el_modelo_y_completa_con_el_orden_original() -> None:
    assert orden(4, 2) == ["4", "2", "1"]


def test_sin_elegidos_queda_el_orden_original() -> None:
    assert orden() == ["1", "2", "3"]


def test_ignora_numeros_inventados_y_repetidos() -> None:
    assert orden(99, 0, -1, 5, 5) == ["5", "1", "2"]


def test_no_pierde_ni_duplica_candidatos() -> None:
    assert sorted(orden(3, 1, k=5)) == ["1", "2", "3", "4", "5"]


def test_el_modelo_ve_la_pregunta_y_todos_los_candidatos() -> None:
    vistos: list[str] = []

    def ordenar(mensaje: str) -> Orden:
        vistos.append(mensaje)
        return Orden(mejores=[1])

    reordenar("¿quién viene?", CANDIDATOS, ordenar, 3)
    assert "¿quién viene?" in vistos[0]
    assert all(f"texto {n}" in vistos[0] for n in range(1, 6))


def test_sin_candidatos_no_llama_al_modelo() -> None:
    def ordenar(mensaje: str) -> Orden:
        pytest.fail("no debía llamarse")

    assert reordenar("¿?", [], ordenar, 3) == []


def test_dos_programas_no_se_borran_el_cache(tmp_path: Path) -> None:
    def generar(mensaje: str) -> RespuestaModelo:
        return RespuestaModelo(encontrada=True, respuesta=mensaje, citas=[1])

    archivo = tmp_path / "c.json"
    chat = con_cache(generar, archivo, "v1", RespuestaModelo)
    examen = con_cache(generar, archivo, "v1", RespuestaModelo)
    examen("uno")
    chat("dos")  # abrió el archivo antes de que existiera "uno"

    def no_llamar(mensaje: str) -> RespuestaModelo:
        pytest.fail("ya estaba guardada")

    otra = con_cache(no_llamar, archivo, "v1", RespuestaModelo)
    assert otra("uno").respuesta == "uno" and otra("dos").respuesta == "dos"
