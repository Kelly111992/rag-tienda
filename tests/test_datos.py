"""Si las preguntas de prueba están mal, toda medición posterior miente."""

import pytest

from rag_tienda.datos import Pregunta, leer_documentos, leer_preguntas

DOCUMENTOS = leer_documentos()
EXAMEN = leer_preguntas()
NUEVAS = leer_preguntas("preguntas_nuevas.jsonl")
PREGUNTAS = EXAMEN + NUEVAS


def texto_de_seccion(documento: str, seccion: str) -> str:
    for bloque in documento.split("\n## ")[1:]:
        titulo, _, cuerpo = bloque.partition("\n")
        if titulo.strip() == seccion:
            return cuerpo
    raise AssertionError(f"No existe la sección {seccion!r}")


def test_cantidades() -> None:
    assert len(DOCUMENTOS) == 18
    assert len(EXAMEN) == 52
    assert len(NUEVAS) == 24


def test_ids_y_preguntas_no_se_repiten() -> None:
    assert len({p.id for p in PREGUNTAS}) == len(PREGUNTAS)
    assert len({p.pregunta for p in PREGUNTAS}) == len(PREGUNTAS)


@pytest.mark.parametrize("p", PREGUNTAS, ids=lambda p: p.id)
def test_la_evidencia_esta_en_su_seccion(p: Pregunta) -> None:
    for fuente in p.fuentes:
        cuerpo = texto_de_seccion(DOCUMENTOS[fuente.documento], fuente.seccion)
        assert fuente.evidencia in cuerpo


@pytest.mark.parametrize("p", PREGUNTAS, ids=lambda p: p.id)
def test_numero_de_fuentes_segun_el_tipo(p: Pregunta) -> None:
    esperado = {"sin_respuesta": 0, "dos_fuentes": 2}.get(p.tipo, 1)
    assert len(p.fuentes) == esperado


def test_todos_los_documentos_se_usan() -> None:
    usados = {f.documento for p in PREGUNTAS for f in p.fuentes}
    assert usados == set(DOCUMENTOS)
