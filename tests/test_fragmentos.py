from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.fragmentos import partir_por_encabezado, partir_todos

EJEMPLO = """# Garantía de bocinas

## Cobertura
Dura 6 meses.

## Qué no cubre
Golpes.
Agua.
"""


def test_un_fragmento_por_seccion_con_su_origen() -> None:
    primero, segundo = partir_por_encabezado("bocinas.md", EJEMPLO)
    assert primero.id == "bocinas.md#Cobertura"
    assert primero.documento == "bocinas.md"
    assert primero.titulo == "Garantía de bocinas"
    assert primero.seccion == "Cobertura"
    assert primero.texto == "Dura 6 meses."
    assert segundo.texto == "Golpes.\nAgua."


def test_no_pierde_el_texto_antes_de_la_primera_seccion() -> None:
    fragmentos = partir_por_encabezado("a.md", "# A\n\nAviso inicial.\n\n## B\nTexto.")
    assert [(f.seccion, f.texto) for f in fragmentos] == [
        ("Introducción", "Aviso inicial."),
        ("B", "Texto."),
    ]


def test_ignora_secciones_vacias() -> None:
    fragmentos = partir_por_encabezado("a.md", "# A\n\n## Vacía\n\n## B\nTexto.")
    assert [f.seccion for f in fragmentos] == ["B"]


def test_documentos_reales() -> None:
    fragmentos = partir_todos(leer_documentos())
    assert len(fragmentos) == 72
    assert len({f.id for f in fragmentos}) == 72
    # Si esto falla, ya hay una sección larga y toca subdividirla.
    assert max(len(f.texto) for f in fragmentos) <= 1000


def test_cada_respuesta_queda_completa_en_un_fragmento() -> None:
    por_id = {f.id: f for f in partir_todos(leer_documentos())}
    for pregunta in leer_preguntas():
        for fuente in pregunta.fuentes:
            fragmento = por_id[f"{fuente.documento}#{fuente.seccion}"]
            assert fuente.evidencia in fragmento.texto
