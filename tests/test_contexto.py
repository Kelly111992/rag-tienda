import pytest

from rag_tienda.busqueda import preparar_documento
from rag_tienda.contexto import ContextoSeccion, aplicar, leer_contextos, revisar
from rag_tienda.datos import leer_documentos
from rag_tienda.fragmentos import partir_por_encabezado, partir_todos

DOCUMENTO = "# Manual LV-9\n\n## Errores\nE1: tapa abierta.\n\n## Limpieza\nCada 30 días."
FRAGMENTOS = partir_por_encabezado("lv9.md", DOCUMENTO)
BUENOS = [
    ContextoSeccion(seccion="Errores", contexto="Códigos de la LV-9."),
    ContextoSeccion(seccion="Limpieza", contexto="Limpieza de la LV-9."),
]


def test_los_tres_modos_de_preparar_el_texto() -> None:
    f = aplicar(FRAGMENTOS, {"lv9.md#Errores": "Códigos de la LV-9."})[0]
    assert preparar_documento(f, "solo_texto") == "title: none | text: E1: tapa abierta."
    assert preparar_documento(f, "titulo") == "title: Manual LV-9 > Errores | text: E1: tapa abierta."
    assert preparar_documento(f, "contexto") == (
        "title: none | text: Códigos de la LV-9.\nE1: tapa abierta."
    )


def test_modo_contexto_exige_que_exista() -> None:
    with pytest.raises(ValueError):
        preparar_documento(FRAGMENTOS[0], "contexto")


def test_revisar_acepta_lo_bueno() -> None:
    assert revisar(DOCUMENTO, FRAGMENTOS, BUENOS) == {
        "lv9.md#Errores": "Códigos de la LV-9.",
        "lv9.md#Limpieza": "Limpieza de la LV-9.",
    }


def test_revisar_rechaza_secciones_que_faltan() -> None:
    with pytest.raises(ValueError, match="secciones"):
        revisar(DOCUMENTO, FRAGMENTOS, BUENOS[:1])


def test_revisar_rechaza_numeros_inventados() -> None:
    malo = ContextoSeccion(seccion="Limpieza", contexto="Se limpia cada 45 días.")
    with pytest.raises(ValueError, match="45"):
        revisar(DOCUMENTO, FRAGMENTOS, [BUENOS[0], malo])


def test_contextos_guardados_cubren_todos_los_fragmentos() -> None:
    fragmentos = partir_todos(leer_documentos())
    contextos = leer_contextos()
    assert set(contextos) == {f.id for f in fragmentos}
    assert all(0 < len(c) <= 300 for c in contextos.values())
