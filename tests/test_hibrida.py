import pytest

from rag_tienda.busqueda import Resultado
from rag_tienda.fragmentos import partir_por_encabezado
from rag_tienda.hibrida import BM25, combinar, separar_codigos, separar_palabras, sumar_codigos

FRAGMENTOS = partir_por_encabezado(
    "g.md",
    "# Garantías\n\n## A\nEl formato es el GAR-2041.\n\n"
    "## B\nEl formato es el GAR-2014.\n\n## C\nEl formato formato formato es largo.",
)


def test_separar_palabras_conserva_los_codigos() -> None:
    assert separar_palabras("¿Qué es el GAR-2041?") == ["gar2041"]
    assert separar_palabras("gar2041") == ["gar2041"]
    assert separar_palabras("Envío de 30 días") == ["envio", "30", "dias"]


def test_bm25_encuentra_el_codigo_exacto() -> None:
    assert [r.fragmento.seccion for r in BM25(FRAGMENTOS).buscar("GAR-2014", 5)] == ["B"]


def test_una_palabra_rara_pesa_mas_que_una_comun() -> None:
    primero = BM25(FRAGMENTOS).buscar("formato GAR-2041", 5)[0]
    assert primero.fragmento.seccion == "A"  # aunque C repite "formato" 3 veces


def test_bm25_sin_coincidencias_no_trae_nada() -> None:
    assert BM25(FRAGMENTOS).buscar("bicicleta", 5) == []


def test_combinar_usa_la_formula_rrf() -> None:
    bm25 = BM25(FRAGMENTOS)
    significado = bm25.buscar("formato", 3)
    palabras = bm25.buscar("GAR-2014", 3)
    lugar_b = [r.fragmento.seccion for r in significado].index("B") + 1
    combinado = combinar([significado, palabras], k=3)
    assert combinado[0].fragmento.seccion == "B"  # el único que sale en las dos listas
    assert combinado[0].puntaje == pytest.approx(1 / (60 + lugar_b) + 1 / 61)
    assert len(combinado) == 3


def test_separar_codigos_ignora_palabras_y_cantidades() -> None:
    assert separar_codigos("Mi LV-1400 marca E2 hace 20 días") == ["lv1400", "e2"]


def test_buscar_con_codigos_solo_cambia_si_hay_codigo() -> None:
    bm25 = BM25(FRAGMENTOS)
    significado = [
        Resultado(fragmento=FRAGMENTOS[i], puntaje=p) for i, p in ((1, 0.70), (0, 0.69), (2, 0.5))
    ]
    sin_codigo = sumar_codigos("¿cuál es el formato?", significado, bm25, k=3)
    assert [r.fragmento.seccion for r in sin_codigo] == ["B", "A", "C"]
    con_codigo = sumar_codigos("¿qué es GAR-2041?", significado, bm25, k=3)
    assert con_codigo[0].fragmento.seccion == "A"
