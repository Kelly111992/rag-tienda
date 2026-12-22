"""El paquete lleva los documentos ya convertidos: si alguien cambia uno, hay que regenerarlos."""

import json
from pathlib import Path

import pytest

from rag_tienda.busqueda import MODO, preparar_documento
from rag_tienda.datos import leer_documentos
from rag_tienda.embeddings import DIMENSIONES, GUARDADOS, clave, con_cache
from rag_tienda.fragmentos import partir_todos


def test_estan_todos_los_documentos_y_ninguno_viejo() -> None:
    guardados = json.loads(GUARDADOS.read_text())
    actuales = {clave(preparar_documento(f, MODO)) for f in partir_todos(leer_documentos())}
    assert set(guardados) == actuales, "corre scripts/guardar_embeddings.py"
    assert {len(v) for v in guardados.values()} == {DIMENSIONES}


def test_lo_guardado_no_se_vuelve_a_pedir(tmp_path: Path) -> None:
    def no_pedir(texto: str) -> list[float]:
        pytest.fail(f"pidió de nuevo: {texto}")

    base = tmp_path / "base.json"
    base.write_text(json.dumps({clave("hola"): [1.0]}))
    embeber = con_cache(no_pedir, tmp_path / "cache.json", base=base)
    assert embeber("hola") == [1.0]
