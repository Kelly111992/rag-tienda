"""Compara la búsqueda según el texto que se convierte en embedding.

Uso: uv run --env-file .env python scripts/comparar_modos.py
"""

from typing import get_args

from rag_tienda.busqueda import Modo, buscar, crear_indice, posicion, recall
from rag_tienda.contexto import aplicar, leer_contextos
from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos

embeber = embeber_con_gemini()
fragmentos = aplicar(partir_todos(leer_documentos()), leer_contextos())
preguntas = [p for p in leer_preguntas() if p.fuentes]
modos: tuple[Modo, ...] = get_args(Modo)
lugares: dict[str, dict[Modo, list[int]]] = {p.id: {} for p in preguntas}

print(f"{'Modo':<12}{'recall@1':>10}{'recall@3':>10}{'recall@5':>10}{'MRR':>8}{'difíciles@1':>13}{'difíciles@3':>13}")
for modo in modos:
    indice = crear_indice(fragmentos, embeber, modo)
    r: dict[int, list[float]] = {1: [], 3: [], 5: []}
    dificiles: dict[int, list[float]] = {1: [], 3: []}
    inversos = []
    for p in preguntas:
        correctos = [f"{f.documento}#{f.seccion}" for f in p.fuentes]
        ids = [x.fragmento.id for x in buscar(p.pregunta, indice, embeber, len(fragmentos))]
        lugares[p.id][modo] = [ids.index(c) + 1 for c in correctos]
        inversos.append(1 / (posicion(correctos, ids) or len(ids)))
        for k in r:
            r[k].append(recall(correctos, ids, k))
        if p.nivel == "dificil":
            for k in dificiles:
                dificiles[k].append(recall(correctos, ids, k))
    print(
        f"{modo:<12}"
        + "".join(f"{sum(v) / len(v):>10.0%}" for v in r.values())
        + f"{sum(inversos) / len(inversos):>8.3f}"
        + "".join(f"{sum(v) / len(v):>13.0%}" for v in dificiles.values())
    )

print("\nLugar de los fragmentos correctos, donde algún modo no los puso hasta arriba:")
for p in preguntas:
    if any(max(lugar) > len(p.fuentes) for lugar in lugares[p.id].values()):
        print(f"  {p.id} " + "  ".join(f"{m}={lugares[p.id][m]}" for m in modos) + f"  {p.pregunta}")
