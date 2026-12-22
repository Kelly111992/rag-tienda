"""Mide la búsqueda con las preguntas que sí tienen respuesta.

Uso: uv run --env-file .env python scripts/evaluar_busqueda.py
"""

from collections import defaultdict

from rag_tienda.busqueda import MODO, buscar, crear_indice, posicion, recall
from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos

CORTES = (1, 3, 5)

embeber = embeber_con_gemini()
fragmentos = partir_todos(leer_documentos())
indice = crear_indice(fragmentos, embeber, MODO)
preguntas = [p for p in leer_preguntas() if p.fuentes]

por_tipo: dict[str, list[dict[int, float]]] = defaultdict(list)
por_nivel: dict[str, list[dict[int, float]]] = defaultdict(list)
inversos: list[float] = []
fallas: list[str] = []

for p in preguntas:
    correctos = [f"{f.documento}#{f.seccion}" for f in p.fuentes]
    resultados = buscar(p.pregunta, indice, embeber, k=len(fragmentos))
    ids = [r.fragmento.id for r in resultados]
    lugar = posicion(correctos, ids)
    inversos.append(1 / lugar if lugar else 0)
    medida = {k: recall(correctos, ids, k) for k in CORTES}
    por_tipo[p.tipo].append(medida)
    por_nivel[p.nivel].append(medida)
    if medida[3] < 1:
        fallas.append(
            f"{p.id} {p.pregunta}\n"
            f"    trajo primero: {ids[0]} ({resultados[0].puntaje:.3f})\n"
            f"    lugar de cada correcto: {[ids.index(c) + 1 for c in correctos]}"
        )

print(f"{'Tipo':<16}{'n':>3}" + "".join(f"{f'recall@{k}':>11}" for k in CORTES))
todas = [m for medidas in por_tipo.values() for m in medidas]
for tipo, medidas in [*por_tipo.items(), *por_nivel.items(), ("TOTAL", todas)]:
    promedios = [sum(m[k] for m in medidas) / len(medidas) for k in CORTES]
    print(f"{tipo:<16}{len(medidas):>3}" + "".join(f"{x:>11.0%}" for x in promedios))
print(f"\nMRR: {sum(inversos) / len(inversos):.3f}")
print(f"\nPreguntas con un fragmento correcto fuera de los primeros 3: {len(fallas)}")
print("\n".join(fallas))
