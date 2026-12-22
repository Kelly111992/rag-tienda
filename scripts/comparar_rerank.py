"""Compara la búsqueda sola contra la búsqueda reordenada por Gemini.

Uso: uv run --env-file .env python scripts/comparar_rerank.py
"""

from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

from rag_tienda.busqueda import MODO, buscar, crear_indice, posicion, recall
from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos
from rag_tienda.rerank import CANDIDATOS, ordenar_con_gemini, reordenar

embeber = embeber_con_gemini()
ordenar = ordenar_con_gemini()
fragmentos = partir_todos(leer_documentos())
indice = crear_indice(fragmentos, embeber, MODO)
examen = [p for p in leer_preguntas() if p.fuentes]
nuevas = [p for p in leer_preguntas("preguntas_nuevas.jsonl") if p.fuentes]
casos = [
    (p.id, p.pregunta, [f"{f.documento}#{f.seccion}" for f in p.fuentes]) for p in examen + nuevas
]
assert {c for _, _, cs in casos for c in cs} <= {f.id for f in fragmentos}
antes = [buscar(q, indice, embeber, CANDIDATOS) for _, q, _ in casos]


def medir(i: int) -> tuple[list[str], float] | Exception:
    inicio = perf_counter()
    try:
        lista = reordenar(casos[i][1], antes[i], ordenar, CANDIDATOS)
    except Exception as error:
        return error
    return [r.fragmento.id for r in lista], perf_counter() - inicio


with ThreadPoolExecutor(max_workers=4) as grupo:
    medidas = list(grupo.map(medir, range(len(casos))))
errores = [m for m in medidas if isinstance(m, Exception)]
if errores:
    raise SystemExit(f"Faltaron {len(errores)}; vuelve a correrlo. {str(errores[0])[:150]}")
listas = {
    "sin rerank": [[r.fragmento.id for r in a] for a in antes],
    "con rerank": [m[0] for m in medidas if not isinstance(m, Exception)],
}

for titulo, inicio, fin in (("Examen", 0, len(examen)), ("Nuevas", len(examen), len(casos))):
    print(f"{titulo} ({fin - inicio})  recall@1  recall@3  recall@20    MRR")
    for nombre, ids in listas.items():
        pares = [(casos[i][2], ids[i]) for i in range(inicio, fin)]
        print(f"  {nombre:<11}", end="")
        for k in (1, 3, CANDIDATOS):
            print(f"{sum(recall(c, e, k) for c, e in pares) / len(pares):>9.0%}", end=" ")
        print(f"{sum(1 / (posicion(c, e) or 999) for c, e in pares) / len(pares):>8.3f}")

print("\nPreguntas donde cambió el lugar del fragmento correcto:")
for i, (nombre, q, correctos) in enumerate(casos):
    a, d = ([e[i].index(c) + 1 if c in e[i] else None for c in correctos] for e in listas.values())
    if a != d:
        print(f"  {nombre} {a} -> {d}  {q}")
tiempos = [m[1] for m in medidas if not isinstance(m, Exception) and m[1] > 0.05]
if tiempos:
    print(f"\nTiempo extra por pregunta: {median(tiempos):.1f} s (mediana de {len(tiempos)})")
