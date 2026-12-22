"""Compara buscar por significado, por palabras, con las dos y con palabras solo para códigos.

Uso: uv run --env-file .env python scripts/comparar_busquedas.py
"""

from rag_tienda.busqueda import MODO, buscar, crear_indice, posicion, recall
from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos
from rag_tienda.hibrida import BM25, combinar, sumar_codigos

CANDIDATOS = 20

embeber = embeber_con_gemini()
fragmentos = partir_todos(leer_documentos())
indice = crear_indice(fragmentos, embeber, MODO)
bm25 = BM25(fragmentos)
preguntas = [p for p in leer_preguntas() if p.fuentes]
nombres = ("significado", "palabras", "hibrida", "codigos")
ids: dict[str, list[list[str]]] = {n: [] for n in nombres}
for p in preguntas:
    significado = buscar(p.pregunta, indice, embeber, CANDIDATOS)
    palabras = bm25.buscar(p.pregunta, CANDIDATOS)
    listas = (
        significado,
        palabras,
        combinar([significado, palabras], CANDIDATOS),
        sumar_codigos(p.pregunta, significado, bm25, CANDIDATOS),
    )
    for nombre, lista in zip(nombres, listas):
        ids[nombre].append([r.fragmento.id for r in lista])

correctos = [[f"{f.documento}#{f.seccion}" for f in p.fuentes] for p in preguntas]
tipos = list(dict.fromkeys(p.tipo for p in preguntas))
print(f"{'Búsqueda':<13}{'recall@1':>9}{'recall@3':>9}{'recall@5':>9}{'MRR':>7}  | recall@1 por tipo")
for nombre in nombres:
    pares = list(zip(correctos, ids[nombre]))
    print(f"{nombre:<13}", end="")
    for k in (1, 3, 5):
        print(f"{sum(recall(c, e, k) for c, e in pares) / len(pares):>9.0%}", end="")
    inversos = [1 / lugar if (lugar := posicion(c, e)) else 0 for c, e in pares]
    print(f"{sum(inversos) / len(inversos):>7.3f}  |", end="")
    for tipo in tipos:
        notas = [recall(c, e, 1) for p, (c, e) in zip(preguntas, pares) if p.tipo == tipo]
        print(f" {tipo} {sum(notas) / len(notas):.0%}", end="")
    print()

print("\nLugares de los correctos donde alguna no los puso hasta arriba (- = no lo trajo):")
for i, p in enumerate(preguntas):
    lugares = {
        n: [ids[n][i].index(c) + 1 if c in ids[n][i] else None for c in correctos[i]]
        for n in nombres
    }
    if any(x is None or x > len(p.fuentes) for v in lugares.values() for x in v):
        detalle = "  ".join(f"{n}={','.join(str(x or '-') for x in v)}" for n, v in lugares.items())
        print(f"  {p.id} {detalle}  {p.pregunta}")
