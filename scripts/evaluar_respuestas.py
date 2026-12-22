"""Contesta las preguntas del examen y las califica con reglas simples.

Uso: uv run --env-file .env python scripts/evaluar_respuestas.py [cuántos] [--rerank] [--nuevas]
Ejemplos: sin nada = 3 fragmentos; "10" = 10 fragmentos; "3 --rerank" = 3 reordenados.
Con --nuevas usa datos/preguntas_nuevas.jsonl en vez del examen.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

from rag_tienda.busqueda import MODO, buscar, crear_indice
from rag_tienda.datos import Pregunta, leer_documentos, leer_preguntas
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos
from rag_tienda.rerank import CANDIDATOS, ordenar_con_gemini, reordenar
from rag_tienda.respuesta import MODELO, Respuesta, calificar, generar_con_gemini, responder

RERANK = "--rerank" in sys.argv
ARCHIVO = "preguntas_nuevas.jsonl" if "--nuevas" in sys.argv else "preguntas.jsonl"
K = next((int(a) for a in sys.argv[1:] if a.isdigit()), 3)

embeber = embeber_con_gemini()
generar = generar_con_gemini()
ordenar = ordenar_con_gemini()
indice = crear_indice(partir_todos(leer_documentos()), embeber, MODO)
preguntas = leer_preguntas(ARCHIVO)
# La búsqueda va en orden (escribe la caché); solo Gemini corre en paralelo.
encontrados = [buscar(p.pregunta, indice, embeber, CANDIDATOS if RERANK else K) for p in preguntas]


def contestar(i: int) -> Respuesta | Exception:
    try:
        pregunta, lista = preguntas[i].pregunta, encontrados[i]
        if RERANK:
            lista = reordenar(pregunta, lista, ordenar, K)
        return responder(pregunta, lista, generar)
    except Exception as error:  # una falla de red no debe tirar toda la medición
        return error


with ThreadPoolExecutor(max_workers=4) as grupo:
    respuestas = list(grupo.map(contestar, range(len(preguntas))))


def mostrar(p: Pregunta, r: Respuesta | Exception) -> bool | None:
    if isinstance(r, Exception):
        print(f"[ERROR] {p.id} {p.pregunta}\n    {str(r)[:150]}")
        return None
    problemas = calificar(p, r)
    print(f"[{'MAL' if problemas else 'bien'}] {p.id} {p.pregunta}\n    {r.respuesta}")
    if r.citas:
        print(f"    citas: {', '.join(r.citas)}")
    if problemas:
        print(f"    PROBLEMA: {'; '.join(problemas)}")
    return not problemas


notas = [mostrar(p, r) for p, r in zip(preguntas, respuestas)]
print(f"\nModelo: {MODELO}, {K} fragmentos por pregunta{', reordenados' if RERANK else ''}")
for nombre, nivel, hay in (
    ("Básicas con respuesta", "basico", True),
    ("Básicas sin respuesta", "basico", False),
    ("Difíciles con respuesta", "dificil", True),
    ("Difíciles sin respuesta", "dificil", False),
):
    grupo_notas = [
        n for p, n in zip(preguntas, notas) if p.nivel == nivel and bool(p.fuentes) == hay
    ]
    if grupo_notas:
        print(f"{nombre}: {grupo_notas.count(True)} de {len(grupo_notas)} bien")
print(f"Sin contestar por error del servicio: {notas.count(None)}")
