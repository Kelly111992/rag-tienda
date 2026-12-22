"""¿Cuántas respuestas quedan partidas con cada forma de cortar?

Uso: uv run python scripts/comparar_cortes.py
"""

from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.fragmentos import partir_por_tamano, partir_todos

documentos = leer_documentos()
fuentes = [f for p in leer_preguntas() for f in p.fuentes]


def reportar(nombre: str, cortes: dict[str, list[str]]) -> None:
    rotas = [
        f for f in fuentes if not any(f.evidencia in c for c in cortes[f.documento])
    ]
    todos = [c for lista in cortes.values() for c in lista]
    # Un "## " a media pieza quiere decir que ahí termina un tema y empieza otro.
    mezclados = sum("\n## " in c.strip() for c in todos)
    print(
        f"{nombre:<26} {len(todos):>3} fragmentos | "
        f"{len(rotas)} de {len(fuentes)} respuestas partidas | "
        f"{mezclados} fragmentos mezclan secciones"
    )
    for f in rotas:
        print(f"    partida: {f.documento} > {f.seccion}")


fragmentos = partir_todos(documentos)
reportar(
    "Por encabezado",
    {d: [f.texto for f in fragmentos if f.documento == d] for d in documentos},
)
for tamano, traslape in [(150, 0), (150, 30), (300, 0), (300, 60)]:
    reportar(
        f"Cada {tamano}, traslape {traslape}",
        {d: partir_por_tamano(t, tamano, traslape) for d, t in documentos.items()},
    )

largos = sorted(len(f.texto) for f in fragmentos)
print(f"\nLargo por encabezado: de {largos[0]} a {largos[-1]} caracteres")

print("\nEjemplo, manual de la LV-1400 cada 150 caracteres:")
for i, corte in enumerate(partir_por_tamano(documentos["manual-lavadora-lv1400.md"], 150), 1):
    print(f"  [{i}] {corte!r}")
