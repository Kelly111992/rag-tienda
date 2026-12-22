"""Paso 2: partir los documentos en fragmentos (chunks)."""

from pydantic import BaseModel


class Fragmento(BaseModel):
    id: str
    documento: str
    titulo: str
    seccion: str
    texto: str
    contexto: str = ""  # se llena en el paso 5


def partir_por_encabezado(documento: str, contenido: str) -> list[Fragmento]:
    """Un fragmento por cada sección "## ", con los datos de dónde salió."""
    titulo = documento
    secciones: list[tuple[str, list[str]]] = [("Introducción", [])]

    for linea in contenido.splitlines():
        if linea.startswith("## "):
            secciones.append((linea[3:].strip(), []))
        elif linea.startswith("# "):
            titulo = linea[2:].strip()
        else:
            secciones[-1][1].append(linea)

    fragmentos = []
    for seccion, lineas in secciones:
        texto = "\n".join(lineas).strip()
        if texto:
            fragmentos.append(
                Fragmento(
                    id=f"{documento}#{seccion}",
                    documento=documento,
                    titulo=titulo,
                    seccion=seccion,
                    texto=texto,
                )
            )
    return fragmentos


def partir_todos(documentos: dict[str, str]) -> list[Fragmento]:
    return [
        fragmento
        for nombre, contenido in documentos.items()
        for fragmento in partir_por_encabezado(nombre, contenido)
    ]


def partir_por_tamano(contenido: str, tamano: int, traslape: int = 0) -> list[str]:
    """La forma ingenua: cortar cada N caracteres. Solo sirve para comparar."""
    if not 0 <= traslape < tamano:
        raise ValueError("el traslape debe ser menor que el tamaño")
    salto = tamano - traslape
    return [contenido[i : i + tamano] for i in range(0, len(contenido), salto)]
