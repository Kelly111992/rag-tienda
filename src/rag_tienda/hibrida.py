"""Paso 6: sumar la búsqueda por palabras (BM25) a la de significado."""

import math
import re
import unicodedata
from collections import Counter

from rag_tienda.busqueda import Resultado
from rag_tienda.fragmentos import Fragmento

# Palabras tan comunes que solo meten ruido.
VACIAS = set(
    "a al como con cual cuando cuanta cuanto cuantos de del desde el en es esta este hay la las "
    "lo los me mi no o para pero por que se si sin son su sus te un una y ya".split()
)


def separar_palabras(texto: str) -> list[str]:
    normal = unicodedata.normalize("NFD", texto.lower())
    normal = "".join(c for c in normal if unicodedata.category(c) != "Mn")
    # "GAR-2041" es UNA palabra; así también coincide con "GAR2041".
    normal = re.sub(r"\b([a-z]+)-(\d+)\b", r"\1\2", normal)
    return [p for p in re.findall(r"[a-z0-9]+", normal) if p not in VACIAS]


def separar_codigos(texto: str) -> list[str]:
    """Solo lo que mezcla letras y números: GAR-2041, LV-1400, E2."""
    return [p for p in separar_palabras(texto) if re.search(r"[a-z]", p) and re.search(r"\d", p)]


class BM25:
    """Da más puntos si la palabra es rara y aparece en un fragmento corto."""

    K1 = 1.5  # cuánto ayuda repetir una palabra (cada repetición suma menos)
    B = 0.75  # cuánto se castiga a los fragmentos largos

    def __init__(self, fragmentos: list[Fragmento]) -> None:
        self.fragmentos = fragmentos
        self.conteos = [
            Counter(separar_palabras(f"{f.titulo} {f.seccion} {f.texto}")) for f in fragmentos
        ]
        self.largos = [c.total() for c in self.conteos]
        self.largo_medio = sum(self.largos) / len(self.largos)
        self.en_cuantos = Counter(p for c in self.conteos for p in c)

    def puntaje(self, palabras: set[str], i: int) -> float:
        total = 0.0
        for p in palabras:
            veces = self.conteos[i][p]
            if veces:
                n = self.en_cuantos[p]
                rareza = math.log(1 + (len(self.conteos) - n + 0.5) / (n + 0.5))
                largo = 1 - self.B + self.B * self.largos[i] / self.largo_medio
                total += rareza * veces * (self.K1 + 1) / (veces + self.K1 * largo)
        return total

    def buscar(self, pregunta: str, k: int) -> list[Resultado]:
        return self.buscar_palabras(set(separar_palabras(pregunta)), k)

    def buscar_palabras(self, palabras: set[str], k: int) -> list[Resultado]:
        resultados = [
            Resultado(fragmento=f, puntaje=self.puntaje(palabras, i))
            for i, f in enumerate(self.fragmentos)
        ]
        con_puntos = [r for r in resultados if r.puntaje > 0]
        return sorted(con_puntos, key=lambda r: r.puntaje, reverse=True)[:k]


def combinar(listas: list[list[Resultado]], k: int, constante: int = 60) -> list[Resultado]:
    """RRF: suma 1 / (60 + lugar). Usa lugares porque los puntajes no se pueden comparar."""
    puntos: dict[str, float] = {}
    fragmentos: dict[str, Fragmento] = {}
    for lista in listas:
        for lugar, r in enumerate(lista, 1):
            fragmentos[r.fragmento.id] = r.fragmento
            puntos[r.fragmento.id] = puntos.get(r.fragmento.id, 0) + 1 / (constante + lugar)
    ordenados = sorted(puntos, key=lambda i: puntos[i], reverse=True)[:k]
    return [Resultado(fragmento=fragmentos[i], puntaje=puntos[i]) for i in ordenados]


def sumar_codigos(
    pregunta: str, significado: list[Resultado], bm25: BM25, k: int
) -> list[Resultado]:
    """Usa las palabras solo cuando la pregunta trae un código; si no, manda el significado."""
    por_codigo = bm25.buscar_palabras(set(separar_codigos(pregunta)), len(significado))
    if not por_codigo:
        return significado[:k]
    return combinar([significado, por_codigo], k)
