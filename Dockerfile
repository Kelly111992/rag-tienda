# La receta del paquete: qué lleva adentro y cómo se enciende.

# 1. Una computadora mínima con Python (la versión exacta, por su código).
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1

# 2. Las librerías. Van antes que el código: si solo cambias código, este paso no se repite.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 3. Tu código y los documentos. La llave NO va aquí: se da al encender.
COPY src ./src
COPY scripts/api.py ./scripts/api.py
COPY datos/documentos ./datos/documentos
COPY datos/embeddings_documentos.json ./datos/
RUN uv sync --locked --no-dev

# 4. Corre con un usuario sin permisos de administrador; solo puede escribir en datos/.
RUN useradd --no-create-home asistente && chown asistente datos
USER asistente

# 5. Cómo se enciende. 0.0.0.0 = acepta llamadas de fuera del paquete.
ENV HOST=0.0.0.0 PORT=8080
CMD [".venv/bin/python", "scripts/api.py"]
