FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/

# api.py computes ROOT = Path(__file__).parents[2], which must be /app, so the package
# is imported from /app/src and not installed into site-packages. The MCP server subprocess
# inherits PYTHONPATH, so it finds the package too.
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

# Never run as root in the container.
RUN useradd --create-home --uid 10001 app
# The correction memory is the one file the app writes; /app/state is its volume in compose.
RUN mkdir -p /app/state && chown app /app/state
ENV KNOWLEDGE_PATH=/app/state/knowledge.db
USER app

EXPOSE 8000

# Cloud Run gives the port in PORT. `exec` makes uvicorn process 1, so it receives SIGTERM.
CMD ["sh", "-c", "exec uvicorn analyst_agent.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
