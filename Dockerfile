FROM ghcr.io/astral-sh/uv:0.14.0-python3.14-trixie-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.14-slim-trixie
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH
RUN useradd --create-home app
USER app
WORKDIR /home/app
EXPOSE 8000
CMD ["hybridrag", "serve", "--host", "0.0.0.0"]
