# syntax=docker/dockerfile:1

# Stage 1: Build the native Rust OpenStreetMap PBF shard compiler
FROM rust:1.85-slim-bookworm AS rust-builder
WORKDIR /build/rust/routekey-compile
COPY rust/routekey-compile/Cargo.toml rust/routekey-compile/Cargo.lock ./
COPY rust/routekey-compile/src ./src
RUN cargo build --release --locked

# Stage 2: Python runtime with ffmpeg + compiled Rust PBF shard compiler
FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      libgl1 \
      libglib2.0-0 \
      libgomp1 \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE run.py ./
COPY routekey ./routekey
COPY --from=rust-builder /build/rust/routekey-compile/target/release/routekey-compile /app/rust/routekey-compile/target/release/routekey-compile

# Default image installs the lean CPU package; pass --build-arg INSTALL_EXTRAS=neural for PyTorch/StreetCLIP
ARG INSTALL_EXTRAS=""
RUN pip install --no-cache-dir --upgrade pip && \
    if [ -n "$INSTALL_EXTRAS" ]; then \
      pip install --no-cache-dir ".[$INSTALL_EXTRAS]"; \
    else \
      pip install --no-cache-dir .; \
    fi

VOLUME ["/app/cache"]
EXPOSE 8780
ENTRYPOINT ["routekey"]
CMD ["--host", "0.0.0.0", "--port", "8780"]
