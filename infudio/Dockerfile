FROM python:3.11-slim

# System deps: only libsndfile is needed at runtime for wav handling.
# Build tools are only required at build time to compile any wheels that
# don't ship prebuilt binaries, so we use a multi-stage build to keep the
# final image lean.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only what's needed to run (no tests, no dev deps).
COPY pyproject.toml README.md ./
COPY infudio ./infudio

RUN pip install --no-cache-dir .

# Run as a non-root user for security.
RUN useradd --create-home --uid 1000 infudio
USER infudio

VOLUME /data
WORKDIR /data

ENTRYPOINT ["infudio"]
CMD ["--help"]
