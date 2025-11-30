# Start with the official PostGIS image (Debian-based)
FROM postgis/postgis:16-3.4

# Install build dependencies for pgvector
# Keep build tools until after pgvector is installed
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    git \
    postgresql-server-dev-16 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Clone and install pgvector
# LLVM bitcode generation is optional - build succeeds even if LLVM fails
RUN cd /tmp && \
    git clone --branch v0.7.0 https://github.com/pgvector/pgvector.git && \
    cd pgvector && \
    PG_CONFIG=/usr/lib/postgresql/16/bin/pg_config make || true && \
    export PG_CONFIG=/usr/lib/postgresql/16/bin/pg_config && \
    PKGLIBDIR=$($PG_CONFIG --pkglibdir) && \
    SHAREDIR=$($PG_CONFIG --sharedir) && \
    install -D vector.so $PKGLIBDIR/vector.so && \
    mkdir -p $SHAREDIR/extension && \
    (cp sql/*.sql $SHAREDIR/extension/ 2>/dev/null || true) && \
    (cp sql/*.control $SHAREDIR/extension/ 2>/dev/null || true) && \
    cd / && \
    rm -rf /tmp/pgvector

# Clean up build dependencies to keep image small
RUN apt-get remove -y build-essential git postgresql-server-dev-16 && \
    apt-get autoremove -y && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*