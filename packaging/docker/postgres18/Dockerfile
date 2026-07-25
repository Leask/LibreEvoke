FROM postgres:18 AS build

ARG ONNXRUNTIME_VERSION

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        curl \
        libicu-dev \
        make \
        pkg-config \
        postgresql-server-dev-18 \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/install_onnxruntime_c.sh /usr/local/bin/install-onnxruntime-c
COPY packaging/onnxruntime.sha256 \
    /usr/local/share/ii42/onnxruntime.sha256

RUN test -n "${ONNXRUNTIME_VERSION}" \
    && /usr/local/bin/install-onnxruntime-c \
        --version "${ONNXRUNTIME_VERSION}" \
        --prefix /usr/local

WORKDIR /src

COPY Makefile CMakeLists.txt ii42.control README.md ./
COPY src ./src
COPY sql ./sql

RUN make clean PG_CONFIG=/usr/bin/pg_config \
    && PKG_CONFIG_PATH=/usr/local/lib/pkgconfig \
        make II42_ENABLE_ONNXRUNTIME=1 PG_CONFIG=/usr/bin/pg_config \
    && PKG_CONFIG_PATH=/usr/local/lib/pkgconfig \
        make install II42_ENABLE_ONNXRUNTIME=1 \
        DESTDIR=/tmp/ii42-stage \
        PG_CONFIG=/usr/bin/pg_config

FROM postgres:18

ARG II42_VERSION
ARG ONNXRUNTIME_VERSION
ARG II42_GIT_COMMIT
ARG II42_GIT_TREE_STATE

LABEL org.opencontainers.image.title='ii42 PostgreSQL 18'
LABEL org.opencontainers.image.description='PostgreSQL 18 image with ii42 preinstalled'
LABEL org.opencontainers.image.version="${II42_VERSION}"
LABEL org.opencontainers.image.source='https://github.com/Intelligent-Internet/II-42-dev'
LABEL org.opencontainers.image.revision="${II42_GIT_COMMIT}"
LABEL org.opencontainers.image.onnxruntime.version="${ONNXRUNTIME_VERSION}"
LABEL io.ii42.git-tree-state="${II42_GIT_TREE_STATE}"

COPY --from=build /tmp/ii42-stage/ /
COPY --from=build /usr/local/lib/ /usr/local/lib/
COPY --from=build /usr/local/share/licenses/onnxruntime/ \
    /usr/local/share/licenses/onnxruntime/
COPY packaging/docker/postgres18/initdb/010-create-ii42.sh \
    /docker-entrypoint-initdb.d/010-create-ii42.sh

RUN mkdir -p /var/run/postgresql \
    && printf '%s\n' '/usr/local/lib' \
        > /etc/ld.so.conf.d/onnxruntime.conf \
    && ldconfig \
    && chown postgres:postgres /var/run/postgresql \
    && chmod 3775 /var/run/postgresql \
    && chmod 0755 /docker-entrypoint-initdb.d/010-create-ii42.sh
