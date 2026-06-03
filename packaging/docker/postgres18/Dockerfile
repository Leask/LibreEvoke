FROM postgres:18 AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        clang \
        libicu-dev \
        make \
        pkg-config \
        postgresql-server-dev-18 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY Makefile CMakeLists.txt ii42.control README.md ./
COPY src ./src
COPY sql ./sql

RUN make clean PG_CONFIG=/usr/bin/pg_config \
    && make PG_CONFIG=/usr/bin/pg_config \
    && make install DESTDIR=/tmp/ii42-stage \
        PG_CONFIG=/usr/bin/pg_config

FROM postgres:18

ARG II42_VERSION

LABEL org.opencontainers.image.title='ii42 PostgreSQL 18'
LABEL org.opencontainers.image.description='PostgreSQL 18 image with ii42 preinstalled'
LABEL org.opencontainers.image.version="${II42_VERSION}"
LABEL org.opencontainers.image.source='https://github.com/Intelligent-Internet/ii42'

COPY --from=build /tmp/ii42-stage/ /
COPY packaging/docker/postgres18/initdb/010-create-ii42.sh \
    /docker-entrypoint-initdb.d/010-create-ii42.sh

RUN mkdir -p /var/run/postgresql \
    && chown postgres:postgres /var/run/postgresql \
    && chmod 3775 /var/run/postgresql \
    && chmod 0755 /docker-entrypoint-initdb.d/010-create-ii42.sh
