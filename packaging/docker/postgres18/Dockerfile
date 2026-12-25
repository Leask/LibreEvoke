FROM postgres:18 AS build

ARG ONNXRUNTIME_VERSION

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        curl \
        libicu-dev \
        libjansson-dev \
        make \
        pkg-config \
        python3 \
        postgresql-server-dev-18 \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/install_onnxruntime_c.sh /usr/local/bin/install-onnxruntime-c
COPY packaging/onnxruntime.sha256 \
    /usr/local/share/evoke/onnxruntime.sha256

RUN test -n "${ONNXRUNTIME_VERSION}" \
    && /usr/local/bin/install-onnxruntime-c \
        --version "${ONNXRUNTIME_VERSION}" \
        --prefix /usr/local

WORKDIR /src

COPY Makefile CMakeLists.txt evoke.control LICENSE README.md ./
COPY src ./src
COPY sql ./sql
COPY packaging/onnxruntime.version ./packaging/onnxruntime.version
COPY packaging/milestone-model.json ./packaging/milestone-model.json
COPY packaging/MILESTONE-MODEL-NOTICE \
    ./packaging/MILESTONE-MODEL-NOTICE
COPY scripts/validate_milestone_model_checkout.py \
    ./scripts/validate_milestone_model_checkout.py
COPY --from=evoke_milestone_model . /tmp/evoke-milestone-model

RUN make clean PG_CONFIG=/usr/bin/pg_config \
    && PKG_CONFIG_PATH=/usr/local/lib/pkgconfig \
        make EVOKE_ENABLE_ONNXRUNTIME=1 PG_CONFIG=/usr/bin/pg_config \
    && make runtime-server PG_CONFIG=/usr/bin/pg_config \
    && PKG_CONFIG_PATH=/usr/local/lib/pkgconfig \
        make install EVOKE_ENABLE_ONNXRUNTIME=1 \
        DESTDIR=/tmp/evoke-stage \
        PG_CONFIG=/usr/bin/pg_config \
    && python3 scripts/validate_milestone_model_checkout.py \
        --checkout /tmp/evoke-milestone-model \
        --quiet \
    && model_dir="$(pg_config --sharedir)/evoke/models/default" \
    && mkdir -p "/tmp/evoke-stage${model_dir}" \
        /tmp/evoke-stage/usr/local/share/licenses/evoke-model \
    && cp -a /tmp/evoke-milestone-model/. \
        "/tmp/evoke-stage${model_dir}/" \
    && cp LICENSE \
        /tmp/evoke-stage/usr/local/share/licenses/evoke-model/LICENSE \
    && cp packaging/MILESTONE-MODEL-NOTICE \
        /tmp/evoke-stage/usr/local/share/licenses/evoke-model/NOTICE \
    && install -D -m 0755 build/evoke-runtime-server \
        /tmp/evoke-stage/usr/local/bin/evoke-runtime-server

FROM postgres:18

ARG EVOKE_VERSION
ARG ONNXRUNTIME_VERSION
ARG EVOKE_GIT_COMMIT
ARG EVOKE_GIT_TREE_STATE
ARG EVOKE_MODEL_ID
ARG EVOKE_MODEL_MANIFEST_SHA256

ARG LIBEVOKE_SOURCE_URL=https://github.com/Leask/LibreEvoke
LABEL org.opencontainers.image.title='LibEvoke PostgreSQL 18'
LABEL org.opencontainers.image.description='PostgreSQL 18 image with LibEvoke preinstalled'
LABEL org.opencontainers.image.version="${EVOKE_VERSION}"
LABEL org.opencontainers.image.source="${LIBEVOKE_SOURCE_URL}"
LABEL org.opencontainers.image.revision="${EVOKE_GIT_COMMIT}"
LABEL org.opencontainers.image.onnxruntime.version="${ONNXRUNTIME_VERSION}"
LABEL io.libevoke.git-tree-state="${EVOKE_GIT_TREE_STATE}"
LABEL io.libevoke.milestone-model.id="${EVOKE_MODEL_ID}"
LABEL io.libevoke.milestone-model.manifest-sha256="${EVOKE_MODEL_MANIFEST_SHA256}"

COPY --from=build /tmp/evoke-stage/ /
COPY --from=build /usr/local/lib/ /usr/local/lib/
COPY --from=build /usr/local/share/licenses/onnxruntime/ \
    /usr/local/share/licenses/onnxruntime/
COPY packaging/docker/postgres18/initdb/010-create-evoke.sh \
    /docker-entrypoint-initdb.d/010-create-evoke.sh

RUN apt-get update \
    && apt-get install -y --no-install-recommends libjansson4 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/postgresql \
    && printf '%s\n' '/usr/local/lib' \
        > /etc/ld.so.conf.d/onnxruntime.conf \
    && ldconfig \
    && chown postgres:postgres /var/run/postgresql \
    && chmod 3775 /var/run/postgresql \
    && chmod 0755 /docker-entrypoint-initdb.d/010-create-evoke.sh
