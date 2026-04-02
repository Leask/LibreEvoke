EXTENSION = psql_bm25s
MODULE_big = psql_bm25s

PG_CONFIG ?= pg_config
PGXS := $(shell $(PG_CONFIG) --pgxs)

OBJS = \
    src/psql_bm25s_am.o \
    src/psql_bm25s_pg.o \
    src/psql_bm25s_pg_common.o \
    src/psql_bm25s_core.o \
    src/psql_bm25s_query.o \
    src/psql_bm25s_storage.o \
    src/psql_bm25s_stem.o
OBJS += src/psql_bm25s_text.o

DATA = $(wildcard sql/psql_bm25s--*.sql)
REGRESS = psql_bm25s_integration

PG_CPPFLAGS = -I$(CURDIR)/src

include $(PGXS)
