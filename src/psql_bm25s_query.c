#include "psql_bm25s_query.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static void
psql_bm25s_query_term_free(psql_bm25s_query_term *term)
{
    size_t i;

    if (term == NULL)
    {
        return;
    }

    if (term->tokens != NULL)
    {
        for (i = 0; i < term->len; i++)
        {
            free(term->tokens[i]);
        }
        free(term->tokens);
    }

    memset(term, 0, sizeof(*term));
}

void
psql_bm25s_query_init(psql_bm25s_query *query)
{
    if (query == NULL)
    {
        return;
    }

    memset(query, 0, sizeof(*query));
}

void
psql_bm25s_query_free(psql_bm25s_query *query)
{
    size_t i;

    if (query == NULL)
    {
        return;
    }

    for (i = 0; i < query->len; i++)
    {
        psql_bm25s_query_term_free(&query->terms[i]);
    }
    free(query->terms);
    memset(query, 0, sizeof(*query));
}

bool
psql_bm25s_query_is_simple_term_query(const psql_bm25s_query *query)
{
    size_t i;

    if (query == NULL)
    {
        return false;
    }

    for (i = 0; i < query->len; i++)
    {
        const psql_bm25s_query_term *term = &query->terms[i];

        if (term->kind != PSQL_BM25S_QUERY_TERM ||
            term->occur != PSQL_BM25S_QUERY_SHOULD ||
            term->len != 1 ||
            term->tokens == NULL ||
            term->tokens[0] == NULL)
        {
            return false;
        }
    }

    return true;
}

static const char *
psql_bm25s_skip_space(const char *cursor)
{
    while (*cursor != '\0' && isspace((unsigned char) *cursor))
    {
        cursor++;
    }

    return cursor;
}

static psql_bm25s_status
psql_bm25s_append_term(
    psql_bm25s_query *query,
    const psql_bm25s_query_term *term
)
{
    psql_bm25s_query_term *terms;
    size_t new_len;

    if (query == NULL || term == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    new_len = query->len + 1;
    terms = realloc(query->terms, sizeof(*terms) * new_len);
    if (terms == NULL)
    {
        return PSQL_BM25S_ERR_NOMEM;
    }

    query->terms = terms;
    query->terms[query->len] = *term;
    query->len = new_len;
    return PSQL_BM25S_OK;
}

static char *
psql_bm25s_copy_span(const char *start, size_t len)
{
    char *copy;

    copy = malloc(len + 1);
    if (copy == NULL)
    {
        return NULL;
    }

    memcpy(copy, start, len);
    copy[len] = '\0';
    return copy;
}

static bool
psql_bm25s_match_keyword(
    const char *cursor,
    const char *keyword,
    const char **end_out
)
{
    const char *end;
    size_t keyword_len;

    end = cursor;
    while (*end != '\0' && !isspace((unsigned char) *end))
    {
        end++;
    }

    keyword_len = strlen(keyword);
    if ((size_t) (end - cursor) != keyword_len ||
        memcmp(cursor, keyword, keyword_len) != 0)
    {
        return false;
    }

    if (end_out != NULL)
    {
        *end_out = end;
    }
    return true;
}

static psql_bm25s_status
psql_bm25s_split_phrase(
    const char *start,
    size_t len,
    char ***tokens_out,
    size_t *len_out
)
{
    const char *cursor = start;
    const char *end = start + len;
    char **tokens = NULL;
    size_t token_len = 0;

    *tokens_out = NULL;
    *len_out = 0;

    while (cursor < end)
    {
        const char *term_start;
        size_t span_len;
        char **new_tokens;
        char *token;

        while (cursor < end && isspace((unsigned char) *cursor))
        {
            cursor++;
        }
        if (cursor >= end)
        {
            break;
        }

        term_start = cursor;
        while (cursor < end && !isspace((unsigned char) *cursor))
        {
            cursor++;
        }
        span_len = (size_t) (cursor - term_start);
        token = psql_bm25s_copy_span(term_start, span_len);
        if (token == NULL)
        {
            size_t i;

            for (i = 0; i < token_len; i++)
            {
                free(tokens[i]);
            }
            free(tokens);
            return PSQL_BM25S_ERR_NOMEM;
        }

        new_tokens = realloc(tokens, sizeof(*tokens) * (token_len + 1));
        if (new_tokens == NULL)
        {
            size_t i;

            free(token);
            for (i = 0; i < token_len; i++)
            {
                free(tokens[i]);
            }
            free(tokens);
            return PSQL_BM25S_ERR_NOMEM;
        }

        tokens = new_tokens;
        tokens[token_len++] = token;
    }

    if (token_len == 0)
    {
        free(tokens);
        return PSQL_BM25S_ERR_INVALID;
    }

    *tokens_out = tokens;
    *len_out = token_len;
    return PSQL_BM25S_OK;
}

psql_bm25s_status
psql_bm25s_parse_query_string(
    const char *input,
    psql_bm25s_query *query_out
)
{
    const char *cursor;
    psql_bm25s_query query = {0};
    psql_bm25s_query_occur next_occur = PSQL_BM25S_QUERY_SHOULD;
    bool expect_term = true;
    size_t last_term_index = 0;
    bool has_last_term = false;

    if (input == NULL || query_out == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    cursor = input;
    while (true)
    {
        psql_bm25s_query_term term = {0};
        const char *start;
        size_t len;
        psql_bm25s_status status;

        cursor = psql_bm25s_skip_space(cursor);
        if (*cursor == '\0')
        {
            break;
        }

        if (*cursor != '+' && *cursor != '-')
        {
            const char *keyword_end = NULL;

            if (psql_bm25s_match_keyword(cursor, "AND", &keyword_end))
            {
                if (!has_last_term || expect_term)
                {
                    psql_bm25s_query_free(&query);
                    return PSQL_BM25S_ERR_INVALID;
                }
                if (query.terms[last_term_index].occur !=
                    PSQL_BM25S_QUERY_MUST_NOT)
                {
                    query.terms[last_term_index].occur =
                        PSQL_BM25S_QUERY_MUST;
                }
                next_occur = PSQL_BM25S_QUERY_MUST;
                expect_term = true;
                cursor = keyword_end;
                continue;
            }
            if (psql_bm25s_match_keyword(cursor, "OR", &keyword_end))
            {
                if (!has_last_term || expect_term)
                {
                    psql_bm25s_query_free(&query);
                    return PSQL_BM25S_ERR_INVALID;
                }
                next_occur = PSQL_BM25S_QUERY_SHOULD;
                expect_term = true;
                cursor = keyword_end;
                continue;
            }
            if (psql_bm25s_match_keyword(cursor, "NOT", &keyword_end))
            {
                next_occur = PSQL_BM25S_QUERY_MUST_NOT;
                expect_term = true;
                cursor = keyword_end;
                continue;
            }
        }

        term.occur = next_occur;
        if (*cursor == '+')
        {
            term.occur = PSQL_BM25S_QUERY_MUST;
            cursor++;
        }
        else if (*cursor == '-')
        {
            term.occur = PSQL_BM25S_QUERY_MUST_NOT;
            cursor++;
        }

        cursor = psql_bm25s_skip_space(cursor);
        if (*cursor == '\0')
        {
            psql_bm25s_query_free(&query);
            return PSQL_BM25S_ERR_INVALID;
        }

        if (*cursor == '"')
        {
            cursor++;
            start = cursor;
            while (*cursor != '\0' && *cursor != '"')
            {
                cursor++;
            }
            if (*cursor != '"')
            {
                psql_bm25s_query_free(&query);
                return PSQL_BM25S_ERR_INVALID;
            }

            len = (size_t) (cursor - start);
            term.kind = PSQL_BM25S_QUERY_PHRASE;
            status = psql_bm25s_split_phrase(
                start,
                len,
                &term.tokens,
                &term.len
            );
            if (status != PSQL_BM25S_OK)
            {
                psql_bm25s_query_free(&query);
                return status;
            }
            cursor++;
        }
        else
        {
            start = cursor;
            while (*cursor != '\0' && !isspace((unsigned char) *cursor))
            {
                cursor++;
            }

            len = (size_t) (cursor - start);
            if (len == 0)
            {
                psql_bm25s_query_free(&query);
                return PSQL_BM25S_ERR_INVALID;
            }

            term.kind = PSQL_BM25S_QUERY_TERM;
            if (start[len - 1] == '*')
            {
                if (len == 1)
                {
                    psql_bm25s_query_free(&query);
                    return PSQL_BM25S_ERR_INVALID;
                }
                term.kind = PSQL_BM25S_QUERY_PREFIX;
                len--;
            }

            term.tokens = malloc(sizeof(*term.tokens));
            if (term.tokens == NULL)
            {
                psql_bm25s_query_free(&query);
                return PSQL_BM25S_ERR_NOMEM;
            }

            term.tokens[0] = psql_bm25s_copy_span(start, len);
            if (term.tokens[0] == NULL)
            {
                psql_bm25s_query_term_free(&term);
                psql_bm25s_query_free(&query);
                return PSQL_BM25S_ERR_NOMEM;
            }
            term.len = 1;
        }

        status = psql_bm25s_append_term(&query, &term);
        if (status != PSQL_BM25S_OK)
        {
            psql_bm25s_query_term_free(&term);
            psql_bm25s_query_free(&query);
            return status;
        }

        has_last_term = true;
        last_term_index = query.len - 1;
        expect_term = false;
        next_occur = PSQL_BM25S_QUERY_SHOULD;
    }

    if (expect_term && query.len > 0)
    {
        psql_bm25s_query_free(&query);
        return PSQL_BM25S_ERR_INVALID;
    }

    *query_out = query;
    return PSQL_BM25S_OK;
}
