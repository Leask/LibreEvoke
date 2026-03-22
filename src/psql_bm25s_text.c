#include "psql_bm25s_text.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

void
psql_bm25s_text_options_init(psql_bm25s_text_options *options)
{
    if (options == NULL)
    {
        return;
    }

    memset(options, 0, sizeof(*options));
    options->lowercase = true;
}

static bool
psql_bm25s_is_stopword(
    const char *token,
    const psql_bm25s_text_options *options
)
{
    size_t i;

    if (token == NULL || options == NULL || options->stopwords == NULL)
    {
        return false;
    }

    for (i = 0; i < options->num_stopwords; i++)
    {
        if (options->stopwords[i] != NULL &&
            strcmp(token, options->stopwords[i]) == 0)
        {
            return true;
        }
    }

    return false;
}

psql_bm25s_status
psql_bm25s_normalize_token(
    const char *input,
    const psql_bm25s_text_options *options,
    char **token_out,
    bool *keep_out
)
{
    const psql_bm25s_text_options *effective_options = options;
    psql_bm25s_text_options defaults;
    char *token;
    size_t i;
    size_t len;

    if (input == NULL || token_out == NULL || keep_out == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    if (effective_options == NULL)
    {
        psql_bm25s_text_options_init(&defaults);
        effective_options = &defaults;
    }

    len = strlen(input);
    token = malloc(len + 1);
    if (token == NULL)
    {
        return PSQL_BM25S_ERR_NOMEM;
    }

    memcpy(token, input, len + 1);
    if (effective_options->lowercase)
    {
        for (i = 0; i < len; i++)
        {
            token[i] = (char) tolower((unsigned char) token[i]);
        }
    }

    *keep_out = !psql_bm25s_is_stopword(token, effective_options);
    if (!*keep_out)
    {
        free(token);
        *token_out = NULL;
        return PSQL_BM25S_OK;
    }

    *token_out = token;
    return PSQL_BM25S_OK;
}

psql_bm25s_status
psql_bm25s_normalize_query(
    psql_bm25s_query *query,
    const psql_bm25s_text_options *options
)
{
    psql_bm25s_query_term *terms;
    size_t out_len = 0;
    size_t i;

    if (query == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    terms = query->terms;
    for (i = 0; i < query->len; i++)
    {
        psql_bm25s_query_term *term = &terms[i];
        size_t out_tokens = 0;
        size_t j;

        for (j = 0; j < term->len; j++)
        {
            char *normalized = NULL;
            bool keep = false;
            psql_bm25s_status status;

            status = psql_bm25s_normalize_token(
                term->tokens[j],
                options,
                &normalized,
                &keep
            );
            if (status != PSQL_BM25S_OK)
            {
                return status;
            }

            free(term->tokens[j]);
            term->tokens[j] = normalized;
            if (keep)
            {
                term->tokens[out_tokens++] = term->tokens[j];
            }
        }

        term->len = out_tokens;
        if (term->len > 0)
        {
            terms[out_len++] = *term;
        }
        else
        {
            free(term->tokens);
        }
    }

    query->len = out_len;
    if (out_len == 0)
    {
        free(query->terms);
        query->terms = NULL;
    }
    else
    {
        psql_bm25s_query_term *shrunk;

        shrunk = realloc(query->terms, sizeof(*shrunk) * out_len);
        if (shrunk != NULL)
        {
            query->terms = shrunk;
        }
    }

    return PSQL_BM25S_OK;
}
