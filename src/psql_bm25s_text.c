#include "psql_bm25s_text.h"
#include "psql_bm25s_stem.h"

#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static char *
psql_bm25s_text_copy_span(const char *start, size_t len)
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
    if (effective_options->lowercase || effective_options->stem_english)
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

    if (effective_options->stem_english)
    {
        psql_bm25s_stem_english_porter(token);
    }

    *token_out = token;
    return PSQL_BM25S_OK;
}

static bool
psql_bm25s_text_is_token_byte(unsigned char c)
{
    return isalnum(c) || c >= 128;
}

psql_bm25s_status
psql_bm25s_tokenize_text(
    const char *input,
    const psql_bm25s_text_options *options,
    char ***tokens_out,
    size_t *len_out
)
{
    const char *cursor;
    char **tokens = NULL;
    size_t token_len = 0;

    if (input == NULL || tokens_out == NULL || len_out == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    *tokens_out = NULL;
    *len_out = 0;

    cursor = input;
    while (*cursor != '\0')
    {
        const char *start;
        char *raw = NULL;
        char *normalized = NULL;
        bool keep = false;
        char **resized;
        psql_bm25s_status status;

        while (*cursor != '\0' &&
               !psql_bm25s_text_is_token_byte((unsigned char) *cursor))
        {
            cursor++;
        }
        if (*cursor == '\0')
        {
            break;
        }

        start = cursor;
        while (*cursor != '\0' &&
               psql_bm25s_text_is_token_byte((unsigned char) *cursor))
        {
            cursor++;
        }

        raw = psql_bm25s_text_copy_span(start, (size_t) (cursor - start));
        if (raw == NULL)
        {
            psql_bm25s_text_tokens_free(tokens, token_len);
            return PSQL_BM25S_ERR_NOMEM;
        }

        status = psql_bm25s_normalize_token(
            raw,
            options,
            &normalized,
            &keep
        );
        free(raw);
        if (status != PSQL_BM25S_OK)
        {
            psql_bm25s_text_tokens_free(tokens, token_len);
            return status;
        }
        if (!keep)
        {
            continue;
        }

        resized = realloc(tokens, sizeof(*tokens) * (token_len + 1));
        if (resized == NULL)
        {
            free(normalized);
            psql_bm25s_text_tokens_free(tokens, token_len);
            return PSQL_BM25S_ERR_NOMEM;
        }

        tokens = resized;
        tokens[token_len++] = normalized;
    }

    *tokens_out = tokens;
    *len_out = token_len;
    return PSQL_BM25S_OK;
}

void
psql_bm25s_text_tokens_free(char **tokens, size_t len)
{
    size_t i;

    if (tokens == NULL)
    {
        return;
    }

    for (i = 0; i < len; i++)
    {
        free(tokens[i]);
    }
    free(tokens);
}

psql_bm25s_status
psql_bm25s_normalize_query(
    psql_bm25s_query *query,
    const psql_bm25s_text_options *options
)
{
    psql_bm25s_query_term *terms;
    size_t *old_to_new;
    size_t out_len = 0;
    size_t i;

    if (query == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    terms = query->terms;
    old_to_new = malloc(
        sizeof(*old_to_new) * (query->len > 0 ? query->len : (size_t) 1)
    );
    if (old_to_new == NULL)
    {
        return PSQL_BM25S_ERR_NOMEM;
    }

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
                free(old_to_new);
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
            old_to_new[i] = out_len;
            terms[out_len++] = *term;
        }
        else
        {
            old_to_new[i] = SIZE_MAX;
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

    psql_bm25s_query_rewrite_terms(query, old_to_new, i);
    free(old_to_new);

    return PSQL_BM25S_OK;
}
