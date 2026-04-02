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

typedef struct psql_bm25s_text_fold_map
{
    uint32_t codepoint;
    const char *lower;
    const char *upper;
} psql_bm25s_text_fold_map;

static const psql_bm25s_text_fold_map psql_bm25s_text_fold_maps[] = {
    {0x00C0, "a", "A"}, {0x00C1, "a", "A"}, {0x00C2, "a", "A"},
    {0x00C3, "a", "A"}, {0x00C4, "a", "A"}, {0x00C5, "a", "A"},
    {0x00C6, "ae", "AE"}, {0x00C7, "c", "C"}, {0x00C8, "e", "E"},
    {0x00C9, "e", "E"}, {0x00CA, "e", "E"}, {0x00CB, "e", "E"},
    {0x00CC, "i", "I"}, {0x00CD, "i", "I"}, {0x00CE, "i", "I"},
    {0x00CF, "i", "I"}, {0x00D0, "d", "D"}, {0x00D1, "n", "N"},
    {0x00D2, "o", "O"}, {0x00D3, "o", "O"}, {0x00D4, "o", "O"},
    {0x00D5, "o", "O"}, {0x00D6, "o", "O"}, {0x00D8, "o", "O"},
    {0x00D9, "u", "U"}, {0x00DA, "u", "U"}, {0x00DB, "u", "U"},
    {0x00DC, "u", "U"}, {0x00DD, "y", "Y"}, {0x00DE, "th", "TH"},
    {0x00DF, "ss", "SS"}, {0x00E0, "a", "a"}, {0x00E1, "a", "a"},
    {0x00E2, "a", "a"}, {0x00E3, "a", "a"}, {0x00E4, "a", "a"},
    {0x00E5, "a", "a"}, {0x00E6, "ae", "ae"}, {0x00E7, "c", "c"},
    {0x00E8, "e", "e"}, {0x00E9, "e", "e"}, {0x00EA, "e", "e"},
    {0x00EB, "e", "e"}, {0x00EC, "i", "i"}, {0x00ED, "i", "i"},
    {0x00EE, "i", "i"}, {0x00EF, "i", "i"}, {0x00F0, "d", "d"},
    {0x00F1, "n", "n"}, {0x00F2, "o", "o"}, {0x00F3, "o", "o"},
    {0x00F4, "o", "o"}, {0x00F5, "o", "o"}, {0x00F6, "o", "o"},
    {0x00F8, "o", "o"}, {0x00F9, "u", "u"}, {0x00FA, "u", "u"},
    {0x00FB, "u", "u"}, {0x00FC, "u", "u"}, {0x00FD, "y", "y"},
    {0x00FE, "th", "th"}, {0x00FF, "y", "y"}, {0x0100, "a", "A"},
    {0x0101, "a", "a"}, {0x0102, "a", "A"}, {0x0103, "a", "a"},
    {0x0104, "a", "A"}, {0x0105, "a", "a"}, {0x0106, "c", "C"},
    {0x0107, "c", "c"}, {0x0108, "c", "C"}, {0x0109, "c", "c"},
    {0x010A, "c", "C"}, {0x010B, "c", "c"}, {0x010C, "c", "C"},
    {0x010D, "c", "c"}, {0x010E, "d", "D"}, {0x010F, "d", "d"},
    {0x0110, "d", "D"}, {0x0111, "d", "d"}, {0x0112, "e", "E"},
    {0x0113, "e", "e"}, {0x0114, "e", "E"}, {0x0115, "e", "e"},
    {0x0116, "e", "E"}, {0x0117, "e", "e"}, {0x0118, "e", "E"},
    {0x0119, "e", "e"}, {0x011A, "e", "E"}, {0x011B, "e", "e"},
    {0x0128, "i", "I"}, {0x0129, "i", "i"}, {0x012A, "i", "I"},
    {0x012B, "i", "i"}, {0x012C, "i", "I"}, {0x012D, "i", "i"},
    {0x012E, "i", "I"}, {0x012F, "i", "i"}, {0x0130, "i", "I"},
    {0x0131, "i", "i"}, {0x0134, "j", "J"}, {0x0135, "j", "j"},
    {0x0136, "k", "K"}, {0x0137, "k", "k"}, {0x0139, "l", "L"},
    {0x013A, "l", "l"}, {0x013B, "l", "L"}, {0x013C, "l", "l"},
    {0x013D, "l", "L"}, {0x013E, "l", "l"}, {0x0141, "l", "L"},
    {0x0142, "l", "l"}, {0x0143, "n", "N"}, {0x0144, "n", "n"},
    {0x0145, "n", "N"}, {0x0146, "n", "n"}, {0x0147, "n", "N"},
    {0x0148, "n", "n"}, {0x014C, "o", "O"}, {0x014D, "o", "o"},
    {0x014E, "o", "O"}, {0x014F, "o", "o"}, {0x0150, "o", "O"},
    {0x0151, "o", "o"}, {0x0152, "oe", "OE"}, {0x0153, "oe", "oe"},
    {0x0154, "r", "R"}, {0x0155, "r", "r"}, {0x0156, "r", "R"},
    {0x0157, "r", "r"}, {0x0158, "r", "R"}, {0x0159, "r", "r"},
    {0x015A, "s", "S"}, {0x015B, "s", "s"}, {0x015C, "s", "S"},
    {0x015D, "s", "s"}, {0x015E, "s", "S"}, {0x015F, "s", "s"},
    {0x0160, "s", "S"}, {0x0161, "s", "s"}, {0x0162, "t", "T"},
    {0x0163, "t", "t"}, {0x0164, "t", "T"}, {0x0165, "t", "t"},
    {0x0166, "t", "T"}, {0x0167, "t", "t"}, {0x0168, "u", "U"},
    {0x0169, "u", "u"}, {0x016A, "u", "U"}, {0x016B, "u", "u"},
    {0x016C, "u", "U"}, {0x016D, "u", "u"}, {0x016E, "u", "U"},
    {0x016F, "u", "u"}, {0x0170, "u", "U"}, {0x0171, "u", "u"},
    {0x0172, "u", "U"}, {0x0173, "u", "u"}, {0x0174, "w", "W"},
    {0x0175, "w", "w"}, {0x0176, "y", "Y"}, {0x0177, "y", "y"},
    {0x0178, "y", "Y"}, {0x0179, "z", "Z"}, {0x017A, "z", "z"},
    {0x017B, "z", "Z"}, {0x017C, "z", "z"}, {0x017D, "z", "Z"},
    {0x017E, "z", "z"}, {0x1E9E, "ss", "SS"}
};

static bool
psql_bm25s_text_utf8_decode(
    const unsigned char *cursor,
    uint32_t *codepoint_out,
    size_t *len_out
)
{
    if (cursor[0] < 0x80)
    {
        *codepoint_out = cursor[0];
        *len_out = 1;
        return true;
    }

    if ((cursor[0] & 0xE0) == 0xC0 &&
        (cursor[1] & 0xC0) == 0x80)
    {
        *codepoint_out =
            ((uint32_t) (cursor[0] & 0x1F) << 6) |
            (uint32_t) (cursor[1] & 0x3F);
        *len_out = 2;
        return true;
    }

    if ((cursor[0] & 0xF0) == 0xE0 &&
        (cursor[1] & 0xC0) == 0x80 &&
        (cursor[2] & 0xC0) == 0x80)
    {
        *codepoint_out =
            ((uint32_t) (cursor[0] & 0x0F) << 12) |
            ((uint32_t) (cursor[1] & 0x3F) << 6) |
            (uint32_t) (cursor[2] & 0x3F);
        *len_out = 3;
        return true;
    }

    if ((cursor[0] & 0xF8) == 0xF0 &&
        (cursor[1] & 0xC0) == 0x80 &&
        (cursor[2] & 0xC0) == 0x80 &&
        (cursor[3] & 0xC0) == 0x80)
    {
        *codepoint_out =
            ((uint32_t) (cursor[0] & 0x07) << 18) |
            ((uint32_t) (cursor[1] & 0x3F) << 12) |
            ((uint32_t) (cursor[2] & 0x3F) << 6) |
            (uint32_t) (cursor[3] & 0x3F);
        *len_out = 4;
        return true;
    }

    return false;
}

static const char *
psql_bm25s_text_fold_lookup(uint32_t codepoint, bool lowercase)
{
    size_t i;

    for (i = 0; i < sizeof(psql_bm25s_text_fold_maps) /
                    sizeof(psql_bm25s_text_fold_maps[0]); i++)
    {
        if (psql_bm25s_text_fold_maps[i].codepoint == codepoint)
        {
            return lowercase ?
                psql_bm25s_text_fold_maps[i].lower :
                psql_bm25s_text_fold_maps[i].upper;
        }
    }

    return NULL;
}

static psql_bm25s_status
psql_bm25s_text_append_bytes(
    char **buffer,
    size_t *buffer_len,
    size_t *buffer_capacity,
    const char *bytes,
    size_t bytes_len
)
{
    char *resized;
    size_t needed;

    needed = *buffer_len + bytes_len + 1;
    if (needed > *buffer_capacity)
    {
        size_t new_capacity = *buffer_capacity == 0 ?
            needed : *buffer_capacity * 2;

        while (new_capacity < needed)
        {
            new_capacity *= 2;
        }

        resized = realloc(*buffer, new_capacity);
        if (resized == NULL)
        {
            return PSQL_BM25S_ERR_NOMEM;
        }

        *buffer = resized;
        *buffer_capacity = new_capacity;
    }

    memcpy(&(*buffer)[*buffer_len], bytes, bytes_len);
    *buffer_len += bytes_len;
    (*buffer)[*buffer_len] = '\0';
    return PSQL_BM25S_OK;
}

static psql_bm25s_status
psql_bm25s_text_copy_normalized_input(
    const char *input,
    const psql_bm25s_text_options *options,
    char **token_out
)
{
    const psql_bm25s_text_options *effective_options = options;
    psql_bm25s_text_options defaults;
    char *token = NULL;
    size_t token_len = 0;
    size_t token_capacity = 0;
    const unsigned char *cursor;
    bool lowercase_output;

    if (token_out == NULL || input == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    if (effective_options == NULL)
    {
        psql_bm25s_text_options_init(&defaults);
        effective_options = &defaults;
    }

    lowercase_output = effective_options->lowercase ||
        effective_options->stem_english;
    cursor = (const unsigned char *) input;

    if (!effective_options->fold_diacritics)
    {
        size_t i;
        size_t len;

        len = strlen(input);
        token = malloc(len + 1);
        if (token == NULL)
        {
            return PSQL_BM25S_ERR_NOMEM;
        }

        memcpy(token, input, len + 1);
        if (lowercase_output)
        {
            for (i = 0; i < len; i++)
            {
                token[i] = (char) tolower((unsigned char) token[i]);
            }
        }

        *token_out = token;
        return PSQL_BM25S_OK;
    }

    while (*cursor != '\0')
    {
        uint32_t codepoint = 0;
        size_t codepoint_len = 0;
        const char *folded;
        psql_bm25s_status status;

        if (*cursor < 0x80)
        {
            char c = (char) *cursor;

            if (lowercase_output)
            {
                c = (char) tolower((unsigned char) c);
            }
            status = psql_bm25s_text_append_bytes(
                &token,
                &token_len,
                &token_capacity,
                &c,
                1
            );
            if (status != PSQL_BM25S_OK)
            {
                free(token);
                return status;
            }
            cursor++;
            continue;
        }

        if (!psql_bm25s_text_utf8_decode(cursor, &codepoint, &codepoint_len))
        {
            status = psql_bm25s_text_append_bytes(
                &token,
                &token_len,
                &token_capacity,
                (const char *) cursor,
                1
            );
            if (status != PSQL_BM25S_OK)
            {
                free(token);
                return status;
            }
            cursor++;
            continue;
        }

        folded = psql_bm25s_text_fold_lookup(codepoint, lowercase_output);
        if (folded != NULL)
        {
            status = psql_bm25s_text_append_bytes(
                &token,
                &token_len,
                &token_capacity,
                folded,
                strlen(folded)
            );
        }
        else
        {
            status = psql_bm25s_text_append_bytes(
                &token,
                &token_len,
                &token_capacity,
                (const char *) cursor,
                codepoint_len
            );
        }

        if (status != PSQL_BM25S_OK)
        {
            free(token);
            return status;
        }

        cursor += codepoint_len;
    }

    if (token == NULL)
    {
        token = malloc(1);
        if (token == NULL)
        {
            return PSQL_BM25S_ERR_NOMEM;
        }
        token[0] = '\0';
    }

    *token_out = token;
    return PSQL_BM25S_OK;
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
    psql_bm25s_status status;

    if (input == NULL || token_out == NULL || keep_out == NULL)
    {
        return PSQL_BM25S_ERR_INVALID;
    }

    if (effective_options == NULL)
    {
        psql_bm25s_text_options_init(&defaults);
        effective_options = &defaults;
    }

    status = psql_bm25s_text_copy_normalized_input(
        input,
        effective_options,
        &token
    );
    if (status != PSQL_BM25S_OK)
    {
        return status;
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
                if (term->token_lens != NULL)
                {
                    term->token_lens[out_tokens - 1] = strlen(normalized);
                }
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
            free(term->token_lens);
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
