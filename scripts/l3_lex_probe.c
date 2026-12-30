/* Offline key census only. Compile next to unmodified Evoke sources. */
#include "evoke_text.h"

#include <string.h>

static int
append(const char *word, char *dst, size_t limit, size_t *used)
{
    size_t n = strlen(word) + 1;
    if (n > limit - *used)
        return 0;
    memcpy(dst + *used, word, n);
    *used += n;
    return 1;
}

/* Byte count, -1 for out-of-scope syntax, -2 for failure. */
int
libre_probe(const char *text, int parsed, char *dst, size_t limit)
{
    size_t used = 0;
    evoke_text_options opt;
    evoke_text_options_init(&opt);
    if (parsed)
    {
        evoke_query q;
        evoke_query_init(&q);
        evoke_status status = evoke_parse_query_string(text, &q);
        if (status != EVOKE_OK)
        {
            evoke_query_free(&q);
            return status == EVOKE_ERR_INVALID ? -1 : -2;
        }
        int result = -2;
        if (evoke_normalize_query(&q, &opt) != EVOKE_OK)
            goto finish;
        if (q.mode != EVOKE_QUERY_MODE_CLASSIC ||
            !evoke_query_is_simple_term_query(&q))
        {
            result = -1;
            goto finish;
        }
        for (size_t i = 0; i < q.len; i++)
        {
            if (!append(q.terms[i].tokens[0], dst, limit, &used))
                goto finish;
        }
        result = (int) used;
finish:
        evoke_query_free(&q);
        return result;
    }

    char **tokens = NULL;
    size_t len = 0;
    if (evoke_tokenize_text(text, &opt, &tokens, &len) != EVOKE_OK)
        return -2;
    int result = 0;
    for (size_t i = 0; i < len; i++)
    {
        if (!append(tokens[i], dst, limit, &used))
        {
            result = -2;
            break;
        }
    }
    evoke_text_tokens_free(tokens, len);
    return result < 0 ? result : (int) used;
}
