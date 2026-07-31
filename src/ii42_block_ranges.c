#include "ii42_block_ranges.h"

#include <stdlib.h>
#include <string.h>

static int
ii42_block_range_compare(const void *left, const void *right)
{
    const ii42_block_range *a = left;
    const ii42_block_range *b = right;

    if (a->start_block != b->start_block)
    {
        return a->start_block < b->start_block ? -1 : 1;
    }
    if (a->block_count != b->block_count)
    {
        return a->block_count < b->block_count ? -1 : 1;
    }
    return 0;
}

void
ii42_block_range_inventory_init(ii42_block_range_inventory *inventory)
{
    if (inventory != NULL)
    {
        memset(inventory, 0, sizeof(*inventory));
    }
}

void
ii42_block_range_inventory_free(ii42_block_range_inventory *inventory)
{
    if (inventory == NULL)
    {
        return;
    }
    free(inventory->ranges);
    memset(inventory, 0, sizeof(*inventory));
}

ii42_status
ii42_block_range_inventory_add(
    ii42_block_range_inventory *inventory,
    uint32_t start_block,
    uint32_t block_count
)
{
    ii42_block_range *resized;
    size_t next_capacity;

    if (inventory == NULL || inventory->finalized || block_count == 0 ||
        (uint64_t) start_block + block_count > UINT32_MAX)
    {
        return II42_ERR_INVALID;
    }
    if (inventory->range_count == inventory->range_capacity)
    {
        next_capacity = inventory->range_capacity == 0
            ? 16
            : inventory->range_capacity * 2;
        if (next_capacity < inventory->range_capacity ||
            next_capacity > SIZE_MAX / sizeof(*inventory->ranges))
        {
            return II42_ERR_RANGE;
        }
        resized = realloc(
            inventory->ranges,
            next_capacity * sizeof(*inventory->ranges)
        );
        if (resized == NULL)
        {
            return II42_ERR_NOMEM;
        }
        inventory->ranges = resized;
        inventory->range_capacity = next_capacity;
    }
    inventory->ranges[inventory->range_count].start_block = start_block;
    inventory->ranges[inventory->range_count].block_count = block_count;
    inventory->range_count++;
    inventory->observed_range_count++;
    return II42_OK;
}

ii42_status
ii42_block_range_inventory_finalize(
    ii42_block_range_inventory *inventory,
    uint32_t published_block_high_watermark
)
{
    size_t unique_count = 0;
    size_t output_count = 0;
    uint64_t reachable_blocks = 0;

    if (inventory == NULL || inventory->finalized ||
        published_block_high_watermark == 0 ||
        inventory->range_count == 0)
    {
        return II42_ERR_INVALID;
    }
    qsort(
        inventory->ranges,
        inventory->range_count,
        sizeof(*inventory->ranges),
        ii42_block_range_compare
    );

    /*
     * Deduplicate and reject overlap before merging adjacency. Merging first
     * would make a later exact duplicate appear to overlap the enlarged
     * output range.
     */
    for (size_t index = 0; index < inventory->range_count; index++)
    {
        ii42_block_range current = inventory->ranges[index];
        uint64_t current_end =
            (uint64_t) current.start_block + current.block_count;

        if (current_end > published_block_high_watermark)
        {
            return II42_ERR_RANGE;
        }
        if (unique_count > 0)
        {
            ii42_block_range *previous =
                &inventory->ranges[unique_count - 1];
            uint64_t previous_end =
                (uint64_t) previous->start_block +
                previous->block_count;

            if (current.start_block == previous->start_block &&
                current.block_count == previous->block_count)
            {
                continue;
            }
            if (current.start_block < previous_end)
            {
                return II42_ERR_FORMAT;
            }
        }
        inventory->ranges[unique_count++] = current;
    }

    for (size_t index = 0; index < unique_count; index++)
    {
        ii42_block_range current = inventory->ranges[index];

        if (output_count > 0)
        {
            ii42_block_range *previous =
                &inventory->ranges[output_count - 1];
            uint64_t previous_end =
                (uint64_t) previous->start_block +
                previous->block_count;

            if (current.start_block == previous_end)
            {
                previous->block_count += current.block_count;
                continue;
            }
        }
        inventory->ranges[output_count++] = current;
    }

    for (size_t index = 0; index < output_count; index++)
    {
        reachable_blocks += inventory->ranges[index].block_count;
    }
    if (reachable_blocks > published_block_high_watermark)
    {
        return II42_ERR_FORMAT;
    }
    inventory->range_count = output_count;
    inventory->reachable_block_count = reachable_blocks;
    inventory->interior_unreachable_block_count =
        (uint64_t) published_block_high_watermark - reachable_blocks;
    inventory->highest_reachable_block_exclusive =
        inventory->ranges[output_count - 1].start_block +
        inventory->ranges[output_count - 1].block_count;
    inventory->published_block_high_watermark =
        published_block_high_watermark;
    inventory->finalized = true;
    return II42_OK;
}
