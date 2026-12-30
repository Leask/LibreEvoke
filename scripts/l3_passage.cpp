// Offline TRAIN-only exact set join. stdin: count, then length + UTF-32LE per row.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Word = std::uint32_t;
using Wide = std::uint64_t;
using View = std::u32string_view;
constexpr Word width = 5;
using Bins = std::array<Word, 64>;

void check(bool ok)
{
    if (!ok)
        throw std::runtime_error("join invariant");
}

Word number()
{
    Word x;
    check(bool(std::cin.read(reinterpret_cast<char *>(&x), sizeof(x))));
    return x;
}

Word bucket_hash(View s, bool collide)
{
    Word h = 2166136261u;
    for (char32_t c : s)
        h = (h ^ Word(c)) * 16777619u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return collide ? 0 : h;
}

struct Gram {
    Word frequency;
    Word hash;
    View text;

    bool operator<(const Gram &b) const
    {
        if (frequency != b.frequency)
            return frequency < b.frequency;
        return hash == b.hash ? text < b.text : hash < b.hash;
    }

    bool operator==(const Gram &b) const { return text == b.text; }
};

struct Posting {
    Word row;
    Word hash;
    Word next;
};

using Set = std::vector<Gram>;

void make_set(View s, const std::vector<Word> &frequency, bool collide, Set &out)
{
    out.clear();
    for (Word j = 0; j + width <= s.size(); ++j) {
        View g = s.substr(j, width);
        Word h = bucket_hash(g, collide);
        out.push_back({frequency[h % frequency.size()], h, g});
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

// Hash buckets can only overcount the exact overlap.
bool plausible(const Bins &a, const Bins &b, Word needed)
{
    Word upper = 0;
    for (Word j = 0; j < a.size(); ++j)
        upper += std::min(a[j], b[j]);
    return upper >= needed;
}

bool exact(const Set &a, const Set &b, Word needed)
{
    Word i = 0, j = 0;
    while (i + needed <= a.size() && j + needed <= b.size()) {
        if (a[i] == b[j]) {
            if (--needed == 0)
                return true;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return false;
}

void join(bool collide)
{
    static_assert(sizeof(char32_t) == 4);
    Word endian = 1;
    check(*reinterpret_cast<unsigned char *>(&endian) == 1);
    Word n = number();
    check(n > 0 && n <= (collide ? 4096u : 2000000u));
    std::vector<std::u32string> text(n);
    std::vector<Word> frequency(n < 50000 ? 1u << 20 : 1u << 25);
    Wide reserve = 1;
    for (auto &s : text) {
        Word length = number();
        check(length <= 2000000);
        s.resize(length);
        check(bool(std::cin.read(reinterpret_cast<char *>(s.data()), 4 * length)));
        reserve += length / 10 + 1;
        for (Word j = 0; j + width <= length; ++j) {
            Word h = bucket_hash(View(s).substr(j, width), collide);
            Word &f = frequency[h % frequency.size()];
            if (f < std::numeric_limits<Word>::max())
                ++f;
        }
    }
    check(std::cin.peek() == std::char_traits<char>::eof() && reserve < (1u << 30));
    std::vector<Word> heads(frequency.size()), sizes(n), seen(n);
    std::vector<Bins> bins(n, Bins{});
    std::vector<Posting> posts;
    posts.reserve(reserve);
    posts.push_back({0, 0, 0});
    Wide empty = 0, probes = 0, filtered = 0, checks = 0, pairs = 0;
    Set a, b;
    for (Word i = 0; i < n; ++i) {
        make_set(text[i], frequency, collide, a);
        Word m = sizes[i] = Word(a.size());
        if (!m) {
            ++empty;
            continue;
        }
        for (const Gram &g : a)
            ++bins[i][g.hash >> 26];
        // The earliest shared gram is in BOTH prefixes for J >= 0.9.
        for (Word k = 0; k <= m / 10; ++k) {
            Word h = a[k].hash;
            Word &head = heads[h % heads.size()];
            for (Word p = head; p; p = posts[p].next) {
                ++probes;
                const Posting &other = posts[p];
                Word j = other.row;
                if (j == i || other.hash != h || seen[j] == i)
                    continue;
                seen[j] = i;
                Word needed = (9 * (m + sizes[j]) + 18) / 19;
                if (needed > std::min(m, sizes[j]))
                    continue;
                ++filtered;
                if (!plausible(bins[i], bins[j], needed))
                    continue;
                ++checks;
                make_set(text[j], frequency, collide, b);
                if (exact(a, b, needed)) {
                    std::cout << i << ' ' << j << '\n';
                    ++pairs;
                }
            }
            posts.push_back({i, h, head});
            head = Word(posts.size() - 1);
        }
    }
    std::cout << "OK " << n << ' ' << empty << ' ' << posts.size() - 1
              << ' ' << probes << ' ' << filtered << ' ' << checks << ' ' << pairs << '\n';
    check(bool(std::cout.flush()));
}
} // namespace

int main(int argc, char **argv)
{
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        bool collide = argc == 2 && std::string_view(argv[1]) == "collide";
        check(argc == 1 || collide);
        join(collide);
        return 0;
    } catch (const std::exception &) {
        std::cerr << "TRAIN join failed\n";
        return 1;
    }
}
