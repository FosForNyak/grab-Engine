// Grab layer (docs/GRAB.md): token probabilities for strata-poly.
//
// A GEN line may carry `logprobs=K` (0..kMaxK) and, with it, `allowed=a,b,c`.  After each `T <id>` the engine then
// writes one `LP` line, in the format of Strata's own engine (engine/src/program/generate.cpp, emit_lp_line()), so
// the server reads both engines the same way:
//
//   LP <logprob of the token> [<id>:<logprob> ...]
//
// The log-probabilities come from the raw logits the token was picked from: before temperature, penalties, logit
// bias and the other samplers.  With allowed=, only those ids follow (the server renormalises over them); without
// it, the K most likely ids.  A request without logprobs= never reaches this code.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::poly::grab_lp {

// Grab's /completion asks for up to 4096 ids per step (its lab rebuilds the hidden state from them); the server's
// OpenAI routes still cap top_logprobs at 20 before a request gets here.  A line of 4096 entries is ~75 KB, and the
// partial sort over the vocabulary costs well under a millisecond, so the cap is about the line, not the work.
constexpr int kMaxK = 4096;

struct Request {
    int k = -1;                     // -1: no LP lines (the default)
    std::vector<int32_t> allowed;   // empty: the top k
    bool on() const { return k >= 0; }
};

// The logprobs= and allowed= keys of a GEN / GENI line (a BGEN is read as GEN 1 by then).  The key=value tokens come
// after the command and its max_new; the first token without '=' ends them (the file or the ids).
inline Request parse(const std::string& line) {
    Request r;
    size_t p = line.find(' ');                       // past GEN / GENI
    if (p == std::string::npos) return r;
    while (p < line.size() && line[p] == ' ') ++p;
    p = line.find(' ', p);                           // past max_new
    while (p != std::string::npos && p < line.size()) {
        while (p < line.size() && line[p] == ' ') ++p;
        const size_t end = std::min(line.find(' ', p), line.size());
        const std::string tok = line.substr(p, end - p);
        const size_t eq = tok.find('=');
        if (tok.empty() || eq == std::string::npos) break;
        const std::string key = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (key == "logprobs") {
            char* e = nullptr;
            const long k = std::strtol(v.c_str(), &e, 10);
            r.k = (e == v.c_str() || *e != '\0' || k < 0) ? -1 : (int) std::min<long>(k, kMaxK);
        } else if (key == "allowed") {
            r.allowed.clear();
            size_t q = 0;
            while (q < v.size()) {
                const size_t c = std::min(v.find(',', q), v.size());
                char* e = nullptr;
                const std::string one = v.substr(q, c - q);
                const long id = std::strtol(one.c_str(), &e, 10);
                if (!one.empty() && *e == '\0' && id >= 0) r.allowed.push_back((int32_t) id);
                q = c + 1;
            }
        }
        p = end;
    }
    return r;
}

// The LP line for `token`, picked from `row` (n_vocab raw logits), newline included.
inline std::string line(const float* row, int n_vocab, int32_t token, const Request& r) {
    if (row == nullptr || n_vocab <= 0 || token < 0 || token >= n_vocab) return "LP nan\n";
    float mx = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, row[i]);
    double se = 0.0;
    for (int i = 0; i < n_vocab; ++i) se += std::exp((double) row[i] - (double) mx);
    const double lse = (double) mx + std::log(se);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "LP %.6f", (double) row[token] - lse);
    std::string out = buf;
    const auto add = [&](int32_t id) {
        std::snprintf(buf, sizeof(buf), " %d:%.6f", (int) id, (double) row[id] - lse);
        out += buf;
    };
    if (!r.allowed.empty()) {
        for (const int32_t id : r.allowed)
            if (id != token && id >= 0 && id < n_vocab) add(id);   // an id past the vocabulary is left off
    } else if (r.k > 0) {
        const int kk = std::min(r.k, n_vocab);
        std::vector<int32_t> ord((size_t) n_vocab);
        for (int i = 0; i < n_vocab; ++i) ord[(size_t) i] = i;
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (int j = 0; j < kk; ++j) add(ord[(size_t) j]);
    }
    out += '\n';
    return out;
}

// The probability of `token` in `row` (n_vocab raw logits): the `pick` line of --top-probs with --follow, which
// gives the probability of the text's own token even when it is not among the top N.
inline double prob(const float* row, int n_vocab, int32_t token) {
    if (row == nullptr || n_vocab <= 0 || token < 0 || token >= n_vocab) return NAN;
    float mx = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, row[i]);
    double se = 0.0;
    for (int i = 0; i < n_vocab; ++i) se += std::exp((double) row[i] - (double) mx);
    return std::exp((double) row[token] - (double) mx) / se;
}

inline void write(const float* row, int n_vocab, int32_t token, const Request& r) {
    const std::string s = line(row, n_vocab, token, r);
    std::fwrite(s.data(), 1, s.size(), stdout);
}

}  // namespace strata::poly::grab_lp
