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
#include <utility>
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

namespace detail {
// "<head> <logprob of token> [<id>:<logprob> ...]\n" over `row` (n_vocab raw logits): the ids of `allowed`, or else
// the k most likely (ties by the lower id).  Shared by the LP and PLP lines, so both list the same ids.
inline std::string entries(const char* head, const float* row, int n_vocab, int32_t token, int k,
                           const std::vector<int32_t>& allowed) {
    if (row == nullptr || n_vocab <= 0 || token < 0 || token >= n_vocab) return std::string(head) + " nan\n";
    float mx = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, row[i]);
    double se = 0.0;
    for (int i = 0; i < n_vocab; ++i) se += std::exp((double) row[i] - (double) mx);
    const double lse = (double) mx + std::log(se);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s %.6f", head, (double) row[token] - lse);
    std::string out = buf;
    const auto add = [&](int32_t id) {
        std::snprintf(buf, sizeof(buf), " %d:%.6f", (int) id, (double) row[id] - lse);
        out += buf;
    };
    if (!allowed.empty()) {
        for (const int32_t id : allowed)
            if (id != token && id >= 0 && id < n_vocab) add(id);   // an id past the vocabulary is left off
    } else if (k > 0) {
        const int kk = std::min(k, n_vocab);
        std::vector<int32_t> ord((size_t) n_vocab);
        for (int i = 0; i < n_vocab; ++i) ord[(size_t) i] = i;
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (int j = 0; j < kk; ++j) add(ord[(size_t) j]);
    }
    out += '\n';
    return out;
}
}  // namespace detail

// The key=value tokens of a GEN / GENI line (a BGEN is read as GEN 1 by then): they come after the command and its
// max_new; the first token without '=' ends them (the file or the ids).
inline std::vector<std::pair<std::string, std::string>> keys(const std::string& line) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t p = line.find(' ');                       // past GEN / GENI
    if (p == std::string::npos) return out;
    while (p < line.size() && line[p] == ' ') ++p;
    p = line.find(' ', p);                           // past max_new
    while (p != std::string::npos && p < line.size()) {
        while (p < line.size() && line[p] == ' ') ++p;
        const size_t end = std::min(line.find(' ', p), line.size());
        const std::string tok = line.substr(p, end - p);
        const size_t eq = tok.find('=');
        if (tok.empty() || eq == std::string::npos) break;
        out.emplace_back(tok.substr(0, eq), tok.substr(eq + 1));
        p = end;
    }
    return out;
}

// A whole number >= 0 written alone, or -1.
inline long long whole(const std::string& v) {
    char* e = nullptr;
    const long long x = std::strtoll(v.c_str(), &e, 10);
    return (e == v.c_str() || *e != '\0' || x < 0) ? -1 : x;
}

// The logprobs= and allowed= keys of a GEN / GENI line.
inline Request parse(const std::string& line) {
    Request r;
    for (const auto& [key, v] : keys(line)) {
        if (key == "logprobs") {
            const long long k = whole(v);
            r.k = k < 0 ? -1 : (int) std::min<long long>(k, kMaxK);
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
    }
    return r;
}

// Prompt probabilities: a text scored in one pass (Grab's lab).  A GEN line may carry plogprobs=K (0..kMaxK) and
// pfrom=F (1 <= F < the prompt's length).  The engine then reads the prompt from position F-1 on with the logits of
// every row (Engine::eval_all_logits, as poly_logits_dump reads a text) and, before the answer, writes one line for
// each prompt token from F on, in order:
//
//   PLP <logprob of that prompt token> [<id>:<logprob> ...]     (the K most likely ids, as in an LP line)
//
// The cached part of the prompt is reused only up to F-1.  The engine must have been started with
// --grab-prompt-probs (Options::all_logits, ~32 rows of logits more on the card); its INFO then says prompt_logprobs=1.
struct Prompt {
    int k = -1;          // -1: no PLP lines (the default)
    int64_t from = 0;    // the first prompt token scored
    bool on() const { return k >= 0; }
};

inline Prompt parse_prompt(const std::string& line) {
    Prompt p;
    long long k = -1, from = -1;
    for (const auto& [key, v] : keys(line)) {
        if (key == "plogprobs") k = whole(v);
        else if (key == "pfrom") from = whole(v);
    }
    if (k >= 0 && from >= 1) {
        p.k = (int) std::min<long long>(k, kMaxK);
        p.from = (int64_t) from;
    }
    return p;
}

// Was the engine started with --grab-prompt-probs?
inline bool& prompt_enabled() {
    static bool on = false;
    return on;
}

// The PLP line of the prompt token `token` at position `pos`, scored from `row` (the logits after the token before
// it): "PLP <pos> <lp> id:lp ...", the position first so a reader can tell a line it already has.
inline std::string prompt_line(const float* row, int n_vocab, int64_t pos, int32_t token, int k) {
    static const std::vector<int32_t> none;
    return detail::entries(("PLP " + std::to_string(pos)).c_str(), row, n_vocab, token, k, none);
}

// The LP line for `token`, picked from `row` (n_vocab raw logits), newline included.
inline std::string line(const float* row, int n_vocab, int32_t token, const Request& r) {
    return detail::entries("LP", row, n_vocab, token, r.k, r.allowed);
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
