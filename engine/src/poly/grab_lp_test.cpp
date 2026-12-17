// Host-only test of grab_lp.hpp (Grab layer, docs/GRAB.md): the GEN keys and the LP line strata-poly writes.
#include "grab_lp.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace gl = strata::poly::grab_lp;

static int failed = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failed;
    }
}

static double lp_of(const std::vector<float>& row, int id) {
    double mx = row[0];
    for (float v : row) mx = std::max(mx, (double) v);
    double se = 0.0;
    for (float v : row) se += std::exp((double) v - mx);
    return (double) row[(size_t) id] - (mx + std::log(se));
}

static std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof(b), f, v);
    return b;
}

int main() {
    // keys as the server writes them (server.py sampling_keys), with the ids after them
    {
        const gl::Request r = gl::parse("GEN 8 temperature=0 logprobs=5 seed=3 1,2,3");
        expect(r.on() && r.k == 5 && r.allowed.empty(), "logprobs=5 read");
    }
    {
        const gl::Request r = gl::parse("GEN 1 logprobs=0 allowed=7,9,11 5,6");
        expect(r.k == 0 && r.allowed == std::vector<int32_t>{7, 9, 11}, "allowed ids read");
    }
    expect(!gl::parse("GEN 8 temperature=0.7 1,2,3").on(), "no logprobs key: off");
    expect(!gl::parse("GENI 4 image_pad=9 /tmp/x.bin 1,2").on(), "GENI without the key: off");
    expect(gl::parse("GENI 4 image_pad=9 logprobs=2 /tmp/x.bin 1,2").k == 2, "GENI with the key");
    expect(!gl::parse("GEN 8 logprobs=-1 1,2").on(), "negative K: off");
    expect(!gl::parse("GEN 8 logprobs=x 1,2").on(), "bad K: off");
    expect(gl::parse("GEN 8 logprobs=99 1,2").k == 99, "K up to the cap kept");
    expect(gl::parse("GEN 8 logprobs=4096 1,2").k == 4096, "K 4096 kept");
    expect(gl::parse("GEN 8 logprobs=99999 1,2").k == gl::kMaxK, "K capped at kMaxK");
    expect(!gl::parse("GEN 8 1,2 logprobs=3").on(), "a key after the ids is not a key");
    expect(!gl::parse("GEN").on() && !gl::parse("").on(), "short lines");

    const std::vector<float> row = {1.0f, 3.0f, 2.0f, -1.0f, 3.0f};
    {
        // prompt probabilities: plogprobs=K and pfrom=F, both needed, F at least 1
        const gl::Prompt p = gl::parse_prompt("GEN 1 temperature=0 plogprobs=4096 pfrom=7 1,2,3,4,5,6,7,8");
        expect(p.on() && p.k == 4096 && p.from == 7, "plogprobs and pfrom read");
        expect(gl::parse_prompt("GEN 1 plogprobs=99999 pfrom=1 1,2").k == gl::kMaxK, "plogprobs capped at kMaxK");
        expect(gl::parse_prompt("GEN 1 plogprobs=0 pfrom=1 1,2").on(), "plogprobs=0: the prompt token alone");
        expect(!gl::parse_prompt("GEN 1 plogprobs=5 1,2").on(), "no pfrom: off");
        expect(!gl::parse_prompt("GEN 1 plogprobs=5 pfrom=0 1,2").on(), "pfrom 0 (nothing before it): off");
        expect(!gl::parse_prompt("GEN 1 pfrom=3 1,2,3,4").on(), "no plogprobs: off");
        expect(!gl::parse_prompt("GEN 1 plogprobs=x pfrom=1 1,2").on(), "bad K: off");
        expect(!gl::parse_prompt("GEN 1 1,2 plogprobs=3 pfrom=1").on(), "keys after the ids are not keys");
        expect(!gl::parse("GEN 1 plogprobs=3 pfrom=1 1,2").on(), "prompt keys do not turn on LP lines");
        expect(!gl::parse_prompt("GEN 1 logprobs=3 1,2").on(), "LP keys do not turn on PLP lines");
    }
    {
        // the PLP line lists what an LP line lists, under its own name
        gl::Request r;
        r.k = 3;
        const std::string lp = gl::line(row.data(), (int) row.size(), 2, r);
        const std::string plp = gl::prompt_line(row.data(), (int) row.size(), 7, 2, 3);
        expect(plp == "PLP 7" + lp.substr(2), "PLP = its position and LP's entries");
        expect(gl::prompt_line(row.data(), (int) row.size(), 4, 9, 3) == "PLP 4 nan\n", "PLP token past the vocabulary");
    }
    {
        gl::Request r;
        r.k = 0;
        const std::string got = gl::line(row.data(), (int) row.size(), 2, r);
        expect(got == "LP " + fmt("%.6f", lp_of(row, 2)) + "\n", "K=0: the token alone");
    }
    {
        gl::Request r;
        r.k = 3;
        const std::string want = "LP " + fmt("%.6f", lp_of(row, 0)) + " 1:" + fmt("%.6f", lp_of(row, 1)) + " 4:" +
                                 fmt("%.6f", lp_of(row, 4)) + " 2:" + fmt("%.6f", lp_of(row, 2)) + "\n";
        expect(gl::line(row.data(), (int) row.size(), 0, r) == want, "top 3, ties by the lower id");
    }
    {
        gl::Request r;
        r.k = 10;
        const std::string got = gl::line(row.data(), (int) row.size(), 1, r);
        int entries = 0;
        for (char c : got) entries += c == ':';
        expect(entries == 5, "K past the vocabulary: every id once");
    }
    {
        gl::Request r;
        r.k = 0;
        r.allowed = {4, 1, 99, 3};
        const std::string want = "LP " + fmt("%.6f", lp_of(row, 1)) + " 4:" + fmt("%.6f", lp_of(row, 4)) + " 3:" +
                                 fmt("%.6f", lp_of(row, 3)) + "\n";
        expect(gl::line(row.data(), (int) row.size(), 1, r) == want, "allowed: in order, token and bad ids left off");
    }
    {
        gl::Request r;
        r.k = 1;
        expect(gl::line(nullptr, 5, 1, r) == "LP nan\n", "no logits: nan");
        expect(gl::line(row.data(), (int) row.size(), 5, r) == "LP nan\n", "token past the vocabulary: nan");
    }
    {
        // probabilities add up to one over the whole vocabulary
        gl::Request r;
        r.k = 5;
        const std::string got = gl::line(row.data(), (int) row.size(), 0, r);
        double sum = 0.0;
        size_t p = got.find(' ', 3);
        while (p != std::string::npos) {
            const size_t c = got.find(':', p);
            sum += std::exp(std::atof(got.c_str() + c + 1));
            p = got.find(' ', c);
        }
        expect(std::fabs(sum - 1.0) < 1e-5, "the top entries of the whole vocabulary sum to 1");
    }
    {
        // a large vocabulary with big logits stays finite
        std::vector<float> big(248320, -30.0f);
        big[12345] = 80.0f;
        gl::Request r;
        r.k = 2;
        const std::string got = gl::line(big.data(), (int) big.size(), 12345, r);
        expect(got == "LP 0.000000 12345:0.000000 0:-110.000000\n", "large vocabulary");
    }
    {
        // Grab's 4096: every entry of a 248k vocabulary row, in order, and the token's own probability
        std::vector<float> big(248320);
        for (size_t i = 0; i < big.size(); ++i) big[i] = (float) ((i * 2654435761u) % 10007) / 1000.0f;
        gl::Request r;
        r.k = 4096;
        const std::string got = gl::line(big.data(), (int) big.size(), 7, r);
        int entries = 0;
        for (char c : got) entries += c == ':';
        expect(entries == 4096, "K 4096 gives 4096 entries");
        expect(got.size() < 4096 * 24, "a 4096 line stays under ~100 KB");
        const double p = gl::prob(big.data(), (int) big.size(), 7);
        expect(std::fabs(std::log(p) - lp_of(big, 7)) < 1e-6, "prob() is the token's own probability");
        expect(std::isnan(gl::prob(big.data(), (int) big.size(), -1)), "prob() of no token: nan");
    }
    if (failed == 0) std::printf("grab_lp_test: ok\n");
    return failed == 0 ? 0 : 1;
}
