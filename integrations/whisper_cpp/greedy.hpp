#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// The decoder callback has whisper_decode's layout: n_tokens rows, only
// the final one populated. No whisper_full sampling or extra masks.
struct Greedy {
    static constexpr int vocab = 51866, cap = 224, eot = 50257;
    static constexpr std::array<int32_t, 4> prompt{50258, 50259, 50360, 50364};
    std::array<bool, vocab> blocked{}, initial{};

    Greedy(const std::vector<int>& always, const std::vector<int>& first_only) {
        for (int id : always) blocked.at(id) = true;
        initial = blocked;
        for (int id : first_only) initial.at(id) = true;
    }

    template<class Decode>
    std::vector<int32_t> run(Decode decode) const {
        std::vector<int32_t> selected;
        selected.reserve(cap);
        const int32_t* tokens = prompt.data();
        int n = prompt.size(), past = 0;
        for (int d = 0; d < cap; ++d) {
            const float* rows = decode(tokens, n, past);
            if (!rows) throw std::runtime_error("missing logits");
            const float* scores = rows + (n - 1) * vocab;
            const auto& mask = d == 0 ? initial : blocked;
            int winner = -1;
            float best = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < vocab; ++i) {
                if (!std::isfinite(scores[i])) throw std::runtime_error("nonfinite raw logit");
                if (scores[i] > best && !mask[i]) { // lowest ID wins a tie
                    best = scores[i];
                    winner = i;
                }
            }
            if (winner < 0) throw std::runtime_error("no eligible token");
            selected.push_back(winner);
            if (winner == eot) break;
            past += n;
            tokens = &selected.back();
            n = 1;
        }
        return selected;
    }
};
