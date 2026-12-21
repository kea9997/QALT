// Greedy-only use of the Glimmer Turbo probability estimator.
// The NET_P coefficients and their MIT notice are in selector.inc.
// This estimator chooses which tokens to evaluate, never which to emit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
constexpr float w[] = {
#include "selector.inc"
};
static_assert(sizeof(w) / sizeof(float) == 484);
void score(const float *f, float *y) {
  for (int k = 0; k < 4; k++)
    y[k] = w[480 + k];
  for (int j = 0; j < 24; j++) {
    float s = w[360 + j];
    for (int i = 0; i < 15; i++)
      s += w[15 * j + i] * f[i];
    s = std::tanh(s);
    for (int k = 0; k < 4; k++)
      y[k] += w[384 + 24 * k + j] * s;
  }
}
struct Edge {
  float mass;
  int parent, token, rank;
  bool operator<(const Edge &o) const { return mass < o.mass; }
};
struct Hit {
  int at, n;
};
} // namespace
extern "C" int select16(const float *lattice, const int *history, int length,
                        int *out, float temp, float entropy) {
  if (length < 1 || length > 131072 || !(temp > 0))
    return -1;
  try {
    // At most 17 pushes and one pop per level. Preserve heap ordering,
    // including the ordering of equal priorities, without per-step growth.
    std::array<Edge, 15 * 16 + 1> queue;
    auto last = queue.begin();
    std::vector<Hit> hits[16];
    auto tokens = out, depth = out + 16, mask = out + 32, parents = out + 48;
    tokens[0] = history[length - 1];
    depth[0] = 0;
    mask[0] = 1;
    parents[0] = -1;
    for (int i = length - 2; i >= 0 && hits[0].size() < 4096; i--) {
      if (history[i] != tokens[0])
        continue;
      int n = 1;
      while (n < 32 && n <= i && history[i - n] == history[length - 1 - n])
        n++;
      hits[0].push_back({i, n});
    }
    int rank = 0;
    float mass = 1;
    for (int node = 0; node < 15; node++) {
      int d = depth[node];
      const float *ids = lattice + d * 272;
      float a[17] = {}, sum = 0;
      for (int k = 0; k < 16; k++) {
        if (rank >= 0)
          a[k] = ids[16 + rank * 16 + k];
        else
          for (int t = 0; t < 16; t++)
            a[k] += ids[16 + t * 16 + k] / 16;
        a[k] /= temp;
      }
      float mx = *std::max_element(a, a + 16);
      for (int k = 0; k < 16; k++)
        sum += std::exp(a[k] - mx);
      int len = 0, next = -1, agree = 0, total = 0;
      for (auto h : hits[node])
        if (h.n >= 2 && h.n > len) {
          len = h.n;
          next = history[h.at + 1];
        }
      if (len)
        for (auto h : hits[node])
          if (h.n >= std::min(len, 4)) {
            total++;
            agree += history[h.at + 1] == next;
          }
      float first = -99, second = -99, ent = 0;
      int match = -1;
      const float logsum = mx + std::log(sum);
      for (int k = 0; k < 16; k++) {
        a[k] -= logsum;
        ent -= a[k] * std::exp(a[k]);
        if (a[k] > first) {
          second = first;
          first = a[k];
        } else
          second = std::max(second, a[k]);
        if (int(ids[k]) == next)
          match = k;
      }
      // Keep the root and short alternatives unchanged. Once a path
      // reaches half the proposal budget, modestly favor continuing it.
      // These scores affect scheduling only. The target verifies each edge.
      const bool deep = d >= 7;
      const float f[] = {d / 15.f,
                         std::log1p(float(d)),
                         float(d == 0),
                         float(rank >= 0),
                         std::log1p(float(len)),
                         float(len >= 8),
                         float(len >= 32),
                         total ? float(agree) / total : 0.f,
                         std::log1p(float(total)),
                         float(match >= 0),
                         match < 0 ? -2 : std::max(-10.f, a[match]) / 5,
                         first,
                         second / 5,
                         ent,
                         deep ? entropy + .7f : entropy};
      float y[4];
      score(f, y);
      const float scale = std::exp(y[0]);
      for (int k = 0; k < 16; k++)
        a[k] = a[k] * scale + (k == match ? y[1] : 0);
      int count = 16;
      if (next >= 0 && match < 0)
        a[count++] = y[2] - 3;
      mx = std::max(y[3] - 2, *std::max_element(a, a + count));
      sum = std::exp(y[3] - 2 - mx);
      for (int k = 0; k < count; k++) {
        a[k] = std::exp(a[k] - mx);
        sum += a[k];
      }
      for (int k = 0; k < count; ++k) {
        *last++ = {mass * a[k] / sum * (deep ? 1.05f : 1.f), node,
                   k == 16 ? next : int(ids[k]), k == 16 ? -1 : k};
        std::push_heap(queue.begin(), last);
      }
      std::pop_heap(queue.begin(), last);
      const auto e = *--last;
      int j = node + 1;
      parents[j] = e.parent;
      tokens[j] = e.token;
      depth[j] = depth[e.parent] + 1;
      mask[j] = mask[e.parent] | (1 << j);
      for (auto h : hits[e.parent])
        if (h.at + 2 < length && history[h.at + 1] == e.token)
          hits[j].push_back({h.at + 1, std::min(h.n + 1, 32)});
      rank = e.rank;
      mass = e.mass;
    }
    return 0;
  } catch (...) {
    return 1;
  }
}
