// spqr_2cut.cpp
// Compile on macOS:
//   clang++ -O3 -std=c++17 -shared -fPIC spqr_2cut.cpp \
//     -I/usr/local/include -L/usr/local/lib -lOGDF -lCOIN \
//     -Wl,-rpath,/usr/local/lib -o libspqr2cut.dylib

#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/basic/simple_graph_alg.h>
#include <ogdf/decomposition/StaticSPQRTree.h>
#include <ogdf/decomposition/Skeleton.h>

#include <algorithm>
#include <unordered_map>
#include <vector>

extern "C" {

// Computes 2 linear-time O(V + E) SPQR-based 2-cut features per vertex:
//   out_is_2cut[v]:         1.0 if v is a pole of any virtual edge (part of a 2-cut)
//   out_sep_pair_count[v]:  number of virtual edges / separation pairs incident to v,
//                           normalized by max(1, max_count)
void compute_2cut_spqr(
    int n,
    int m,
    const int *edges_u,
    const int *edges_v,
    float *out_is_2cut,
    float *out_sep_pair_count
) {
    for (int i = 0; i < n; ++i) {
        out_is_2cut[i] = 0.0f;
        out_sep_pair_count[i] = 0.0f;
    }
    if (n < 4 || m < 4) return;

    ogdf::Graph G;
    std::vector<ogdf::node> nodes(n);
    for (int i = 0; i < n; ++i) {
        nodes[i] = G.newNode();
    }
    for (int i = 0; i < m; ++i) {
        int u = edges_u[i], v = edges_v[i];
        if (u != v && u >= 0 && u < n && v >= 0 && v < n) {
            G.newEdge(nodes[u], nodes[v]);
        }
    }

    // Track original vertex IDs
    ogdf::NodeArray<int> orig_id(G);
    for (int i = 0; i < n; ++i) {
        orig_id[nodes[i]] = i;
    }

    // Compute biconnected components in O(V + E)
    ogdf::EdgeArray<int> bcc_id(G);
    int num_bcc = ogdf::biconnectedComponents(G, bcc_id);

    std::vector<std::vector<std::pair<int, int>>> bcc_edges(num_bcc);
    for (ogdf::edge e : G.edges) {
        int cid = bcc_id[e];
        bcc_edges[cid].emplace_back(orig_id[e->source()], orig_id[e->target()]);
    }

    std::vector<int> pair_count(n, 0);

    for (int cid = 0; cid < num_bcc; ++cid) {
        const auto &elist = bcc_edges[cid];
        if (elist.size() < 4) continue;

        // Build standalone biconnected component graph B
        ogdf::Graph B;
        std::unordered_map<int, ogdf::node> local_node;
        std::unordered_map<ogdf::node, int> back_id;

        auto get_node = [&](int vid) {
            auto it = local_node.find(vid);
            if (it != local_node.end()) return it->second;
            ogdf::node bn = B.newNode();
            local_node[vid] = bn;
            back_id[bn] = vid;
            return bn;
        };

        for (const auto &p : elist) {
            B.newEdge(get_node(p.first), get_node(p.second));
        }

        if (B.numberOfNodes() < 4) continue;

        // OGDF requires the graph to be biconnected (guaranteed here)
        ogdf::StaticSPQRTree spqr(B);

        // Every edge in the SPQR tree corresponds to a virtual edge (separation pair)
        const ogdf::Graph &T = spqr.tree();
        for (ogdf::edge te : T.edges) {
            ogdf::node u_tree = te->source();
            const ogdf::Skeleton &skel = spqr.skeleton(u_tree);
            ogdf::edge ve = spqr.skeletonEdgeSrc(te);
            if (ve == nullptr) continue;

            ogdf::node pole1 = skel.original(ve->source());
            ogdf::node pole2 = skel.original(ve->target());

            int id1 = back_id[pole1];
            int id2 = back_id[pole2];

            out_is_2cut[id1] = 1.0f;
            out_is_2cut[id2] = 1.0f;
            pair_count[id1]++;
            pair_count[id2]++;
        }
    }

    int max_cnt = *std::max_element(pair_count.begin(), pair_count.end());
    float denom = static_cast<float>(std::max(max_cnt, 1));
    for (int i = 0; i < n; ++i) {
        out_sep_pair_count[i] = static_cast<float>(pair_count[i]) / denom;
    }
}

} // extern "C"
