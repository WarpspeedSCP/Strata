// CPU-only tests for the disk spill tier (include/strata/core/conversation_spill.hpp): stage files, sidecar
// matching, reindexing, cleanup, budget eviction, checkpoint trimming, and the RAM cache's spill callback.
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model.
#include "strata/core/conversation_spill.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

ConversationBuffer pattern(size_t n, uint8_t seed) {
    ConversationBuffer b;
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
        return true;
    });
    return b;
}

std::vector<uint8_t> bytes_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

SessionKvSource source_from(const ConversationKv& kv) {
    std::array<std::vector<uint8_t>, 5> parts;
    const ConversationBuffer* buffers[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
    for (size_t i = 0; i < 5; ++i) {
        parts[i].resize(buffers[i]->size());
        buffers[i]->visit(0, buffers[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(parts[i].data() + at, p, n);
            return true;
        });
    }
    SessionKvSource s;
    s.format = kv.format;
    s.cells = kv.cells;
    s.heads = kv.heads;
    s.head_dim = kv.head_dim;
    s.page_size = kv.page_size;
    s.pooled_rows = kv.pooled_rows;
    s.idx_dim = kv.idx_dim;
    for (size_t i = 0; i < 5; ++i) s.sizes[i] = parts[i].size();
    s.read = [parts](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= 5 || offset > parts[part].size() || n > parts[part].size() - offset) return false;
        std::memcpy(dst, parts[part].data() + offset, n);
        return true;
    };
    s.error = [] { return std::string("source read failed"); };
    return s;
}

bool read_source(const SessionKvSource& source, ConversationKv& kv) {
    kv = {};
    kv.format = source.format;
    kv.cells = source.cells;
    kv.heads = source.heads;
    kv.head_dim = source.head_dim;
    kv.page_size = source.page_size;
    kv.pooled_rows = source.pooled_rows;
    kv.idx_dim = source.idx_dim;
    const std::array<ConversationBuffer*, 5> parts = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
    for (size_t part = 0; part < 5; ++part) {
        const size_t n = source.sizes[part];
        if (n == 0) {
            if (!source.read(part, 0, nullptr, 0)) return false;
            continue;
        }
        parts[part]->resize(n);
        if (!parts[part]->visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
                return source.read(part, at, p, c);
            })) return false;
    }
    return true;
}

ConversationCheckpoint checkpoint(const std::vector<int32_t>& ids, uint8_t seed) {
    ConversationCheckpoint c;
    c.ids = ids;
    c.gdn = bytes_of(257, seed);
    c.ple = bytes_of(73, seed + 1);
    c.tails = bytes_of(41, seed + 2);
    c.dead = bytes_of(17, seed + 3);
    c.block_pos = bytes_of(8, seed + 4);
    c.used = 100 + seed;
    return c;
}

SavedConversation part(const std::vector<int32_t>& ids, int64_t lo, int64_t hi, uint8_t seed,
                       const std::vector<size_t>& checkpoint_lengths = {}, size_t pinned = SIZE_MAX) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(200 + i);
    s.layer_lo = lo;
    s.layer_hi = hi;
    s.cvec = true;
    s.live = checkpoint(ids, seed);
    for (size_t i = 0; i < checkpoint_lengths.size(); ++i) {
        std::vector<int32_t> prefix(ids.begin(), ids.begin() + (std::ptrdiff_t) checkpoint_lengths[i]);
        s.checkpoints.push_back(checkpoint(prefix, uint8_t(seed + 10 + i)));
        s.checkpoints.back().pinned = i == pinned;
    }
    ConversationKv kv;
    kv.format = 2;
    kv.cells = (int64_t) ids.size();
    kv.heads = 1;
    kv.head_dim = 8;
    kv.page_size = 4;
    kv.pooled_rows = 2;
    kv.idx_dim = 4;
    kv.k = pattern(64, seed + 20);
    kv.v = pattern(64, seed + 21);
    kv.k_scale = pattern(16, seed + 22);
    kv.v_scale = pattern(16, seed + 23);
    kv.pooled = pattern(16, seed + 24);
    s.kv.push_back(std::move(kv));
    return s;
}

bool same_checkpoint(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails &&
           a.dead == b.dead && a.block_pos == b.block_pos && a.used == b.used && a.pinned == b.pinned &&
           a.stage_parts.empty() && b.stage_parts.empty();
}

bool same_kv(const ConversationKv& a, const ConversationKv& b) {
    return a.format == b.format && a.cells == b.cells && a.heads == b.heads && a.head_dim == b.head_dim &&
           a.page_size == b.page_size && a.pooled_rows == b.pooled_rows && a.idx_dim == b.idx_dim &&
           a.k == b.k && a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled;
}

bool same_part(const SavedConversation& a, const SavedConversation& b) {
    if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi || a.cvec != b.cvec ||
        !same_checkpoint(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() ||
        a.kv.size() != b.kv.size()) return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!same_checkpoint(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i)
        if (!same_kv(a.kv[i], b.kv[i])) return false;
    return true;
}

bool file_exists(const fs::path& p) {
    std::error_code ec;
    return fs::exists(p, ec) && !ec;
}

std::vector<SessionReadLimits> default_limits(size_t stages) {
    return std::vector<SessionReadLimits>(stages);
}

void test_round_trip_and_reindex(const fs::path& dir, const SessionFileIdentity& id) {
    const std::vector<int32_t> ids{11, 12, 13, 14, 15};
    SavedConversation stage0 = part(ids, 0, 2, 3, {2, 4}, 0);
    SavedConversation stage1 = part(ids, 2, 4, 30, {2, 4}, SIZE_MAX);
    stage0.stage_images.push_back(stage1);

    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error), "open a spill directory");
    check(tier.enabled(), "spill directory is enabled");
    check(tier.spill(stage0, error), "spill two stages");
    check(error.empty(), "spill leaves no error");
    check(tier.size() == 1, "one spilled conversation");
    const uint64_t total = tier.bytes();
    check(total > 0, "spill reports bytes");

    const std::vector<int32_t> prompt{11, 12, 13, 14, 15, 16};
    const auto match = tier.best(prompt, {}, true);
    check(match && match.tokens == 5 && match.live && match.stages == 2, "live prefix matches the sidecar");
    check(match.file_bytes == total, "match reports all stage bytes");
    const fs::path stage1_path = fs::path(match.path).replace_extension(".s1.sess");
    const uint64_t expected_peak = session_read_peak_bytes((uint64_t) fs::file_size(match.path)) +
                                   session_read_peak_bytes((uint64_t) fs::file_size(stage1_path));
    check(match.read_peak == expected_peak, "match reports the total read peak");
    SavedConversation back;
    check(tier.load(match.path, back, default_limits(2), error), "load both stages");
    check(same_part(back, stage0), "stage 0 round-trips");
    check(back.stage_images.size() == 1 && same_part(back.stage_images[0], stage1), "stage 1 round-trips");
    check(back.checkpoints[0].pinned && !back.checkpoints[1].pinned, "pinned flag is restored from the sidecar");

    ConversationSpillCache reopened;
    check(reopened.open(dir, id, 8u << 20, error), "reopen the spill directory");
    check(reopened.size() == 1 && reopened.bytes() == total, "sidecar reindex restores the entry");
    const auto again = reopened.best(prompt, {}, true);
    check(again && again.tokens == 5 && again.stages == 2, "reindexed entry still matches");
    check(again.read_peak == expected_peak, "reindexed entry reports the same total read peak");
    SavedConversation back2;
    check(reopened.load(again.path, back2, default_limits(2), error), "reindexed entry loads");
    check(same_part(back2, stage0) && back2.stage_images.size() == 1 &&
          same_part(back2.stage_images[0], stage1), "reindexed entry bytes are identical");

    // A missing later stage removes the whole conversation at open, not just the stage.
    check(file_exists(stage1_path), "the later stage file exists before removal");
    fs::remove(stage1_path);
    ConversationSpillCache wiped;
    check(wiped.open(dir, id, 8u << 20, error), "open after a stage loss");
    check(wiped.size() == 0, "a conversation with a missing stage is not indexed");
    check(wiped.stale_files_wiped() >= 1, "the stale stage set is counted");
    check(!file_exists(again.path), "stage 0 of the broken conversation is removed");
    check(!file_exists(fs::path(again.path).replace_extension(".meta")), "its sidecar is removed");
}

void test_best_prefers_checkpoint_and_cvec(const fs::path& dir, const SessionFileIdentity& id) {
    const std::vector<int32_t> ids{21, 22, 23, 24, 25, 26};
    SavedConversation image = part(ids, 0, 2, 7, {2, 4});
    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error) && tier.spill(image, error), "spill for checkpoint matching");

    const std::vector<int32_t> edited{21, 22, 23, 24, 99, 100};
    const auto checkpoint = tier.best(edited, {}, true);
    check(checkpoint && checkpoint.tokens == 4 && !checkpoint.live && checkpoint.deepest == 4,
          "an edited tail resumes at the deepest held checkpoint");
    check(!checkpoint.pinned, "an unpinned checkpoint match is not a taking match");
    const auto live = tier.best(std::vector<int32_t>{21, 22, 23, 24, 25, 26, 27}, {}, true);
    check(live && live.tokens == 6 && live.live && live.deepest == 4, "the exact live state is a taking match");
    const auto cvec_other = tier.best(std::vector<int32_t>{21, 22, 23, 24, 25, 26, 27}, {}, false);
    check(!cvec_other, "a different control-vector mode does not match");
    const auto exact = tier.best(ids, {}, true);
    check(exact && exact.tokens == 4 && !exact.live,
          "the live state is not reusable without a next token; a shallower checkpoint is");
}

void test_image_identity(const fs::path& dir, const SessionFileIdentity& id) {
    const std::vector<int32_t> ids{81, 82, 83, 84, 85};
    SavedConversation image = part(ids, 0, 2, 120, {2, 4});
    image.live.imgs = {{2, 0xabcdef1234567890ull}};
    for (auto& c : image.checkpoints) c.imgs = image.live.imgs;
    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error) && tier.spill(image, error), "spill with an image key");
    const std::vector<int32_t> prompt{81, 82, 83, 84, 85, 86};
    const auto same = tier.best(prompt, {{2, 0xabcdef1234567890ull}}, true);
    check(same && same.tokens == 5 && same.live, "matching image keys reuse the live state");
    const auto other = tier.best(prompt, {{2, 0xabcdef1234567891ull}}, true);
    check(!other, "a different image hash refuses the prefix");
    const auto missing = tier.best(prompt, {}, true);
    check(!missing, "a cached image in the prefix requires the request's image");
}

void test_budget_eviction(const fs::path& dir, const SessionFileIdentity& id) {
    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error), "open for two spills");
    SavedConversation a = part({31, 32, 33, 34}, 0, 2, 40);
    SavedConversation b = part({41, 42, 43, 44, 45}, 0, 2, 50);
    check(tier.spill(a, error) && tier.spill(b, error), "spill two conversations");
    check(tier.size() == 2, "both conversations are indexed");
    const uint64_t total = tier.bytes();
    const auto match_a = tier.best(std::vector<int32_t>{31, 32, 33, 34, 35}, {}, true);
    const auto match_b = tier.best(std::vector<int32_t>{41, 42, 43, 44, 45, 46}, {}, true);
    check(match_a && match_b, "both conversations match before eviction");

    ConversationSpillCache tight;
    check(tight.open(dir, id, total - 1, error), "reopen with a budget below the two files together");
    check(tight.size() == 1, "the tighter budget evicts the oldest entry");
    check(tight.disk_evictions() == 1, "the eviction is counted");
    check(!file_exists(match_a.path) && !file_exists(fs::path(match_a.path).replace_extension(".meta")),
          "every file of the evicted conversation is removed");
    check(file_exists(match_b.path), "the newer conversation's stage file stays");
}

void test_trim(const fs::path& dir, const SessionFileIdentity& id) {
    std::vector<int32_t> ids;
    for (int32_t i = 0; i < 40; ++i) ids.push_back(51 + i);
    SavedConversation image = part(ids, 0, 2, 60, {10, 20, 30, 40}, 1);
    SavedConversation later = part(ids, 2, 4, 70, {10, 20, 30, 40}, 1);
    image.stage_images.push_back(later);
    conversation_spill_trim_checkpoints(image);
    check(image.checkpoints.size() == 3, "trim keeps the shallowest, deepest and pinned checkpoints");
    check(image.checkpoints[0].ids.size() == 10 && image.checkpoints[1].ids.size() == 20 &&
          image.checkpoints[2].ids.size() == 40, "trim preserves their original order");
    check(image.stage_images.size() == 1 && image.stage_images[0].checkpoints.size() == 3 &&
          image.stage_images[0].checkpoints[0].ids.size() == 10 &&
          image.stage_images[0].checkpoints[1].ids.size() == 20 &&
          image.stage_images[0].checkpoints[2].ids.size() == 40,
          "trim removes the same positions from every stage");

    SavedConversation unpinned = part(ids, 0, 2, 80, {10, 20, 30, 40});
    conversation_spill_trim_checkpoints(unpinned);
    check(unpinned.checkpoints.size() == 2 && unpinned.checkpoints[0].ids.size() == 10 &&
          unpinned.checkpoints[1].ids.size() == 40, "without a pin it keeps two positions");

    SavedConversation mismatched = part(ids, 0, 2, 90, {10, 20, 30, 40});
    mismatched.stage_images.push_back(part(ids, 2, 4, 91, {10, 20, 30}));
    conversation_spill_trim_checkpoints(mismatched);
    check(mismatched.checkpoints.size() == 4 && mismatched.stage_images[0].checkpoints.size() == 3,
          "a stage with a different chain leaves every chain untrimmed");

    (void) dir;
    (void) id;
}

void test_source_spill(const fs::path& dir, const SessionFileIdentity& id) {
    const std::vector<int32_t> ids{91, 92, 93, 94, 95};
    SavedConversation meta0 = part(ids, 0, 2, 3, {2, 4}, 0);
    SavedConversation meta1 = part(ids, 2, 4, 30, {2, 4}, 0);
    const ConversationKv want0 = meta0.kv[0];
    const ConversationKv want1 = meta1.kv[0];
    meta0.kv.clear();
    meta1.kv.clear();

    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error), "open for a source spill");
    std::vector<SavedConversation> metas;
    metas.push_back(std::move(meta0));
    metas.push_back(std::move(meta1));
    std::vector<std::vector<SessionKvSource>> sources;
    sources.push_back({source_from(want0)});
    sources.push_back({source_from(want1)});
    const bool spilled = tier.spill_sources(std::move(metas), std::move(sources), error);
    if (!spilled) std::fprintf(stderr, "source spill error: %s\n", error.c_str());
    check(spilled, "spill two stages from sources");
    check(error.empty() && tier.size() == 1, "source spill indexes one conversation");

    const std::vector<int32_t> prompt{91, 92, 93, 94, 95, 96};
    const auto match = tier.best(prompt, {}, true);
    check(match && match.tokens == 5 && match.stages == 2, "source spill matches the live prefix");
    check(match.read_peak > 0, "source spill reports a read peak");
    check(file_exists(match.path) && file_exists(fs::path(match.path).replace_extension(".s1.sess")) &&
          file_exists(fs::path(match.path).replace_extension(".meta")), "source spill writes both stages and a sidecar");

    SavedConversation back;
    check(tier.load(match.path, back, default_limits(2), error), "load a source spill");
    check(back.live.ids == ids && back.kv.size() == 1 && same_kv(back.kv[0], want0),
          "source spill round-trips the streamed K/V");
    check(back.checkpoints.size() == 2 && back.checkpoints[0].pinned && !back.checkpoints[1].pinned,
          "source spill keeps the checkpoint metadata");

    std::vector<ConversationSpillStage> stages;
    check(tier.prepare_stream(match.path, default_limits(2), stages, error), "prepare a streamed source spill");
    check(stages.size() == 2 && stages[0].meta.kv.empty() && stages[1].meta.kv.empty(),
          "prepare returns metadata without K/V for every stage");
    check(stages[0].meta.live.ids == ids && stages[0].meta.checkpoints.size() == 2,
          "prepare returns the conversation metadata");
    check(stages[0].headers.size() == 1 && stages[1].headers.size() == 1,
          "prepare returns one header per stage layer");
    const std::array<const ConversationBuffer*, 5> want_parts = {&want0.k, &want0.v, &want0.k_scale,
                                                                  &want0.v_scale, &want0.pooled};
    for (size_t i = 0; i < 5; ++i)
        check(stages[0].headers[0].sizes[i] == want_parts[i]->size(), "prepare header part size");

    std::vector<ConversationKv> streamed;
    size_t done_count = 0;
    check(tier.load_stream(match.path, stages, default_limits(2),
                           [&](size_t stage, size_t layer, const SessionKvSource& src) {
                               check(layer == 0, "one K/V layer per source stage");
                               ConversationKv kv;
                               if (!read_source(src, kv)) return false;
                               streamed.push_back(std::move(kv));
                               return true;
                           },
                           [&](size_t, ConversationSpillStage&) { ++done_count; return true; }, error),
          "load a streamed source spill");
    check(streamed.size() == 2 && done_count == 2, "streamed load completes both stages");
    check(same_kv(streamed[0], want0) && same_kv(streamed[1], want1), "streamed K/V equals both sources");

    auto bad_sizes = stages;
    ++bad_sizes[0].headers[0].sizes[0];
    auto bad_limits = default_limits(2);
    bad_limits[0].max_kv_bytes.resize(1);
    bad_limits[0].max_kv_bytes[0] = stages[0].headers[0].sizes;
    size_t bad_calls = 0;
    check(!tier.load_stream(match.path, bad_sizes, bad_limits,
                            [&](size_t, size_t, const SessionKvSource&) { ++bad_calls; return true; },
                            [&](size_t, ConversationSpillStage&) { return true; }, error),
          "streamed load rejects a changed size before the callback");
    check(bad_calls == 0, "changed size fails before any layer callback");

    const fs::path stage1_path = fs::path(match.path).replace_extension(".s1.sess");
    std::vector<char> corrupt;
    {
        std::ifstream in(stage1_path, std::ios::binary);
        corrupt.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    corrupt[corrupt.size() - 17] ^= 1;
    {
        std::ofstream out(stage1_path, std::ios::binary | std::ios::trunc);
        out.write(corrupt.data(), (std::streamsize) corrupt.size());
    }
    std::vector<ConversationSpillStage> failed_stages;
    check(!tier.prepare_stream(match.path, default_limits(2), failed_stages, error),
          "prepare rejects a corrupted later stage");
    check(failed_stages.empty(), "failed prepare leaves its stages empty");
}

void test_lru_eviction(const fs::path& dir, const SessionFileIdentity& id) {
    ConversationSpillCache measure;
    std::string error;
    check(measure.open(dir / "measure", id, 8u << 20, error), "open to measure one spill");
    SavedConversation a = part({31, 32, 33, 34}, 0, 2, 40);
    SavedConversation b = part({41, 42, 43, 44}, 0, 2, 50);
    SavedConversation c = part({51, 52, 53, 54}, 0, 2, 60);
    SavedConversation d = part({61, 62, 63, 64}, 0, 2, 70);
    check(measure.spill(a, error), "measure one spill");
    const uint64_t unit = measure.bytes();
    check(unit > 0, "a spill has a size");

    ConversationSpillCache tier;
    check(tier.open(dir / "lru", id, unit * 3, error), "open for three spills");
    check(tier.spill(a, error) && tier.spill(b, error) && tier.spill(c, error), "spill three conversations");
    check(tier.size() == 3, "three conversations fit");
    const auto match_b = tier.best(std::vector<int32_t>{41, 42, 43, 44, 45}, {}, true);
    SavedConversation loaded;
    check(match_b && tier.load(match_b.path, loaded, default_limits(1), error),
          "load the middle conversation");
    check(tier.spill(d, error), "spill a fourth conversation");
    check(tier.size() == 3, "the fourth spill evicts one entry");
    check(!tier.best(std::vector<int32_t>{31, 32, 33, 34, 35}, {}, true),
          "the least recently used conversation is evicted");
    check(tier.best(std::vector<int32_t>{41, 42, 43, 44, 45}, {}, true) &&
          tier.best(std::vector<int32_t>{51, 52, 53, 54, 55}, {}, true) &&
          tier.best(std::vector<int32_t>{61, 62, 63, 64, 65}, {}, true),
          "the loaded and newer conversations stay");

    // load_stream promotes the entry it restores: the next spill evicts the older, not it
    ConversationSpillCache streamed;
    check(streamed.open(dir / "stream-lru", id, unit * 2, error), "open for two streamed spills");
    SavedConversation sa = part({81, 82, 83, 84}, 0, 2, 91);
    SavedConversation sb = part({85, 86, 87, 88}, 0, 2, 92);
    SavedConversation sc = part({89, 90, 91, 92}, 0, 2, 93);
    check(streamed.spill(sa, error) && streamed.spill(sb, error), "spill two before a streamed load");
    const auto match_a = streamed.best(std::vector<int32_t>{81, 82, 83, 84, 85}, {}, true);
    std::vector<ConversationSpillStage> stages;
    check(match_a && streamed.prepare_stream(match_a.path, default_limits(1), stages, error),
          "prepare one streamed entry");
    size_t done = 0;
    check(streamed.load_stream(match_a.path, stages, default_limits(1),
                               [](size_t, size_t, const SessionKvSource& src) {
                                   ConversationKv kv;
                                   return read_source(src, kv);
                               },
                               [&](size_t, ConversationSpillStage&) { ++done; return true; }, error),
          "streamed load promotes its entry");
    check(done == 1 && streamed.spill(sc, error), "spill a third after the streamed load");
    check(streamed.size() == 2 &&
          streamed.best(std::vector<int32_t>{81, 82, 83, 84, 85}, {}, true) &&
          streamed.best(std::vector<int32_t>{89, 90, 91, 92, 93}, {}, true) &&
          !streamed.best(std::vector<int32_t>{85, 86, 87, 88, 89}, {}, true),
          "the streamed entry stays and the older one is evicted");
}

void test_duplicate_spill(const fs::path& dir, const SessionFileIdentity& id) {
    const std::vector<int32_t> ids{71, 72, 73, 74, 75};
    SavedConversation a = part(ids, 0, 2, 80, {2, 4});
    SavedConversation b = part(ids, 0, 2, 90, {2, 4});
    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error), "open for duplicate spills");
    check(tier.spill(a, error), "spill the first copy");
    const auto first = tier.best(std::vector<int32_t>{71, 72, 73, 74, 75, 76}, {}, true);
    check(first && tier.size() == 1, "the first copy is indexed");
    check(tier.spill(b, error), "spill the newer copy");
    check(tier.size() == 1, "the newer copy replaces the first");
    check(!file_exists(first.path), "the first copy's files are removed");
    const auto second = tier.best(std::vector<int32_t>{71, 72, 73, 74, 75, 76}, {}, true);
    check(second && second.tokens == 5, "the newer copy still matches");
}

void test_cache_callback(const fs::path& dir, const SessionFileIdentity& id) {
    ConversationSpillCache tier;
    std::string error;
    check(tier.open(dir, id, 8u << 20, error), "open for the RAM-cache callback");
    SavedConversation a = part({61, 62, 63, 64}, 0, 2, 100);
    SavedConversation b = part({71, 72, 73, 74, 75}, 0, 2, 110);
    ConversationCache cache(a.bytes() + b.bytes() + 4096, 1);
    bool spilled = false;
    cache.set_spill([&](SavedConversation&& image) {
        std::string spill_error;
        check(tier.spill(image, spill_error), "the cache callback spills an evicted image");
        spilled = true;
    });
    check(cache.put(std::move(a)), "park the first conversation");
    check(cache.put(std::move(b)), "park the second, evicting the first");
    check(spilled && cache.size() == 1 && cache.evictions() == 1, "make_room called the spill callback");
    const auto hit = tier.best(std::vector<int32_t>{61, 62, 63, 64, 65}, {}, true);
    check(hit && hit.tokens == 4, "the evicted conversation is on disk");

    check(cache.spill_all() == 1, "shutdown spills the remaining parked conversation");
    check(cache.size() == 0 && tier.size() == 2, "spill_all hands every entry to the disk tier");
}

} // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    const SessionFileIdentity id{0x123456789abcdef0ull, 0x0fedcba987654321ull};
    test_round_trip_and_reindex(root / "round", id);
    test_best_prefers_checkpoint_and_cvec(root / "best", id);
    test_image_identity(root / "images", id);
    test_budget_eviction(root / "budget", id);
    test_trim(root / "trim", id);
    test_source_spill(root / "source", id);
    test_lru_eviction(root / "lru", id);
    test_duplicate_spill(root / "duplicate", id);
    test_cache_callback(root / "callback", id);
    fs::remove_all(root);
    std::printf("conversation_spill_test: %d checks passed\n", checks);
    return 0;
}
