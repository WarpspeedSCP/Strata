// A durable disk tier for --serve's parked conversations: when the RAM cache evicts a conversation, the spill
// callback writes it as one ordinary session file per layer-split stage plus a small metadata sidecar, and a later
// request whose token/image prefix it matches reads it back. The session files use conversation_file.hpp's format and
// model/config identity; the sidecar holds only the token/image metadata, so matching never reads K/V.
//
// Host code only (no CUDA).
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace strata::core {

struct ConversationSpillMatch {
    std::string path;          // stage 0 session file
    uint64_t file_bytes = 0;   // all stage files together
    uint64_t read_peak = 0;    // sum of session_read_peak_bytes for every stage file
    int64_t tokens = 0;
    bool live = false;
    bool pinned = false;       // the matched checkpoint is pinned (pin=N)
    int64_t deepest = 0;       // deepest saved checkpoint length
    size_t stages = 1;
    explicit operator bool() const { return !path.empty() && tokens > 0; }
};

// Shrinks a chain to the shallowest checkpoint, the deepest one and every pinned one, in their original order.  The
// same positions are removed from every stage image, because the stages were split from one chain.
void conversation_spill_trim_checkpoints(SavedConversation& image);

// One stage of a streamed spill read: metadata without K/V, and one header per K/V layer in file order.
struct ConversationSpillStage {
    SavedConversation meta;
    std::vector<SessionKvSource> headers;
};

class ConversationSpillCache {
public:
    bool open(const std::filesystem::path& directory, SessionFileIdentity identity, uint64_t budget_bytes,
              std::string& error);
    bool enabled() const { return enabled_; }
    size_t size() const { return entries_.size(); }
    uint64_t bytes() const { return bytes_; }
    size_t stale_files_wiped() const { return stale_files_wiped_; }
    size_t disk_evictions() const { return disk_evictions_; }

    // The longest exact prefix this directory offers, from the sidecars only (no K/V read).  Ties keep the newest
    // entry.  `set` carries all stage files and the stage count; the engine erases it after a taking restore and
    // keeps it after a shallower prefix hit.
    template<class Token>
    ConversationSpillMatch best(const std::vector<Token>& prompt,
                                const std::vector<ConversationImageKey>& images, bool cvec) const {
        ConversationSpillMatch best;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& entry = entries_[i];
            if (entry.cvec != cvec) continue;
            int64_t deepest = 0;
            for (const auto& c : entry.checkpoints) deepest = std::max<int64_t>(deepest, (int64_t) c.length);
            auto consider = [&](const ConversationCheckpoint& c, size_t n, bool live, bool pinned) {
                const int64_t hit = conversation_prefix_at(c, prompt, images, n);
                if (hit > best.tokens) {
                    best.path = entry.session_path();
                    best.file_bytes = entry.file_bytes;
                    best.read_peak = 0;
                    for (uint64_t bytes : entry.stage_bytes)
                        best.read_peak += session_read_peak_bytes(bytes);
                    best.tokens = hit;
                    best.live = live;
                    best.pinned = pinned;
                    best.deepest = deepest;
                    best.stages = entry.stages;
                }
            };
            consider(entry.live_meta, entry.live_meta.ids.size(), true, false);
            for (const auto& c : entry.checkpoints) consider(entry.live_meta, (size_t) c.length, false, c.pinned);
        }
        return best;
    }

    // Reads stage 0 and every later stage, each with its own geometry/layer range and draft K/V limits.
    bool load(const std::string& path, SavedConversation& image,
              const std::vector<SessionReadLimits>& limits, std::string& error);
    // Pass 1 for a streamed restore: validate every stage and return its metadata and K/V headers without K/V.
    bool prepare_stream(const std::string& path, const std::vector<SessionReadLimits>& limits,
                        std::vector<ConversationSpillStage>& stages, std::string& error);
    // Pass 2: stream each stage's K/V through `kv` and its metadata through `done`.  A successful load promotes the
    // entry's last_used; a failed one leaves it unchanged.
    bool load_stream(const std::string& path, std::vector<ConversationSpillStage>& stages,
                     const std::vector<SessionReadLimits>& limits,
                     const std::function<bool(size_t stage, size_t layer, const SessionKvSource&)>& kv,
                     const std::function<bool(size_t stage, ConversationSpillStage&)>& done,
                     std::string& error);
    bool spill(const SavedConversation& image, std::string& error);
    // Writes one session file per stage straight from the sources; no host image is captured.
    bool spill_sources(std::vector<SavedConversation> metas,
                       std::vector<std::vector<SessionKvSource>> sources, std::string& error);
    bool erase(const std::string& path, std::string& error);
    // Protect one entry from drop_superseded and budget eviction while its streamed restore is prepared/run.
    void guard(const std::string& path) { guard_path_ = path; }
    void unguard() { guard_path_.clear(); }
    size_t drop_superseded(const std::vector<int32_t>& ids,
                           const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           const std::string& keep = {});

private:
    struct CheckpointMeta {
        uint64_t length = 0;
        bool pinned = false;
    };
    struct Entry {
        std::filesystem::path stem;       // "<dir>/strata-conv-<serial>"
        uint64_t file_bytes = 0;
        std::vector<uint64_t> stage_bytes;   // one entry per stage, in stage order
        uint64_t stages = 1;
        bool cvec = true;
        ConversationCheckpoint live_meta;  // ids + imgs only; no running state
        std::vector<CheckpointMeta> checkpoints;
        uint64_t last_used = 0;            // spill or successful load; smaller is evicted first
        bool pinned() const {
            for (const auto& c : checkpoints) if (c.pinned) return true;
            return false;
        }
        std::string session_path() const { return stem.string() + ".sess"; }
        std::string stage_path(size_t k) const {
            return k == 0 ? session_path() : stem.string() + ".s" + std::to_string(k) + ".sess";
        }
        std::string meta_path() const { return stem.string() + ".meta"; }
    };

    void enforce_budget();
    bool read_sidecar(const std::filesystem::path& meta, Entry& entry, bool& other_identity, std::string& error) const;
    bool write_sidecar(const std::filesystem::path& meta, const Entry& entry, std::string& error) const;
    std::filesystem::path next_stem();
    void remove_entry_files(const Entry& entry, std::string* error);
    void remove_stem_files(const std::filesystem::path& stem, size_t stages);
    bool commit_entry(Entry& entry, uint64_t total, std::string& error);
    bool valid_source_stages(const std::vector<SavedConversation>& metas,
                             const std::vector<std::vector<SessionKvSource>>& sources, std::string& error) const;

    bool enabled_ = false;
    SessionFileIdentity identity_{};
    uint64_t budget_ = 0, bytes_ = 0, serial_ = 0, clock_ = 0;
    size_t stale_files_wiped_ = 0, disk_evictions_ = 0;
    std::filesystem::path directory_;
    std::string guard_path_;      // entry protected from drop_superseded and budget eviction
    std::vector<Entry> entries_;   // oldest spill first
};

} // namespace strata::core
