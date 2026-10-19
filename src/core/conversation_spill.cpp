// The spill directory's own format is only the sidecar: each conversation is ordinary session files, written and
// read by conversation_file.cpp, so a spilled conversation is what the slot save/restore API would write and the
// same model/config identity rules refuse a foreign file. The sidecar carries token/image metadata only, so best()
// matches without reading K/V.
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <system_error>

namespace strata::core {
namespace {

constexpr char kMetaMagic[4] = {'S', 'C', 'S', 'M'};   // Strata conversation-spill metadata
constexpr uint64_t kMetaVersion = 2;
constexpr size_t kMaxSidecarEntries = 256;
constexpr uint64_t kMaxSidecarIds = 1u << 24;
constexpr uint64_t kMaxStages = 64;

// A small length-delimited writer/reader for the sidecar, with a trailing hash of the payload (the same
// SessionHasher the session file uses) so a truncated or edited sidecar is refused rather than trusted.
class MetaWriter {
public:
    explicit MetaWriter(std::ostream& out) : out_(out) {}
    bool raw(const void* p, size_t n) {
        out_.write(static_cast<const char*>(p), (std::streamsize) n);
        if (!out_) return false;
        hash_.update(p, n);
        return true;
    }
    bool u64(uint64_t v) { return raw(&v, sizeof v); }
    bool i64(int64_t v) { return raw(&v, sizeof v); }
    bool finish() { const uint64_t d = hash_.digest(); return raw(&d, sizeof d); }
private:
    std::ostream& out_;
    SessionHasher hash_{0};
};

class MetaReader {
public:
    MetaReader(std::istream& in, uint64_t file_bytes) : in_(in), file_bytes_(file_bytes) {}
    uint64_t remaining() const {
        return consumed_ <= file_bytes_ && file_bytes_ - consumed_ >= 8 ? file_bytes_ - consumed_ - 8 : 0;
    }
    bool raw(void* p, size_t n) {
        if (n > remaining()) return false;
        in_.read(static_cast<char*>(p), (std::streamsize) n);
        if (in_.gcount() != (std::streamsize) n) return false;
        hash_.update(p, n);
        consumed_ += n;
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, sizeof v); }
    bool i64(int64_t& v) { return raw(&v, sizeof v); }
    bool finish() {
        if (consumed_ + 8 != file_bytes_) return false;
        uint64_t want = 0;
        in_.read(reinterpret_cast<char*>(&want), 8);
        if (in_.gcount() != 8) return false;
        return want == hash_.digest();
    }
private:
    std::istream& in_;
    uint64_t file_bytes_ = 0, consumed_ = 0;
    SessionHasher hash_{0};
};

bool valid_meta_chain(const ConversationCheckpoint& live, const std::vector<uint64_t>& checkpoint_lengths) {
    if (live.ids.empty()) return false;
    int64_t previous_image = -1;
    for (const auto& key : live.imgs) {
        if (key.start <= previous_image || key.start < 0 || (uint64_t) key.start >= live.ids.size()) return false;
        previous_image = key.start;
    }
    for (uint64_t length : checkpoint_lengths)
        if (length == 0 || length > live.ids.size()) return false;
    return true;
}

std::string base_name(const std::filesystem::path& path) {
    std::string name = path.filename().string();
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".sess") == 0) {
        name.resize(name.size() - 5);
        // a later stage is "<stem>.s<N>"; the sidecar belongs to the stem before that suffix.
        const size_t dot = name.rfind(".s");
        if (dot != std::string::npos && dot + 2 < name.size() &&
            name.find_first_not_of("0123456789", dot + 2) == std::string::npos)
            name.resize(dot);
    }
    return name;
}

uint64_t serial_of(const std::string& name) {
    const size_t at = name.find("strata-conv-");
    if (at == std::string::npos) return 0;
    size_t i = at + 12;
    uint64_t value = 0;
    const size_t begin = i;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        if (value > (std::numeric_limits<uint64_t>::max() - 9) / 10) return 0;
        value = value * 10 + (uint64_t) (name[i] - '0');
        ++i;
    }
    return i == begin ? 0 : value;
}

} // namespace

void conversation_spill_trim_checkpoints(SavedConversation& image) {
    const size_t n = image.checkpoints.size();
    if (n <= 2) return;
    for (const auto& stage : image.stage_images)
        if (stage.checkpoints.size() != n) return;   // the chains do not line up: leave every one whole
    size_t shallow = 0, deep = 0;
    for (size_t i = 1; i < n; ++i) {
        if (image.checkpoints[i].ids.size() < image.checkpoints[shallow].ids.size()) shallow = i;
        if (image.checkpoints[i].ids.size() > image.checkpoints[deep].ids.size()) deep = i;
    }
    std::vector<uint8_t> keep(n, 0);
    keep[shallow] = 1;
    keep[deep] = 1;
    for (size_t i = 0; i < n; ++i) if (image.checkpoints[i].pinned) keep[i] = 1;
    auto trim = [&](std::vector<ConversationCheckpoint>& chain) {
        std::vector<ConversationCheckpoint> out;
        out.reserve(chain.size());
        for (size_t i = 0; i < chain.size(); ++i)
            if (keep[i]) out.push_back(std::move(chain[i]));
        chain = std::move(out);
    };
    for (auto& stage : image.stage_images) trim(stage.checkpoints);
    trim(image.checkpoints);
}

bool ConversationSpillCache::read_sidecar(const std::filesystem::path& meta, Entry& entry, bool& other_identity,
                                          std::string& error) const {
    other_identity = false;
    std::error_code ec;
    const uint64_t file_bytes = std::filesystem::file_size(meta, ec);
    if (ec || file_bytes < 4 + 8 * 8 + 8) { error = "spill sidecar is missing or too short"; return false; }
    std::ifstream in(meta, std::ios::binary);
    if (!in) { error = "cannot open spill sidecar"; return false; }
    MetaReader r(in, file_bytes);
    char magic[4];
    uint64_t version = 0, model = 0, config = 0;
    if (!r.raw(magic, 4) || std::memcmp(magic, kMetaMagic, 4) != 0 || !r.u64(version) || version != kMetaVersion ||
        !r.u64(model) || !r.u64(config)) {
        error = "unknown spill sidecar magic or version"; return false;
    }
    if (model != identity_.model || config != identity_.config) { other_identity = true; return false; }
    uint64_t stages = 0, cvec = 0;
    if (!r.u64(stages) || stages == 0 || stages > kMaxStages) { error = "invalid stage count in sidecar"; return false; }
    if (!r.u64(cvec) || cvec > 1) { error = "invalid cvec flag in sidecar"; return false; }
    entry.stages = (size_t) stages;
    entry.cvec = cvec != 0;
    uint64_t n = 0;
    if (!r.u64(n) || n == 0 || n > kMaxSidecarIds || n > r.remaining() / 8 ||
        n > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "invalid token count in sidecar"; return false;
    }
    try { entry.live_meta.ids.resize((size_t) n); }
    catch (const std::bad_alloc&) { error = "not enough RAM for sidecar"; return false; }
    for (auto& id : entry.live_meta.ids) {
        int64_t v = 0;
        if (!r.i64(v) || v < INT32_MIN || v > INT32_MAX) { error = "truncated or invalid sidecar ids"; return false; }
        id = (int32_t) v;
    }
    if (!r.u64(n) || n > entry.live_meta.ids.size() || n > r.remaining() / 16) {
        error = "invalid image count in sidecar"; return false;
    }
    try { entry.live_meta.imgs.resize((size_t) n); }
    catch (const std::bad_alloc&) { error = "not enough RAM for sidecar"; return false; }
    for (auto& k : entry.live_meta.imgs)
        if (!r.i64(k.start) || !r.u64(k.hash)) { error = "truncated sidecar images"; return false; }
    if (!r.u64(n) || n > kMaxSidecarEntries || n > r.remaining() / 16) {
        error = "invalid checkpoint count in sidecar"; return false;
    }
    entry.checkpoints.reserve((size_t) n);
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t length = 0, flags = 0;
        if (!r.u64(length) || !r.u64(flags) || (flags & ~1ull) != 0) {
            error = "truncated or invalid sidecar checkpoints"; return false;
        }
        entry.checkpoints.push_back({length, (flags & 1) != 0});
    }
    if (!r.finish()) { error = "spill sidecar checksum or length mismatch"; return false; }
    std::vector<uint64_t> lengths;
    lengths.reserve(entry.checkpoints.size());
    for (const auto& c : entry.checkpoints) lengths.push_back(c.length);
    if (!valid_meta_chain(entry.live_meta, lengths)) { error = "spill sidecar is not a valid prefix chain"; return false; }
    return true;
}

bool ConversationSpillCache::write_sidecar(const std::filesystem::path& meta, const Entry& entry,
                                           std::string& error) const {
    const std::filesystem::path temporary(meta.string() + ".tmp");
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) { error = "cannot create spill sidecar"; return false; }
        MetaWriter w(out);
        if (!w.raw(kMetaMagic, 4) || !w.u64(kMetaVersion) || !w.u64(identity_.model) || !w.u64(identity_.config) ||
            !w.u64(entry.stages) || !w.u64(entry.cvec ? 1 : 0) || !w.u64(entry.live_meta.ids.size())) {
            error = "cannot write spill sidecar"; return false;
        }
        for (int32_t id : entry.live_meta.ids) if (!w.i64(id)) { error = "cannot write spill sidecar ids"; return false; }
        if (!w.u64(entry.live_meta.imgs.size())) { error = "cannot write spill sidecar"; return false; }
        for (const auto& k : entry.live_meta.imgs)
            if (!w.i64(k.start) || !w.u64(k.hash)) { error = "cannot write spill sidecar images"; return false; }
        if (!w.u64(entry.checkpoints.size())) { error = "cannot write spill sidecar"; return false; }
        for (const auto& c : entry.checkpoints)
            if (!w.u64(c.length) || !w.u64(c.pinned ? 1 : 0)) {
                error = "cannot write spill sidecar checkpoints"; return false;
            }
        if (!w.finish()) { error = "cannot finish spill sidecar"; return false; }
        out.flush();
        if (!out) { error = "cannot flush spill sidecar"; return false; }
    }
#if !defined(_WIN32)
    std::error_code ignored;
    std::filesystem::permissions(temporary, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::replace, ignored);
#endif
    std::error_code ec;
    std::filesystem::rename(temporary, meta, ec);
    if (ec) { std::filesystem::remove(temporary, ec); error = "cannot commit spill sidecar"; return false; }
    return true;
}

void ConversationSpillCache::remove_entry_files(const Entry& entry, std::string* error) {
    std::error_code ec;
    bool ok = true;
    for (size_t k = 0; k < entry.stages; ++k) {
        std::filesystem::remove(entry.stage_path(k), ec);
        if (ec) { ok = false; ec.clear(); }
    }
    std::filesystem::remove(entry.meta_path(), ec);
    if (ec) { ok = false; ec.clear(); }
    if (!ok && error != nullptr) *error = "cannot remove spill files for " + entry.stem.string();
}

void ConversationSpillCache::remove_stem_files(const std::filesystem::path& stem, size_t stages) {
    if (stem.empty()) return;
    Entry entry;
    entry.stem = stem;
    entry.stages = stages;
    remove_entry_files(entry, nullptr);
}

bool ConversationSpillCache::commit_entry(Entry& entry, uint64_t total, std::string& error) {
    const std::filesystem::path stem = entry.stem;
    const size_t stages = (size_t) entry.stages;
    if (!write_sidecar(entry.meta_path(), entry, error)) {
        remove_stem_files(stem, stages);
        return false;
    }
    entry.last_used = ++clock_;
    try {
        entries_.push_back(std::move(entry));
    } catch (const std::bad_alloc&) {
        remove_stem_files(stem, stages);
        error = "not enough RAM to index conversation spill file";
        return false;
    }
    bytes_ += total;
    enforce_budget();
    return true;
}

bool ConversationSpillCache::valid_source_stages(const std::vector<SavedConversation>& metas,
                                                 const std::vector<std::vector<SessionKvSource>>& sources,
                                                 std::string& error) const {
    if (!enabled_) { error = "spill cache is disabled"; return false; }
    if (metas.empty()) { error = "spill needs at least one stage"; return false; }
    if (metas.size() != sources.size()) { error = "spill stage and source counts differ"; return false; }
    if (metas.size() > kMaxStages) { error = "too many stages for a spill sidecar"; return false; }
    const auto& first = metas.front();
    for (size_t k = 0; k < metas.size(); ++k) {
        const auto& m = metas[k];
        if (!m.kv.empty()) { error = "spill sources must not carry a host K/V image"; return false; }
        if (m.live.ids.empty()) { error = "spill needs a conversation with tokens"; return false; }
        if (!m.live.stage_parts.empty()) { error = "spill needs the checkpoints split into stage images"; return false; }
        if (m.live.ids.size() > kMaxSidecarIds || m.checkpoints.size() > kMaxSidecarEntries) {
            error = "conversation is too large for a spill sidecar"; return false;
        }
        if (m.live.ids != first.live.ids || m.live.imgs != first.live.imgs || m.cvec != first.cvec) {
            error = "spill stages do not describe the same conversation"; return false;
        }
        if (m.checkpoints.size() != first.checkpoints.size()) {
            error = "spill stages have different checkpoint counts"; return false;
        }
        for (size_t i = 0; i < m.checkpoints.size(); ++i) {
            const auto& c = m.checkpoints[i];
            if (!c.stage_parts.empty()) { error = "spill needs the checkpoints split into stage images"; return false; }
            if (c.ids.size() != first.checkpoints[i].ids.size() || c.pinned != first.checkpoints[i].pinned) {
                error = "spill stages have different checkpoint chains"; return false;
            }
        }
        if (sources[k].empty()) { error = "spill stage has no K/V sources"; return false; }
    }
    return true;
}

std::filesystem::path ConversationSpillCache::next_stem() {
    std::error_code ec;
    std::filesystem::path stem;
    do {
        stem = directory_ / ("strata-conv-" + std::to_string(serial_++));
    } while (std::filesystem::exists(stem.string() + ".sess", ec) ||
             std::filesystem::exists(stem.string() + ".meta", ec));
    return stem;
}

bool ConversationSpillCache::open(const std::filesystem::path& directory, SessionFileIdentity identity,
                                  uint64_t budget_bytes, std::string& error) {
    enabled_ = false;
    stale_files_wiped_ = 0;
    disk_evictions_ = 0;
    entries_.clear();
    bytes_ = 0;
    serial_ = 0;
    clock_ = 0;
    guard_path_.clear();
    directory_ = directory;
    identity_ = identity;
    budget_ = budget_bytes;
    if (directory.empty() || !identity.model || !identity.config || !budget_) return true;
    try {
        std::error_code ec;
        std::filesystem::create_directories(directory_, ec);
        if (ec || !std::filesystem::is_directory(directory_, ec) || ec) {
            error = "cannot create or inspect spill directory " + directory_.string(); return false;
        }
#if !defined(_WIN32)
        std::error_code permission_error;
        std::filesystem::permissions(directory_, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, permission_error);
#endif
        std::vector<std::pair<uint64_t, std::filesystem::path>> metas;
        uint64_t max_serial = 0;
        size_t stale = 0;
        for (std::filesystem::directory_iterator it(directory_, ec), end; !ec && it != end; it.increment(ec)) {
            const auto status = it->symlink_status(ec);
            if (ec) break;
            const std::string name = it->path().filename().string();
            const bool ours = name.rfind("strata-conv-", 0) == 0 || name.rfind(".strata-conv-", 0) == 0;
            if (!ours || !std::filesystem::is_regular_file(status)) continue;
            max_serial = std::max(max_serial, serial_of(name));
            const auto extension = it->path().extension();
            if (extension == ".meta") {
                metas.emplace_back(serial_of(name), it->path());
            } else if (extension == ".tmp") {
                // the writer's temporary is hidden (".<name>.<hex>.tmp") and a killed process leaves it behind.
                std::filesystem::remove(it->path(), ec);
                if (!ec) ++stale;
                ec.clear();
            }
        }
        if (ec) { error = "cannot scan spill directory " + directory_.string(); return false; }
        std::sort(metas.begin(), metas.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& item : metas) {
            const auto& meta = item.second;
            Entry entry;
            entry.stem = meta;
            entry.stem.replace_extension();   // drop ".meta" -> the shared stem
            bool other_identity = false;
            std::string parse_error;
            if (!read_sidecar(meta, entry, other_identity, parse_error)) {
                if (!other_identity) {
                    std::filesystem::remove(meta, ec);
                    ec.clear();
                    std::filesystem::remove(entry.session_path(), ec);
                    ec.clear();
                    ++stale;
                }
                continue;
            }
            uint64_t total = 0;
            bool missing = false;
            for (size_t k = 0; k < entry.stages; ++k) {
                const std::string path = entry.stage_path(k);
                std::error_code sec;
                const auto status = std::filesystem::symlink_status(path, sec);
                if (sec || !std::filesystem::is_regular_file(status)) { missing = true; break; }
                const uint64_t bytes = std::filesystem::file_size(path, sec);
                if (sec || bytes > std::numeric_limits<uint64_t>::max() - total) { missing = true; break; }
                total += bytes;
                entry.stage_bytes.push_back(bytes);
            }
            if (missing || total == 0 || total > budget_) {
                std::string remove_error;
                remove_entry_files(entry, &remove_error);
                ++stale;
                continue;
            }
            entry.file_bytes = total;
            entry.last_used = ++clock_;
            entries_.push_back(std::move(entry));
            bytes_ += total;
            enforce_budget();
        }
        // A crash between the session files and the sidecar leaves a .sess with no sidecar: remove it, including the
        // later stages of a conversation whose stage 0 is gone.
        for (std::filesystem::directory_iterator it(directory_, ec), end; !ec && it != end; it.increment(ec)) {
            const auto status = it->symlink_status(ec);
            if (ec) break;
            const std::string name = it->path().filename().string();
            if (name.rfind("strata-conv-", 0) != 0 || it->path().extension() != ".sess" ||
                !std::filesystem::is_regular_file(status)) continue;
            const std::filesystem::path meta = directory_ / (base_name(it->path()) + ".meta");
            std::error_code sec;
            const auto meta_status = std::filesystem::symlink_status(meta, sec);
            if (!sec && std::filesystem::is_regular_file(meta_status)) continue;
            std::filesystem::remove(it->path(), ec);
            if (!ec) ++stale;
            ec.clear();
        }
        enabled_ = true;
        enforce_budget();
        serial_ = max_serial == std::numeric_limits<uint64_t>::max() ? max_serial : max_serial + 1;
        stale_files_wiped_ = stale;
        return true;
    } catch (const std::bad_alloc&) {
        entries_.clear(); bytes_ = 0; enabled_ = false;
        error = "not enough RAM to index spill directory"; return false;
    } catch (const std::exception& e) {
        entries_.clear(); bytes_ = 0; enabled_ = false;
        error = std::string("cannot index spill directory: ") + e.what(); return false;
    }
}

bool ConversationSpillCache::load(const std::string& path, SavedConversation& image,
                                  const std::vector<SessionReadLimits>& limits, std::string& error) {
    if (!enabled_) { error = "spill cache is disabled"; return false; }
    auto found = std::find_if(entries_.begin(), entries_.end(),
                              [&](const Entry& entry) { return entry.session_path() == path; });
    if (found == entries_.end()) { error = "spill entry is gone"; return false; }
    if (limits.size() != found->stages) { error = "spill entry has a different stage count"; return false; }
    try {
        size_t bytes = 0;
        if (!session_file_read(found->stage_path(0), identity_, image, bytes, error, limits[0])) {
            image = {};
            return false;
        }
        image.stage_images.resize(found->stages - 1);
        for (size_t k = 1; k < found->stages; ++k) {
            size_t part_bytes = 0;
            if (!session_file_read(found->stage_path(k), identity_, image.stage_images[k - 1], part_bytes, error,
                                   limits[k])) {
                image = {};
                return false;
            }
            bytes += part_bytes;
        }
        for (auto& c : image.checkpoints)
            for (const auto& saved : found->checkpoints)
                if (saved.pinned && saved.length == c.ids.size()) { c.pinned = true; break; }
        found->last_used = ++clock_;
        return true;
    } catch (const std::bad_alloc&) {
        image = {};
        error = "not enough RAM to read a spilled conversation";
        return false;
    }
}

bool ConversationSpillCache::prepare_stream(const std::string& path, const std::vector<SessionReadLimits>& limits,
                                            std::vector<ConversationSpillStage>& stages, std::string& error) {
    stages.clear();
    if (!enabled_) { error = "spill cache is disabled"; return false; }
    auto found = std::find_if(entries_.begin(), entries_.end(),
                              [&](const Entry& entry) { return entry.session_path() == path; });
    if (found == entries_.end()) { error = "spill entry is gone"; return false; }
    if (limits.size() != found->stages) { error = "spill entry has a different stage count"; return false; }
    uint64_t total = 0;
    for (const auto& l : limits) {
        const uint64_t n = session_stream_read_peak_bytes(l);
        total = total > UINT64_MAX - n ? UINT64_MAX : total + n;
    }
    if (limits[0].admit) {
        std::string why;
        if (!limits[0].admit(total, why)) { error = why; return false; }
    }
    try {
        stages.resize((size_t) found->stages);
        for (size_t k = 0; k < stages.size(); ++k) {
            if (!session_file_verify(found->stage_path(k), identity_, limits[k], stages[k].meta,
                                     stages[k].headers, error)) {
                stages.clear();
                return false;
            }
        }
        return true;
    } catch (const std::bad_alloc&) {
        stages.clear();
        error = "not enough RAM to verify a spilled conversation";
        return false;
    }
}

bool ConversationSpillCache::load_stream(const std::string& path, std::vector<ConversationSpillStage>& stages,
                                         const std::vector<SessionReadLimits>& limits,
                                         const std::function<bool(size_t stage, size_t layer, const SessionKvSource&)>& kv,
                                         const std::function<bool(size_t stage, ConversationSpillStage&)>& done,
                                         std::string& error) {
    if (!enabled_) { error = "spill cache is disabled"; return false; }
    auto found = std::find_if(entries_.begin(), entries_.end(),
                              [&](const Entry& entry) { return entry.session_path() == path; });
    if (found == entries_.end()) { error = "spill entry is gone"; return false; }
    if (limits.size() != found->stages) { error = "spill entry has a different stage count"; return false; }
    if (stages.size() != found->stages) { error = "streamed spill has a different stage count"; return false; }
    try {
        for (size_t k = 0; k < stages.size(); ++k) {
            if (!session_file_stream(found->stage_path(k), identity_, limits[k], stages[k].headers,
                                     [&](size_t layer, const SessionKvSource& source) {
                                         return kv(k, layer, source);
                                     }, error)) return false;
            if (!done(k, stages[k])) {
                if (error.empty()) error = "streamed spill restore stopped";
                return false;
            }
        }
        found->last_used = ++clock_;
        return true;
    } catch (const std::bad_alloc&) {
        error = "not enough RAM to stream a spilled conversation";
        return false;
    }
}

bool ConversationSpillCache::spill(const SavedConversation& image, std::string& error) {
    if (!enabled_) return false;
    if (image.live.ids.empty()) { error = "spill needs a conversation with tokens"; return false; }
    if (image.live.ids.size() > kMaxSidecarIds || image.checkpoints.size() > kMaxSidecarEntries) {
        error = "conversation is too large for a spill sidecar"; return false;
    }
    const size_t stages = 1 + image.stage_images.size();
    if (stages > kMaxStages) { error = "too many stages for a spill sidecar"; return false; }
    auto has_parts = [](const SavedConversation& part) {
        if (!part.live.stage_parts.empty()) return true;
        for (const auto& c : part.checkpoints) if (!c.stage_parts.empty()) return true;
        return false;
    };
    if (has_parts(image)) { error = "spill needs the checkpoints split into stage images"; return false; }
    for (const auto& part : image.stage_images)
        if (has_parts(part)) { error = "spill needs the checkpoints split into stage images"; return false; }

    drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
    std::filesystem::path stem;
    uint64_t total = 0;
    std::vector<uint64_t> stage_bytes;
    try {
        stem = next_stem();
        SessionWriteOptions options;
        options.durable = false;   // a torn cache file fails its payload hash and is discarded
        options.min_free_bytes = uint64_t(1) << 30;
        options.progress = [](uint64_t, uint64_t) { strata::core::progress_beat(); };
        for (size_t k = 0; k < stages; ++k) {
            const SavedConversation& part = k == 0 ? image : image.stage_images[k - 1];
            size_t bytes = 0;
            SessionStatus status;
            if (!session_file_write(stem.string() + (k == 0 ? "" : ".s" + std::to_string(k)) + ".sess",
                                    part, identity_, bytes, error, options, &status)) {
                remove_stem_files(stem, k + 1);
                return false;
            }
            if (bytes > budget_ || total > budget_ - bytes) {
                remove_stem_files(stem, stages);
                error = "snapshot exceeds the disk cache limit";
                return false;
            }
            total += bytes;
            stage_bytes.push_back(bytes);
        }
        Entry entry;
        entry.stem = stem;
        entry.file_bytes = total;
        entry.stage_bytes = std::move(stage_bytes);
        entry.stages = stages;
        entry.cvec = image.cvec;
        entry.live_meta.ids = image.live.ids;
        entry.live_meta.imgs = image.live.imgs;
        entry.checkpoints.reserve(image.checkpoints.size());
        for (const auto& c : image.checkpoints) entry.checkpoints.push_back({c.ids.size(), c.pinned});
        return commit_entry(entry, total, error);
    } catch (const std::bad_alloc&) {
        remove_stem_files(stem, stages);
        error = "not enough RAM to spill a conversation";
        return false;
    }
}

bool ConversationSpillCache::spill_sources(std::vector<SavedConversation> metas,
                                           std::vector<std::vector<SessionKvSource>> sources, std::string& error) {
    if (!valid_source_stages(metas, sources, error)) return false;
    const size_t stages = metas.size();
    drop_superseded(metas[0].live.ids, metas[0].live.imgs, metas[0].checkpoints, metas[0].cvec);
    std::filesystem::path stem;
    uint64_t total = 0;
    std::vector<uint64_t> stage_bytes;
    try {
        stem = next_stem();
        SessionWriteOptions options;
        options.durable = false;
        options.min_free_bytes = uint64_t(1) << 30;
        options.progress = [](uint64_t, uint64_t) { strata::core::progress_beat(); };
        for (size_t k = 0; k < stages; ++k) {
            size_t bytes = 0;
            SessionStatus status;
            if (!session_file_write(stem.string() + (k == 0 ? "" : ".s" + std::to_string(k)) + ".sess",
                                    metas[k], sources[k], identity_, bytes, error, options, &status)) {
                remove_stem_files(stem, k + 1);
                return false;
            }
            if (bytes > budget_ || total > budget_ - bytes) {
                remove_stem_files(stem, stages);
                error = "snapshot exceeds the disk cache limit";
                return false;
            }
            total += bytes;
            stage_bytes.push_back(bytes);
        }
        Entry entry;
        entry.stem = stem;
        entry.file_bytes = total;
        entry.stage_bytes = std::move(stage_bytes);
        entry.stages = stages;
        entry.cvec = metas[0].cvec;
        entry.live_meta.ids = metas[0].live.ids;
        entry.live_meta.imgs = metas[0].live.imgs;
        entry.checkpoints.reserve(metas[0].checkpoints.size());
        for (const auto& c : metas[0].checkpoints) entry.checkpoints.push_back({c.ids.size(), c.pinned});
        return commit_entry(entry, total, error);
    } catch (const std::bad_alloc&) {
        remove_stem_files(stem, stages);
        error = "not enough RAM to spill a conversation from the device";
        return false;
    }
}

bool ConversationSpillCache::erase(const std::string& path, std::string& error) {
    auto found = std::find_if(entries_.begin(), entries_.end(),
                              [&](const Entry& entry) { return entry.session_path() == path; });
    if (found == entries_.end()) return true;
    Entry entry = std::move(*found);
    std::string remove_error;
    remove_entry_files(entry, &remove_error);
    bytes_ -= entry.file_bytes;
    entries_.erase(entries_.begin() + (std::ptrdiff_t) (found - entries_.begin()));
    if (!remove_error.empty()) { error = remove_error; return false; }
    return true;
}

size_t ConversationSpillCache::drop_superseded(const std::vector<int32_t>& ids,
                                               const std::vector<ConversationImageKey>& images,
                                               const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                               const std::string& keep) {
    size_t dropped = 0;
    for (size_t i = 0; i < entries_.size();) {
        const Entry& entry = entries_[i];
        uint64_t deepest = 0;
        for (const auto& c : entry.checkpoints) deepest = std::max(deepest, c.length);
        auto same_saved_prefix = [&](uint64_t length, const std::vector<int32_t>& candidate_ids,
                                     const std::vector<ConversationImageKey>& candidate_images) {
            if (length == 0 || candidate_ids.size() != length || length > entry.live_meta.ids.size() ||
                !std::equal(entry.live_meta.ids.begin(),
                            entry.live_meta.ids.begin() + (std::ptrdiff_t) length, candidate_ids.begin())) return false;
            size_t a = 0, b = 0;
            while ((a < entry.live_meta.imgs.size() && (uint64_t) entry.live_meta.imgs[a].start < length) ||
                   (b < candidate_images.size() && (uint64_t) candidate_images[b].start < length)) {
                if (a == entry.live_meta.imgs.size() || (uint64_t) entry.live_meta.imgs[a].start >= length ||
                    b == candidate_images.size() || (uint64_t) candidate_images[b].start >= length ||
                    !(entry.live_meta.imgs[a] == candidate_images[b])) return false;
                ++a;
                ++b;
            }
            return true;
        };
        bool held = same_saved_prefix(deepest, ids, images);
        for (const auto& checkpoint : checkpoints)
            if (!held && same_saved_prefix(deepest, checkpoint.ids, checkpoint.imgs)) held = true;
        if (entry.cvec == cvec && deepest != 0 && held && !entry.pinned() && entry.session_path() != keep &&
            entry.session_path() != guard_path_) {
            std::string remove_error;
            remove_entry_files(entry, &remove_error);
            if (!remove_error.empty()) { ++i; continue; }
            bytes_ -= entry.file_bytes;
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            ++dropped;
            continue;
        }
        ++i;
    }
    return dropped;
}

void ConversationSpillCache::enforce_budget() {
    for (int pass = 0; pass < 2; ++pass) {
        while (bytes_ > budget_ || entries_.size() > kMaxSidecarEntries) {
            size_t victim = SIZE_MAX;
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < entries_.size(); ++i) {
                if ((pass == 0) == entries_[i].pinned()) continue;   // pass 0: ordinary, pass 1: pinned
                if (entries_[i].session_path() == guard_path_) continue;
                if (entries_[i].last_used < oldest) {
                    oldest = entries_[i].last_used;
                    victim = i;
                }
            }
            if (victim == SIZE_MAX) break;
            Entry entry = std::move(entries_[victim]);
            std::string remove_error;
            remove_entry_files(entry, &remove_error);
            if (!remove_error.empty()) {
                // the files stayed: put the entry back so the scan can try the next one, then stop if none can go
                entries_[victim] = std::move(entry);
                bool moved = false;
                for (size_t i = victim + 1; i < entries_.size(); ++i) {
                    if ((pass == 0) == entries_[i].pinned()) continue;
                    if (entries_[i].session_path() == guard_path_) continue;
                    Entry next = std::move(entries_[i]);
                    std::string next_error;
                    remove_entry_files(next, &next_error);
                    if (!next_error.empty()) { entries_[i] = std::move(next); continue; }
                    bytes_ -= next.file_bytes;
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                    ++disk_evictions_;
                    moved = true;
                    break;
                }
                if (!moved) break;
                continue;
            }
            bytes_ -= entry.file_bytes;
            entries_.erase(entries_.begin() + (std::ptrdiff_t) victim);
            ++disk_evictions_;
        }
        if (bytes_ <= budget_ && entries_.size() <= kMaxSidecarEntries) break;
    }
}

} // namespace strata::core
