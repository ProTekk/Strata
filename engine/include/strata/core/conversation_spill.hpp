#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).
//
// Sharing (--conversation-spill-peer): the replicas of one model on one host each keep their own folder and read the
// others' as well.  A peer folder is opened without its lock, nothing in it is written, evicted or deleted, and its
// entries are listed read-only beside this process's own, so a conversation one replica parked is restored by any of
// them.  A peer's serial carries the folder's number in its high bits, so two folders never collide on a serial.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/geometry.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

// Defined in conversation_state.cpp (declared in conversation_snapshot.hpp). Forward-declared here so the SSD tier
// can apply a delta chain on restore without pulling in the snapshot header's CUDA dependency (the spill test is
// CPU-only). SavedConversation comes from conversation_cache.hpp; ModelGeometry from geometry.hpp.
bool conversation_delta_apply(SavedConversation& base, const SavedConversation& delta, int64_t from_tokens,
                              int64_t to_tokens, const ModelGeometry& g, std::string& error);

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    /// Opens the stable folder of `persist_fp` under `root` for READING only: its owner keeps writing it, so no lock is taken,
    /// no folder is made and nothing is cleaned.  This is how the other replicas' tiers are read (--conversation-spill-peer).
    bool open_readonly(const std::filesystem::path& root, std::string& error, const uint64_t* persist_fp) {
        close();
        if (!persist_fp) { error = "a shared spill folder needs the model's fingerprint"; return false; }
        std::error_code ec;
        const std::filesystem::path pdir = root / spill_detail::persist_name(*persist_fp);
        if (std::filesystem::is_symlink(pdir, ec) || !std::filesystem::is_directory(pdir, ec)) {
            error = "spill folder " + pdir.string() + " is not there";
            return false;
        }
        root_ = root;
        dir_ = pdir;
        persistent_ = true;
        readonly_ = true;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        readonly_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool readonly() const { return readonly_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
    bool readonly_ = false;   // a peer's folder: opened to be read, never locked, cleaned or removed
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        bool peer = false;                               // parked by another replica: read-only here (never evicted, never deleted)
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
        // incremental parks (Phase 2): the base snapshot's token extent and the append-only delta chain on top of it.
        // base_tokens == 0 && deltas empty: a plain whole snapshot (legacy). cur_tokens: extent after the last delta.
        int64_t base_tokens = 0;
        int64_t cur_tokens = 0;
        std::vector<std::filesystem::path> deltas;
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr,
              const std::vector<std::filesystem::path>& peers = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        peers_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist, ns_.dir());
            if (adopted) *adopted = n;
        }
        if (ok && persist) {   // the other replicas' folders: read-only, listed beside our own entries
            peer_id_ = *persist;
            for (const auto& p : peers) peers_.push_back(Peer{p, nullptr});
            for (size_t k = 0; k < peers_.size(); ++k) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &persist->model)) {
                    std::fprintf(stderr, "strata serve: conversation cache: the shared spill folder %s is not read yet (%s)\n",
                                 peers_[k].path.string().c_str(), why.c_str());
                    continue;
                }
                peers_[k].ns = std::move(pn);
                adopt_locked(*persist, peers_[k].ns->dir(), true, peer_prefix(k));
            }
        }
        last_peer_scan_ = std::chrono::steady_clock::now();
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    /// how many other replicas' folders are being read
    size_t peer_folders() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& p : peers_) if (p.ns) ++n;
        return n;
    }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, or the write failed; nothing of this call is then left on the disk.  The file is written outside the
    /// lock, under a budget reserved for it.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr) {
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20);   // the payload and the file's own tables
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                size_t victim = SIZE_MAX;   // an entry this one extends goes first (it would go anyway), then the least recently used
                for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                    if (superseded_by(entries_[i], image)) victim = i;
                if (victim == SIZE_MAX) victim = lru_locked();
                if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
                drop_locked(victim);
            }
            serial = next_serial_++;
            f = ns_.file_for(serial);
        }
        size_t written = 0;
        const bool ok = session_file_write(f.string(), image, id, written, error);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        Entry e;
        if (ok) {
#ifdef STRATA_WITH_LOOP
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec; e.loop_key = image.loop_key;
#else
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec;
#endif
            e.live = stub(image.live);
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (ok && ns_.persistent() && !meta_write(f, e, id)) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            budget_.drop(written);
            error = "the entry's index file could not be written";
            return false;
        }
        if (!ok) return false;
        e.used = ++tick_;
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], image)) drop_locked(i);
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) {   // (a file larger than its estimate)
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        if (serial_out) *serial_out = serial;
        return true;
    }

    /// Streaming variant of put(): `meta` carries everything but the K/V (meta.kv empty), `sources` stream the K/V
    /// device->disk (no host capture). Same budget/eviction/superseded/index accounting as put(); the reserved bytes
    /// are meta + the summed K/V part sizes. Used by the incremental-parks Phase 1 disk_only path so a deep snapshot
    /// spills without capturing the whole K/V into host RAM. (STRATA_PARK_STREAM_DISK)
    bool put_streaming(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                       const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr) {
        uint64_t kv_bytes = 0;
        for (const auto& s : sources) for (size_t p = 0; p < 5; ++p) kv_bytes += s.sizes[p];
        const uint64_t need = (uint64_t) meta.bytes() + kv_bytes + (uint64_t(1) << 20);
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                size_t victim = SIZE_MAX;
                for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                    if (superseded_by(entries_[i], meta)) victim = i;
                if (victim == SIZE_MAX) victim = lru_locked();
                if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
                drop_locked(victim);
            }
            serial = next_serial_++;
            f = ns_.file_for(serial);
        }
        size_t written = 0;
        const bool ok = session_file_write(f.string(), meta, sources, id, written, error);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        Entry e;
        if (ok) {
#ifdef STRATA_WITH_LOOP
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = meta.cvec; e.loop_key = meta.loop_key;
#else
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = meta.cvec;
#endif
            e.live = stub(meta.live);
            for (const auto& c : meta.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (ok && ns_.persistent() && !meta_write(f, e, id)) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            budget_.drop(written);
            error = "the entry's index file could not be written";
            return false;
        }
        if (!ok) return false;
        e.used = ++tick_;
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], meta)) drop_locked(i);
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) {
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        if (serial_out) *serial_out = serial;
        return true;
    }

    // Incremental (Phase 2): appends a delta extending entry `i`'s base snapshot. `meta` carries the running state +
    // checkpoints at to_tokens (meta.kv empty); `sources` the new cells [from_tokens, to_tokens). Writes
    // conv-<serial>.delta-<k>, updates the entry + index. The caller found `i` via find_base and holds no lock.
    bool put_delta(size_t i, const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                   int64_t from_tokens, int64_t to_tokens, const SessionFileIdentity& id, std::string& error) {
        std::filesystem::path dp;
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
            dp = entries_[i].file;
            dp.replace_extension(".delta-" + std::to_string(entries_[i].deltas.size()));
        }
        size_t written = 0;
        if (!session_delta_write(dp.string(), meta, sources, from_tokens, to_tokens, id, written, error)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t j = index_locked(serial);
            if (j == SIZE_MAX) { std::error_code ec; std::filesystem::remove(dp, ec); error = "the entry vanished"; return false; }
            if (from_tokens != entries_[j].cur_tokens) {
                // The entry moved past this delta's base (an overlapping park) or ahead of it (a gap): appending would
                // put an out-of-order record in the chain and every later restore would walk into it. Refuse; the
                // caller falls back to a whole snapshot, which supersedes and cleans this entry.
                std::error_code ec; std::filesystem::remove(dp, ec);
                error = "the entry covers " + std::to_string(entries_[j].cur_tokens) + " tokens but this delta starts at " + std::to_string(from_tokens);
                std::fprintf(stderr, "strata serve: conversation cache: a delta is stale (%s); writing a whole snapshot instead\n", error.c_str());
                return false;
            }
            while (!budget_.reserve(written)) {
                const size_t victim = lru_locked();
                if (victim == SIZE_MAX || victim == j) { std::error_code ec; std::filesystem::remove(dp, ec); error = "no room in the SSD tier for the delta"; return false; }
                drop_locked(victim);
            }
            budget_.finish(written, written);
            Entry& e = entries_[j];
            e.deltas.push_back(dp);
            if (e.base_tokens <= 0) e.base_tokens = from_tokens;
            e.cur_tokens = to_tokens;
            e.bytes += written;
            e.live = stub(meta.live);
            e.checkpoints.clear();
            for (const auto& c : meta.checkpoints) e.checkpoints.push_back(stub(c));
            e.used = ++tick_;
            if (ns_.persistent() && !meta_write(e.file, e, id)) {
                std::error_code ec;
                std::filesystem::remove(dp, ec);
                e.deltas.pop_back();
                e.cur_tokens = from_tokens;
                e.bytes -= written;
                budget_.drop(written);
                error = "the entry's index file could not be written";
                return false;
            }
            // bound the chain: once it reaches kCompactDeltas, merge it into a fresh whole base. An optimization —
            // a failure here leaves a valid (longer) chain and is retried on a later park.
            if (e.deltas.size() >= kCompactDeltas) {
                std::string cerr;
                if (!compact_locked(j, id, cerr))
                    std::fprintf(stderr, "strata serve: conversation cache: compaction failed (%s); the %zu-delta chain stays and the next park retries\n",
                                 cerr.empty() ? "no reason given" : cerr.c_str(), e.deltas.size());
            }
        }
        return true;
    }

    // Merge the delta chain into a fresh whole base, bounding chain length + restore cost. Caller holds mu_
    // (triggered by put_delta once the chain reaches kCompactDeltas). Crash-safe ordering: the merged base is
    // written to a temp file, renamed over the base, the index rewritten without the chain, then the old delta
    // files removed — a crash anywhere leaves a stale-but-valid or fully-correct entry, never a corrupt chain.
    static constexpr size_t kCompactDeltas = 8;
    bool compact_locked(size_t i, const SessionFileIdentity& id, std::string& error) {
        Entry& e = entries_[i];
        if (e.peer || e.deltas.empty()) return true;
        SavedConversation full;
        size_t fbytes = 0;
        if (!session_file_read(e.file.string(), id, full, fbytes, error)) return false;
        int64_t expect = e.base_tokens;
        for (const auto& dp : e.deltas) {
            int64_t dfrom = 0, dto = 0;
            SavedConversation dm;
            size_t db = 0;
            if (!session_delta_read(dp.string(), id, dfrom, dto, dm, db, error)) return false;
            if (dfrom != expect) { error = "compaction: delta chain gap"; return false; }
            const ModelGeometry g{};
            if (!conversation_delta_apply(full, dm, dfrom, dto, g, error)) return false;
            expect = dto;
        }
        std::filesystem::path tpath = e.file;
        tpath += ".compact.tmp";
        size_t nwritten = 0;
        if (!session_file_write(tpath.string(), full, id, nwritten, error)) {
            std::error_code ec; std::filesystem::remove(tpath, ec);
            return false;
        }
        auto old_deltas = e.deltas;
        budget_.drop(e.bytes);
        e.deltas.clear();
        e.base_tokens = expect;
        e.cur_tokens = expect;
        e.bytes = nwritten;
        e.live = stub(full.live);
        e.checkpoints.clear();
        for (const auto& c : full.checkpoints) e.checkpoints.push_back(stub(c));
        std::error_code ec;
        std::filesystem::rename(tpath, e.file, ec);
        if (ec) { std::filesystem::remove(tpath, ec); error = "compaction: rename failed"; return false; }
        if (ns_.persistent() && !meta_write(e.file, e, id)) { error = "compaction: index write failed"; return false; }
        while (!budget_.reserve(nwritten)) {
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX || victim == i) break;
            drop_locked(victim);
        }
        budget_.finish(nwritten, nwritten);
        for (const auto& dp : old_deltas) std::filesystem::remove(dp, ec);
        std::fprintf(stderr, "strata serve: conversation cache: compacted a %zu-delta chain into a fresh base "
                     "(%lld tokens, %.1f MiB)\n",
                     old_deltas.size(), (long long) expect, (double) nwritten / (1024.0 * 1024.0));
        return true;
    }

    // The entry whose parked conversation is the longest prefix of `ids` (same images, cvec, loop_key), or SIZE_MAX.
    // `cur_tokens` out: the extent that entry covers (base + deltas). The caller captures a delta from there.
    size_t find_base(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                     uint64_t loop_key,
#endif
                     int64_t& cur_tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t best = SIZE_MAX;
        int64_t best_len = -1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.peer || e.cvec != cvec) continue;
#ifdef STRATA_WITH_LOOP
            if (e.loop_key != loop_key) continue;
#endif
            const auto& pid = e.live.ids;
            const int64_t len = e.cur_tokens > 0 ? e.cur_tokens : (int64_t) pid.size();
            if (len > (int64_t) ids.size() || len <= best_len) continue;
            if (!std::equal(pid.begin(), pid.end(), ids.begin())) continue;
            if (e.live.imgs.size() != imgs.size()) continue;
            bool img_ok = true;
            for (size_t k = 0; k < imgs.size(); ++k)
                if (e.live.imgs[k].start != imgs[k].start || e.live.imgs[k].hash != imgs[k].hash) { img_ok = false; break; }
            if (!img_ok) continue;
            best_len = len;
            best = i;
        }
        if (best != SIZE_MAX) cur_tokens = best_len;
        return best;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                                                 , loop_key
#endif
                                                 );
        if (m.tokens == 0 && !peers_.empty() && peers_stale_locked()) {
            refresh_peers_locked();   // (a replica may have parked a conversation since the last look)
            m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                            , loop_key
#endif
                            );
        }
        return m;
    }

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked) and removes the entry.  False: `out` is
    /// unchanged and the entry is gone (or was not there).  The file is read outside the lock: the entry leaves the list first.
    /// A persistent tier keeps an entry that was refused only for RAM (`*ram_short`: limits.admit said no, or an allocation
    /// failed): the file is intact and reads back once RAM allows.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, bool* ram_short = nullptr) {
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        bool peer = false, keep = false;
        std::vector<std::filesystem::path> deltas;
        int64_t base_tokens = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            peer = entries_[i].peer;
            keep = peer || ns_.persistent();
            deltas = entries_[i].deltas;
            base_tokens = entries_[i].base_tokens;
            entries_[i].used = ++tick_;
            if (!peer) {   // kept: a restart finds it again; the next spill that extends it replaces it
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
            if (!keep) {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        SavedConversation image;
        size_t read = 0;
        SessionStatus st;
        bool ok = false;
        bool chain_broke = false;   // the base read back, but a delta did not
        bool delta_ram = false;     // a delta failed on RAM specifically: the chain itself is fine, keep it for a retry
        size_t applied = 0;         // the leading deltas that applied
        int64_t covered = base_tokens;
        try {
            ok = session_file_read(f.string(), id, image, read, error, limits, &st);
            // incremental: apply the delta chain on top of the base (each delta extends the previous extent)
            if (ok && !deltas.empty()) {
                int64_t expect_from = base_tokens;
                while (applied < deltas.size()) {
                    const auto& dp = deltas[applied];
                    int64_t dfrom = 0, dto = 0;
                    SavedConversation dmeta;
                    size_t dbytes = 0;
                    SessionStatus dst;
                    bool dok = false;
                    try { dok = session_delta_read(dp.string(), id, dfrom, dto, dmeta, dbytes, error, limits, &dst); }
                    catch (const std::bad_alloc&) { dst.error = SessionError::memory; error = "not enough RAM to read a delta"; }
                    if (!dok) {
                        chain_broke = true;
                        if (dst.error == SessionError::memory) delta_ram = true;
                        break;
                    }
                    if (dfrom != expect_from) {
                        error = "delta chain gap: expected from " + std::to_string(expect_from) + ", got " + std::to_string(dfrom);
                        chain_broke = true;
                        break;
                    }
                    const ModelGeometry g{};
                    if (!conversation_delta_apply(image, dmeta, dfrom, dto, g, error)) { chain_broke = true; break; }
                    ++applied;
                    expect_from = dto;
                }
                covered = expect_from;
            }
        } catch (const std::bad_alloc&) {
            st.error = SessionError::memory;
            error = "not enough RAM to read it";
        }
        const bool short_of_ram = (!ok && st.error == SessionError::memory) || delta_ram;
        if (ram_short) *ram_short = short_of_ram;
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            for (const auto& dp : deltas) std::filesystem::remove(dp, ec);
        } else if (chain_broke && !delta_ram) {
            // The base + the leading deltas read back; the rest of the chain is unusable (a gap, a missing file, a bad
            // apply). Rather than dropping the whole entry, keep it at the applied extent: the prompt resumes from there
            // and re-reads only the tail. The broken tail leaves the entry (files removed, bytes accounted back) so the
            // next park appends from the healed extent. A delta refused for RAM is NOT a broken chain: it stays whole.
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX && !entries_[i].peer) {
                Entry& e = entries_[i];
                const size_t keep_n = applied < e.deltas.size() ? applied : e.deltas.size();
                size_t dropped_bytes = 0;
                std::error_code ec;
                for (size_t k = keep_n; k < e.deltas.size(); ++k) {
                    const std::uintmax_t fsz = std::filesystem::file_size(e.deltas[k], ec);
                    if (!ec) dropped_bytes += (size_t) fsz;
                    std::filesystem::remove(e.deltas[k], ec);
                }
                e.deltas.resize(keep_n);
                e.bytes = e.bytes > dropped_bytes ? e.bytes - dropped_bytes : 0;
                budget_.drop(dropped_bytes);
                e.cur_tokens = covered;
                (void) meta_write(e.file, e, id);   // a failure leaves a stale meta: the next adopt walks the old chain and truncates again
                std::fprintf(stderr, "strata serve: conversation cache: the delta chain broke at delta-%zu of %zu (%s); "
                             "kept the entry at %lld tokens (the last good delta) and dropped %zu broken delta%s; the prompt resumes from there\n",
                             keep_n, deltas.size(), error.c_str(), (long long) covered, e.deltas.size() - keep_n,
                             e.deltas.size() - keep_n == 1 ? "" : "s");
                ok = true;
            }
        } else if (!ok && !short_of_ram) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                if (entries_[i].peer) entries_.erase(entries_.begin() + (std::ptrdiff_t) i);   // (another replica's file stays)
                else drop_locked(i);   // (a file that does not read back is not tried again; one refused for RAM is)
            }
        }
        if (ok) out = std::move(image);
        return ok;
    }
    // Phase 1 of a streaming restore: parse the header + running state + checkpoints (headers_only — no K/V buffers) so
    // the caller can validate + park the outgoing branch BEFORE phase 2 streams the K/V to the device (streaming during
    // take_serial would clobber the outgoing K/V before it is parked). The delta chain's running state wins and the chain
    // is gap-checked here; their K/V is re-read + applied on the device in phase 2. `base_file`/`delta_files`/`base_tokens`
    // are returned for phase 2. The image carries the final state + the base K/V layer count with empty K/V buffers.
    bool take_serial_streaming(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits,
                               SavedConversation& out, std::string& error, std::string& base_file,
                               std::vector<std::filesystem::path>& delta_files, int64_t& base_tokens,
                               bool* ram_short = nullptr) {
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        bool peer = false, keep = false;
        delta_files.clear();
        base_tokens = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            peer = entries_[i].peer;
            keep = peer || ns_.persistent();
            delta_files = entries_[i].deltas;
            base_tokens = entries_[i].base_tokens;
            entries_[i].used = ++tick_;
            if (!peer) {
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
            if (!keep) {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        base_file = f.string();
        SavedConversation image;
        size_t read = 0;
        SessionStatus st;
        bool ok = false;
        bool chain_broke = false;   // the base read back, but a delta did not
        bool delta_ram = false;     // a delta failed on RAM specifically: the chain itself is fine, keep it for a retry
        size_t applied = 0;         // the leading deltas that applied
        int64_t covered = base_tokens;
        try {
            ok = session_file_read_streaming(f.string(), id, limits, nullptr, image, read, error, /*headers_only=*/true, &st);
            int64_t expect_from = base_tokens;
            while (applied < delta_files.size()) {
                const auto& dp = delta_files[applied];
                int64_t dfrom = 0, dto = 0;
                SavedConversation dmeta;
                size_t dbytes = 0;
                SessionStatus dst;
                bool dok = false;
                try { dok = session_delta_read(dp.string(), id, dfrom, dto, dmeta, dbytes, error, limits, &dst); }
                catch (const std::bad_alloc&) { dst.error = SessionError::memory; error = "not enough RAM to read a delta"; }
                if (!dok) {
                    chain_broke = true;
                    if (dst.error == SessionError::memory) delta_ram = true;
                    break;
                }
                if (dfrom != expect_from) {
                    error = "delta chain gap: expected from " + std::to_string(expect_from) + ", got " + std::to_string(dfrom);
                    chain_broke = true;
                    break;
                }
                image.live = dmeta.live;             // the running state wins; the K/V is applied on the device in phase 2
                image.checkpoints = dmeta.checkpoints;
                ++applied;
                expect_from = dto;
            }
            covered = expect_from;
        } catch (const std::bad_alloc&) {
            st.error = SessionError::memory;
            error = "not enough RAM to read it";
        }
        const bool short_of_ram = (!ok && st.error == SessionError::memory) || delta_ram;
        if (ram_short) *ram_short = short_of_ram;
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            for (const auto& dp : delta_files) std::filesystem::remove(dp, ec);
        } else if (chain_broke && !delta_ram) {
            // Phase 1 kept the base + the leading deltas; the rest of the chain is unusable. Trim the entry to the
            // applied extent (files removed, bytes accounted) and hand phase 2 only the applied deltas, so the K/V
            // streamed to the device matches the state the prompt resumes from. The next park appends from there.
            const size_t chain_total = delta_files.size();
            delta_files.resize(applied < chain_total ? applied : chain_total);
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX && !entries_[i].peer) {
                Entry& e = entries_[i];
                const size_t keep_n = applied < e.deltas.size() ? applied : e.deltas.size();
                size_t dropped_bytes = 0;
                std::error_code ec;
                for (size_t k = keep_n; k < e.deltas.size(); ++k) {
                    const std::uintmax_t fsz = std::filesystem::file_size(e.deltas[k], ec);
                    if (!ec) dropped_bytes += (size_t) fsz;
                    std::filesystem::remove(e.deltas[k], ec);
                }
                e.deltas.resize(keep_n);
                e.bytes = e.bytes > dropped_bytes ? e.bytes - dropped_bytes : 0;
                budget_.drop(dropped_bytes);
                e.cur_tokens = covered;
                (void) meta_write(e.file, e, id);   // a failure leaves a stale meta: the next adopt walks the old chain and truncates again
                std::fprintf(stderr, "strata serve: conversation cache: the delta chain broke at delta-%zu of %zu (%s); "
                             "kept the entry at %lld tokens (the last good delta) and dropped %zu broken delta%s; the prompt resumes from there\n",
                             keep_n, chain_total, error.c_str(), (long long) covered, e.deltas.size() - keep_n,
                             e.deltas.size() - keep_n == 1 ? "" : "s");
                ok = true;
            }
        } else if (!ok && !short_of_ram) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                if (entries_[i].peer) entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                else drop_locked(i);
            }
        }
        image.kv_on_device = true;   // (phase 2 streams the K/V to the device; validate/restore skip the host K/V path)
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Age-based cleanup limit (seconds; 0 = off, the default). Set before or after open(); a sweep runs at the next
    /// adopt (restart) and on demand via sweep_max_age(). Stale = the entry's index file untouched (written or read)
    /// for longer than this.
    void set_max_age(uint64_t seconds) { std::lock_guard<std::mutex> lk(mu_); max_age_s_ = seconds; }
    uint64_t max_age() const { std::lock_guard<std::mutex> lk(mu_); return max_age_s_; }
    /// Runs the age sweep now (drops entries past max_age); returns the count dropped. 0 when no max age is set.
    size_t sweep_max_age() { std::lock_guard<std::mutex> lk(mu_); return sweep_max_age_locked(); }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0, const std::vector<ConversationCheckpoint>& checks = {}) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                                        const std::vector<ConversationCheckpoint>& checks = {}) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        if (entries_.empty()) return {};
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
#ifdef STRATA_WITH_LOOP
            if (superseded_by(entries_[i], ids, imgs, cvec, loop_key, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#else
            if (superseded_by(entries_[i], ids, imgs, cvec, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#endif
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        peers_.clear();
        ns_.close();
    }

private:
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    bool persistent_now() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    /// `conv-<serial>.session` / `.meta`: the serial in a file name (false for anything else)
    static bool serial_of(const std::filesystem::path& p, uint64_t& out) {
        const std::string n = p.stem().string();
        if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
        out = 0;
        for (size_t i = 5; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
        return true;
    }
    /// a peer folder's serials live above ours: folder k's serial s is `((k + 1) << 32) | s`
    static uint64_t peer_prefix(size_t k) { return (uint64_t)(k + 1) << 32; }
    bool peers_stale_locked() const {
        return std::chrono::steady_clock::now() - last_peer_scan_ >= std::chrono::milliseconds(2000);
    }
    /// Re-reads the peer folders (mu_ held, at most every two seconds on a miss): a folder that appeared is opened, the entries
    /// another replica parked since the last look are listed, and the ones whose file went are forgotten.  Nothing in a peer's
    /// folder is written, evicted or deleted.
    void refresh_peers_locked() {
        last_peer_scan_ = std::chrono::steady_clock::now();
        for (size_t k = 0; k < peers_.size(); ++k) {
            if (!peers_[k].ns) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &peer_id_.model)) continue;
                peers_[k].ns = std::move(pn);
            }
            const std::filesystem::path dir = peers_[k].ns->dir();
            const uint64_t prefix = peer_prefix(k);
            std::error_code ec;
            std::vector<uint64_t> there;
            for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->path().extension() != ".meta") continue;
                uint64_t serial = 0;
                if (serial_of(it->path(), serial)) there.push_back(prefix | serial);
            }
            for (size_t i = entries_.size(); i-- > 0;) {   // (the other replica evicted them)
                if (!entries_[i].peer || (entries_[i].serial >> 32) != (uint64_t)(k + 1)) continue;
                if (std::find(there.begin(), there.end(), entries_[i].serial) == there.end())
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
            adopt_locked(peer_id_, dir, true, prefix);   // (lists what is new; a listed serial is skipped)
        }
    }
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec) const {
#endif
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    /// the least recently used entry this process wrote (SIZE_MAX: none - a peer's entries are never evicted here)
    size_t lru_locked() const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer) continue;
            if (b == SIZE_MAX || entries_[i].used < entries_[b].used) b = i;
        }
        return b;
    }
    /// `e` is a prefix (equal or shorter) of `ids`, same steering and pictures: the newer snapshot serves every resume `e` could
    static bool superseded_by(const Entry& e, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                              uint64_t loop_key,
#endif
                              const std::vector<ConversationCheckpoint>& checks) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n != 0 && e.cvec == cvec && e.loop_key == loop_key &&
            conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || e.loop_key != loop_key || n > ids.size() ||
#else
        if (n != 0 && e.cvec == cvec && conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || n > ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.loop_key, image.checkpoints);
#else
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.checkpoints);
#endif
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id) {
        const bool incr = !e.deltas.empty();
#ifdef STRATA_WITH_LOOP
        std::string b = incr ? "SPM3" : (e.loop_key != 0 ? "SPM2" : "SPM1");
#else
        std::string b = incr ? "SPM3" : "SPM1";
#endif
        put_pod(b, id.model); put_pod(b, id.config);
#ifdef STRATA_WITH_LOOP
        put_pod(b, (uint8_t) e.cvec);
        if (e.loop_key != 0 || incr) put_pod(b, e.loop_key);
        put_pod(b, e.bytes);
#else
        put_pod(b, (uint8_t) e.cvec); put_pod(b, e.bytes);
#endif
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        if (incr) {   // SPM3: the base extent, the current extent, and the delta count (files conv-<serial>.delta-<k>)
            put_pod(b, e.base_tokens);
            put_pod(b, e.cur_tokens);
            put_pod(b, (uint64_t) e.deltas.size());
        }
        const std::filesystem::path m = meta_path(f);
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            const bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || r.at + n * sizeof(int32_t) > r.b.size()) return false;
        c.ids.resize((size_t) n);
        std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > r.b.size()) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// Lists the entries a previous run left in the stable folder (mu_ held): a session file whose index file reads back, whose size
    /// is the one written and whose identity is `id` is adopted, oldest use (the index file's time) first; everything else in the
    /// folder - another identity, a half-written or orphaned file - is deleted.
    /// Lists the entries `dir` holds (mu_ held): a session file whose index file reads back, whose size is the one written and
    /// whose identity is `id` is adopted, oldest use (the index file's time) first.  `peer`: another replica's folder - nothing
    /// is deleted there, and each serial is prefixed with the folder's number so two folders may hold the same serial.
    size_t adopt_locked(const SessionFileIdentity& id, const std::filesystem::path& dir, bool peer = false, uint64_t prefix = 0) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        std::vector<uint64_t> seen;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            bool good = serial_of(p, serial) && fs::is_regular_file(sess, e2) && fs::is_regular_file(p, e2);
            Found f;
            if (good) {
                std::string b;
                if (std::FILE* fp = std::fopen(p.string().c_str(), "rb")) {
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                    std::fclose(fp);
                } else good = false;
                Rd r{b};
#ifdef STRATA_WITH_LOOP
                const bool is_v2 = b.size() >= 4 && b.compare(0, 4, "SPM2") == 0;
                const bool is_v3 = b.size() >= 4 && b.compare(0, 4, "SPM3") == 0;
                good = good && (is_v2 || is_v3 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0));
#else
                const bool is_v2 = false;
                const bool is_v3 = b.size() >= 4 && b.compare(0, 4, "SPM3") == 0;
                good = good && (is_v3 || b.compare(0, 4, "SPM1") == 0);
#endif
                if (good) {
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    f.e.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
                    f.e.loop_key = (is_v2 || is_v3) ? r.pod<uint64_t>() : 0;
#endif
                    f.e.bytes = r.pod<uint64_t>();
                    const uint64_t base_size = fs::file_size(sess, e2);
                    good = !r.bad && model == id.model && config == id.config && !e2 && base_size > 0 &&
                           get_ckpt(r, f.e.live, f.e.bytes);
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, f.e.bytes); if (good) f.e.checkpoints.push_back(std::move(c)); }
                    good = good && !r.bad;
                    if (good && is_v3) {
                        f.e.base_tokens = r.pod<int64_t>();
                        f.e.cur_tokens = r.pod<int64_t>();
                        const uint64_t nd = r.pod<uint64_t>();
                        good = !r.bad && f.e.base_tokens > 0 && f.e.cur_tokens >= f.e.base_tokens && nd > 0 && nd <= 4096;
                        uint64_t total = base_size;
                        for (uint64_t k = 0; good && k < nd; ++k) {
                            const fs::path dp = dir / ("conv-" + std::to_string(serial) + ".delta-" + std::to_string(k));
                            const uint64_t ds = fs::file_size(dp, e2);
                            if (e2 || ds == 0) { good = false; break; }
                            total += ds;
                            f.e.deltas.push_back(dp);
                        }
                        if (good) f.e.bytes = total;
                    } else if (good) {
                        good = base_size == f.e.bytes;   // legacy: the single file is the whole entry
                    }
                }
                if (good) { f.e.serial = serial; f.e.file = sess; f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (good) { seen.push_back(serial); found.push_back(std::move(f)); }
            else if (!peer) { fs::remove(p, e2); fs::remove(sess, e2); }
        }
        if (!peer) {
            for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session without index, a leftover temporary)
                if (p.filename() == ".lock") continue;
                uint64_t serial = 0;
                const std::string ext = p.extension().string();
                const bool is_delta = ext.size() > 7 && ext.compare(0, 7, ".delta-") == 0;   // an incremental delta of an adopted entry
                const bool listed = (p.extension() == ".meta" || p.extension() == ".session" || is_delta) && serial_of(p, serial) &&
                                    std::find(seen.begin(), seen.end(), serial) != seen.end();
                if (!listed) { std::error_code e2; fs::remove_all(p, e2); }
            }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.serial = prefix | f.e.serial;
            if (peer && index_locked(f.e.serial) != SIZE_MAX) continue;   // (listed by an earlier look)
            f.e.peer = peer;
            f.e.used = ++tick_;
            if (!peer) {
                if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
                budget_.used += f.e.bytes;
            }
            entries_.push_back(std::move(f.e));
        }
        while (budget_.over() && entries_.size() > 1) {   // (the cap is now smaller than what was kept)
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        sweep_max_age_locked();   // (age-based cleanup of stale entries, when a max age is configured)
        return entries_.size();
    }
    /// Drops entries whose index file has not been written or read within max_age_s_ — the meta mtime tracks BOTH (a read
    /// touches it, take_serial), so this is last-USE age, not last-write age. No-op when max_age_s_ is 0 (the default:
    /// cleanup stays cap/LRU-driven). Caller holds mu_; returns the count dropped.
    size_t sweep_max_age_locked() {
        if (max_age_s_ == 0) return 0;
        const auto cutoff = std::filesystem::file_time_type::clock::now() - std::chrono::seconds(max_age_s_);
        size_t n = 0;
        for (size_t i = entries_.size(); i-- > 0;) {
            if (entries_[i].peer) continue;   // (another replica's folder: never deleted here)
            std::error_code ec;
            const auto t = std::filesystem::last_write_time(meta_path(entries_[i].file), ec);
            if (!ec && t < cutoff) { drop_locked(i); ++n; }
        }
        return n;
    }
    void drop_locked(size_t i) {
        if (entries_.at(i).peer) {   // another replica's file: only forgotten here, never deleted
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            return;
        }
        std::error_code ec;
        std::filesystem::remove(meta_path(entries_.at(i).file), ec);
        std::filesystem::remove(entries_.at(i).file, ec);
        for (const auto& d : entries_.at(i).deltas) std::filesystem::remove(d, ec);   // the incremental delta chain
        budget_.drop(entries_[i].bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    /// another replica's SSD tier folder (read-only) and where it lives
    struct Peer { std::filesystem::path path; std::unique_ptr<SpillNamespace> ns; };
    std::vector<Peer> peers_;
    SessionFileIdentity peer_id_{};                     // the identity peer folders are read with
    std::chrono::steady_clock::time_point last_peer_scan_{};
    SpillBudget budget_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0;
    uint64_t max_age_s_ = 0;   // age-based cleanup limit (seconds); 0 = off (cap/LRU-driven only)
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    /// Waits until the queue is drained and no write is in flight, or `deadline` passes.
    /// Returns true only when idle before `deadline`.
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_until(lk, deadline, [&] { return (queue_.empty() && !busy_) || stop_; }) &&
               queue_.empty() && !busy_;
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// #9664: until a written image is ready to hand back (take_done) or nothing is left to write.  True: one is ready (already
    /// done ones count, so it returns at once); false: the writer is idle (or stopping) with none - waiting gives nothing back.
    bool wait_done() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !done_.empty() || (queue_.empty() && !busy_) || stop_; });
        return !done_.empty();
    }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

}  // namespace strata::core
