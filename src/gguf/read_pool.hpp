#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace mako::gguf {

// pread until `bytes` are in (throws std::runtime_error on an error or EOF). A tracked descriptor whose read fails as
// when its volume went away and came back (ENXIO, EIO, EBADF, ENODEV) is reopened (reopen_file) and read once more.
void read_exact(int fd, void* dst, uint64_t bytes, uint64_t offset);

// Descriptors read_exact may reopen, from their open until they are closed (untrack_file before the close). Reopening
// opens the path again and, when it is still the same file (inode and size), gives the new description the old
// descriptor's number (dup2), F_NOCACHE when the old one had it, and maps the file again at `map` (MAP_FIXED) when the
// old one was mapped there, so holders of the number and of pointers into the mapping go on unchanged.
void track_file(int fd, const std::string& path, bool nocache = false, const void* map = nullptr, uint64_t map_bytes = 0);
void untrack_file(int fd);
// Whether fd reads again (reopened now, or by another thread since its read failed).
bool reopen_file(int fd);

// Persistent threads for parallel reads: run() hands them tasks 0..n-1 and returns when all are done (rethrowing the
// first task's exception, if any).
class ReadPool {
public:
    explicit ReadPool(int threads);
    ~ReadPool();
    ReadPool(const ReadPool&) = delete;
    ReadPool& operator=(const ReadPool&) = delete;

    void run(size_t n, const std::function<void(size_t)>& task);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mako::gguf
