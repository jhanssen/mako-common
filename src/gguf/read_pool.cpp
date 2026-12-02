#include "gguf/read_pool.hpp"

#include "log/log.hpp"

#include <condition_variable>
#include <cerrno>
#include <cstring>
#include <exception>
#include <format>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mako::gguf {

namespace {

struct Tracked {
    std::string path;
    ino_t ino;
    off_t size;
    bool nocache;
    const void* map;
    uint64_t map_bytes;
};

std::mutex g_files_m;
std::unordered_map<int, Tracked> g_files;

} // namespace

void track_file(int fd, const std::string& path, bool nocache, const void* map, uint64_t map_bytes)
{
    struct stat st{};
    if (fd < 0 || ::fstat(fd, &st) != 0)
        return;
    std::lock_guard lock(g_files_m);
    g_files[fd] = Tracked{path, st.st_ino, st.st_size, nocache, map, map_bytes};
}

void untrack_file(int fd)
{
    std::lock_guard lock(g_files_m);
    g_files.erase(fd);
}

bool reopen_file(int fd)
{
    std::lock_guard lock(g_files_m);
    const auto it = g_files.find(fd);
    if (it == g_files.end())
        return false;
    const Tracked& t = it->second;
    char probe;
    if (t.size > 0 && ::pread(fd, &probe, 1, 0) == 1)
        return true; // another reader reopened it
    const int nfd = ::open(t.path.c_str(), O_RDONLY);
    if (nfd < 0) {
        log::warn("reopening {}: {}", t.path, std::strerror(errno));
        return false;
    }
    struct stat st{};
    const char* why = ::fstat(nfd, &st) != 0                           ? std::strerror(errno)
                      : st.st_ino != t.ino || st.st_size != t.size ? "another file now (inode or size changed)"
                                                                       : nullptr;
    if (!why && t.nocache)
        ::fcntl(nfd, F_NOCACHE, 1);
    if (!why && t.map &&
        ::mmap(const_cast<void*>(t.map), t.map_bytes, PROT_READ, MAP_SHARED | MAP_FIXED, nfd, 0) == MAP_FAILED)
        why = std::strerror(errno);
    if (!why && nfd != fd && ::dup2(nfd, fd) < 0) // nfd == fd: the old number was free and open() took it
        why = std::strerror(errno);
    if (nfd != fd || why)
        ::close(nfd);
    if (why) {
        log::warn("reopening {}: {}", t.path, why);
        return false;
    }
    log::warn("reopened {} (its reads had failed)", t.path);
    return true;
}

void read_exact(int fd, void* dst, uint64_t bytes, uint64_t offset)
{
    auto* p = static_cast<char*>(dst);
    bool retried = false;
    while (bytes) {
        const ssize_t n = ::pread(fd, p, bytes, static_cast<off_t>(offset));
        if (n < 0 && !retried && (errno == ENXIO || errno == EIO || errno == EBADF || errno == ENODEV)) {
            const int err = errno;
            retried = true;
            if (reopen_file(fd))
                continue;
            errno = err;
        }
        if (n <= 0)
            throw std::runtime_error(std::format("pread at {}: {}", offset, n < 0 ? std::strerror(errno) : "EOF"));
        p += n;
        bytes -= static_cast<uint64_t>(n);
        offset += static_cast<uint64_t>(n);
    }
}

struct ReadPool::Impl {
    explicit Impl(int threads)
    {
        for (int t = 0; t < threads; ++t)
            threads_.emplace_back([this](std::stop_token st) { work(st); });
    }
    ~Impl()
    {
        for (auto& t : threads_)
            t.request_stop();
        cv_.notify_all();
    }

    void run(size_t n, const std::function<void(size_t)>& task)
    {
        std::unique_lock lock(m_);
        task_ = &task;
        n_ = n;
        next_ = 0;
        done_ = 0;
        error_ = nullptr;
        ++generation_;
        cv_.notify_all();
        done_cv_.wait(lock, [&] { return done_ == n_; });
        task_ = nullptr;
        if (error_)
            std::rethrow_exception(error_);
    }

    void work(std::stop_token st)
    {
        uint64_t seen = 0;
        std::unique_lock lock(m_);
        for (;;) {
            cv_.wait(lock, st, [&] { return generation_ != seen; });
            if (st.stop_requested())
                return;
            seen = generation_;
            while (task_ && next_ < n_) {
                const size_t i = next_++;
                lock.unlock();
                std::exception_ptr err;
                try {
                    (*task_)(i);
                } catch (...) {
                    err = std::current_exception();
                }
                lock.lock();
                if (err && !error_)
                    error_ = err;
                if (++done_ == n_)
                    done_cv_.notify_one();
            }
        }
    }

    std::mutex m_;
    std::condition_variable_any cv_, done_cv_;
    const std::function<void(size_t)>* task_ = nullptr;
    size_t n_ = 0, next_ = 0, done_ = 0;
    uint64_t generation_ = 0;
    std::exception_ptr error_;
    std::vector<std::jthread> threads_;
};

ReadPool::ReadPool(int threads) : impl_(std::make_unique<Impl>(threads)) {}
ReadPool::~ReadPool() = default;

void ReadPool::run(size_t n, const std::function<void(size_t)>& task)
{
    impl_->run(n, task);
}

} // namespace mako::gguf
