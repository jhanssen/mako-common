// read_exact's reopening of tracked descriptors: a descriptor that fails (closed behind the reader's back: EBADF)
// gets its file again under the same number and the read succeeds; a file replaced at its path (another inode) is
// refused; an untracked descriptor fails as before; a tracked mapping still reads at the same address.
//   reopen_test <scratch dir>
#include "gguf/read_pool.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

int failures = 0;

void check(bool ok, const char* what)
{
    std::println("{}: {}", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

void write_file(const std::filesystem::path& p, char fill, size_t n)
{
    std::ofstream(p, std::ios::binary) << std::string(n, fill);
}

bool reads(int fd, char want)
{
    char buf[64];
    try {
        mako::gguf::read_exact(fd, buf, sizeof(buf), 100);
    } catch (const std::exception&) {
        return false;
    }
    for (char c : buf)
        if (c != want)
            return false;
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    const std::filesystem::path dir = argc > 1 ? argv[1] : std::filesystem::temp_directory_path();
    std::filesystem::create_directories(dir);
    const auto a = dir / "reopen_a.bin", b = dir / "reopen_b.bin";
    write_file(a, 'a', 4096);

    {
        const int fd = ::open(a.c_str(), O_RDONLY);
        mako::gguf::track_file(fd, a.string(), true);
        ::close(fd); // the reader's number now names nothing (EBADF)
        check(reads(fd, 'a'), "a tracked descriptor closed behind the reader reads again");
        check(reads(fd, 'a'), "and keeps reading");
        mako::gguf::untrack_file(fd);
        ::close(fd);
    }
    {
        const int fd = ::open(a.c_str(), O_RDONLY);
        mako::gguf::track_file(fd, a.string());
        ::close(fd);
        write_file(b, 'b', 4096);
        std::filesystem::rename(b, a); // another file (inode) at the path
        check(!reads(fd, 'b'), "a file replaced at its path is not reopened");
        mako::gguf::untrack_file(fd);
    }
    {
        const int fd = ::open(a.c_str(), O_RDONLY);
        ::close(fd);
        check(!reads(fd, 'b'), "an untracked descriptor fails as before");
    }
    {
        const int fd = ::open(a.c_str(), O_RDONLY);
        void* m = ::mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0);
        mako::gguf::track_file(fd, a.string(), false, m, 4096);
        ::close(fd);
        const bool ok = reads(fd, 'b');
        check(ok && static_cast<const char*>(m)[4095] == 'b', "a tracked mapping reads at the same address after");
        mako::gguf::untrack_file(fd);
        ::close(fd);
        ::munmap(m, 4096);
    }
    std::filesystem::remove(a);
    return failures ? 1 : 0;
}
