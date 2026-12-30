// Independent pieces of the bigger steps, on the threads of the pass that runs on this thread (`Pass`), if it has more
// than one. Every output value is computed by the same code whichever thread runs it, so the results do not depend on
// how many there are.
#pragma once
#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

namespace tinyasrpp::par {

inline size_t div_ceil(size_t a, size_t b) { return a / b + (a % b != 0); }

constexpr size_t MIN_WORK = size_t{1} << 19; // operations below which handing out tasks costs more than it saves

using Task = void (*)(void *ctx, size_t i);
using HostFor = void (*)(void *user, size_t count, Task task, void *ctx);

// Who runs the tasks of a loaded model: threads of its own, or the host's parallel-for.
class Exec {
public:
    explicit Exec(size_t threads);
    Exec(HostFor f, void *user, size_t threads);
    ~Exec();
    size_t threads() const { return threads_; }
    void run(size_t n, Task task, void *ctx); // task(ctx, i) for every i < n; tasks do not throw

private:
    struct Pool;
    size_t threads_;
    std::unique_ptr<Pool> pool_;
    HostFor host_ = nullptr;
    void *user_ = nullptr;
};

// While it lives, the steps on this thread use `exec` (null: this thread only).
class Pass {
public:
    explicit Pass(Exec *exec);
    ~Pass();
    Pass(const Pass &) = delete;
    Pass &operator=(const Pass &) = delete;

private:
    Exec *before_;
};

size_t threads(); // that the current step may use
void run(size_t n, Task task, void *ctx); // on the current pass; an exception of a task reaches the caller

// Rows per task: `max` on one thread, else about 4 tasks per thread so that they balance.
inline size_t block_rows(size_t rows, size_t max) {
    const size_t t = threads();
    return t < 2 ? max : std::min(std::max<size_t>(div_ceil(div_ceil(rows, 4 * t), 8) * 8, 16), max);
}

// f(i) for i < n. work: about how many operations in all.
template <class F> void each(size_t n, size_t work, const F &f) {
    if (n > 1 && work >= MIN_WORK && threads() > 1) run(n, [](void *ctx, size_t i) { (*static_cast<const F *>(ctx))(i); }, const_cast<F *>(&f));
    else for (size_t i = 0; i < n; i++) f(i);
}

// f(i, first, count) for the pieces of `len` items out of `total`.
template <class F> void chunks(size_t total, size_t len, size_t work, const F &f) {
    each(div_ceil(total, len), work, [&](size_t i) { f(i, i * len, std::min(len, total - i * len)); });
}

} // namespace tinyasrpp::par
