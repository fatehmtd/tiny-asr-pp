#include "par.h"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include "error.h"
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tinyasrpp::par {

namespace {
thread_local Exec *current = nullptr; // none inside a task: steps within it run where they are

inline void relax() {
#if defined(_M_ARM64) && !defined(__clang__)
    __isb(_ARM64_BARRIER_SY);
#elif defined(_MSC_VER)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ volatile("isb");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

// Waits for a step to come, or for the others to finish theirs, before going to sleep: tens of microseconds.
// shortcut: a fixed time, until power use on phones is measured (upstream adapts it to how long waking up takes)
template <class F> void spin(const F &done) {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    constexpr int CHECKS = 1000; // a pause takes about 40 to 140 cycles
#else
    constexpr int CHECKS = 20000;
#endif
    for (int i = 0; i < CHECKS && !done(); i++) relax();
}
} // namespace

// threads - 1 workers, started on first use. Tasks are taken from a counter: a slower core just takes fewer.
struct Exec::Pool {
    std::mutex busy;  // one step at a time (several sessions on one model): the others run where they are
    std::mutex state; // guards what follows; epoch and active are atomic only to be spun on
    std::condition_variable wake, done;
    Task task = nullptr; // null: no job
    void *ctx = nullptr;
    size_t n = 0;
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> epoch{0};
    std::atomic<size_t> active{0}; // workers inside the job
    bool quit = false;
    std::vector<std::thread> workers;

    ~Pool() {
        {
            const std::lock_guard<std::mutex> l(state);
            quit = true;
            epoch++;
        }
        wake.notify_all();
        for (std::thread &t : workers) t.join();
    }

    void work(Task f, void *c, size_t count) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) f(c, i);
    }

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            spin([&] { return epoch.load(std::memory_order_acquire) != seen; });
            std::unique_lock<std::mutex> l(state);
            wake.wait(l, [&] { return quit || (task && epoch != seen); });
            if (quit) return;
            seen = epoch;
            active++;
            const Task f = task;
            void *const c = ctx;
            const size_t count = n;
            l.unlock();
            work(f, c, count);
            l.lock();
            if (--active == 0) done.notify_one();
        }
    }

    void run(size_t threads, size_t count, Task f, void *c) {
        const std::unique_lock<std::mutex> mine(busy, std::try_to_lock);
        if (!mine) {
            for (size_t i = 0; i < count; i++) f(c, i);
            return;
        }
        if (workers.empty()) {
            try {
                workers.reserve(threads - 1);
                while (workers.size() + 1 < threads) workers.emplace_back([this] { worker(); });
            } catch (const std::system_error &) { // fewer threads: the work still gets done
            }
        }
        {
            const std::lock_guard<std::mutex> l(state);
            task = f;
            ctx = c;
            n = count;
            next = 0;
            epoch++;
        }
        wake.notify_all();
        work(f, c, count);
        std::unique_lock<std::mutex> l(state);
        task = nullptr; // a worker that comes late finds nothing
        if (active) {
            l.unlock();
            spin([&] { return active.load(std::memory_order_acquire) == 0; });
            l.lock();
            done.wait(l, [&] { return active == 0; });
        }
    }
};

// 256: more is a mistake, and each one is a real thread
Exec::Exec(size_t threads) : threads_(std::min<size_t>(threads, 256)), pool_(std::make_unique<Pool>()) {}
Exec::Exec(HostFor f, void *user, size_t threads) : threads_(std::min<size_t>(threads, 256)), host_(f), user_(user) {}
Exec::~Exec() = default;

void Exec::run(size_t n, Task task, void *ctx) {
    if (host_) host_(user_, n, task, ctx);
    else pool_->run(threads_, n, task, ctx);
}

Pass::Pass(Exec *exec) : before_(current) { current = exec; }
Pass::~Pass() { current = before_; }

size_t threads() { return current ? current->threads() : 1; }

void run(size_t n, Task task, void *ctx) {
    struct Step {
        Task task;
        void *ctx;
        size_t n;
        std::atomic<size_t> ran{0};
        std::mutex lock;
        std::exception_ptr error;
    } step{task, ctx, n, {}, {}, {}};
    Exec *const exec = current;
    exec->run(n, [](void *c, size_t i) {
        Step &s = *static_cast<Step *>(c);
        if (i >= s.n) return; // a host's mistake
        const Pass alone(nullptr);
        try {
            s.task(s.ctx, i);
        } catch (...) {
            const std::lock_guard<std::mutex> l(s.lock);
            s.error = std::current_exception();
        }
        s.ran++;
    }, &step);
    if (step.error) std::rethrow_exception(step.error);
    if (step.ran < n) throw Error("parallel_for: not every task ran");
}

} // namespace tinyasrpp::par
