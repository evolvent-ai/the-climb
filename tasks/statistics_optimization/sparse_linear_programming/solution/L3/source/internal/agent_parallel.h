#pragma once

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class AgentParallel {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, complete;
    std::function<void(int)> operation;
    int generation = 0, remaining = 0;
    bool stopping = false;

public:
    explicit AgentParallel(int count)
    {
        count = std::max(1, std::min(32, count));
        for (int worker = 1; worker < count; ++worker)
            workers.emplace_back([this, worker] {
                int observed = 0;
                std::unique_lock<std::mutex> lock(mutex);
                while (true)
                {
                    ready.wait(lock, [&] { return stopping || observed != generation; });
                    if (stopping)
                        return;
                    observed = generation;
                    const auto task = operation;
                    lock.unlock();
                    task(worker);
                    lock.lock();
                    if (--remaining == 0)
                        complete.notify_one();
                }
            });
    }

    ~AgentParallel()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto &worker : workers)
            worker.join();
    }

    int count() const { return (int)workers.size() + 1; }

    template<class Function>
    void run(int size, const Function &function, int minimum_size = 4096)
    {
        if (workers.empty() || size < minimum_size)
        {
            function(0, size, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            operation = [&](int worker) {
                function((int)((long long)size * worker / count()),
                    (int)((long long)size * (worker + 1) / count()), worker);
            };
            remaining = (int)workers.size();
            ++generation;
        }
        ready.notify_all();
        operation(0);
        std::unique_lock<std::mutex> lock(mutex);
        complete.wait(lock, [&] { return remaining == 0; });
        operation = nullptr;
    }

    template<class Function>
    void each(int size, const Function &function)
    {
        run(size, [&](int begin, int end, int) {
            for (int index = begin; index < end; ++index)
                function(index);
        });
    }
};
