#pragma once

#include <functional>
#include <memory>
#include <mutex>

#define EP_DECLARE_STATIC_VAR_IN_CLASS(cls, name) inline decltype(cls::name) cls::name

namespace deep_ep {

template <typename T>
class LazyInit {
public:
    explicit LazyInit(std::function<std::shared_ptr<T>()> factory)
        : factory(std::move(factory)) {}

    T* operator -> () {
        std::call_once(init_flag, [this]() { ptr = factory(); });
        return ptr.get();
    }

private:
    std::once_flag init_flag;
    std::shared_ptr<T> ptr;
    std::function<std::shared_ptr<T>()> factory;
};

} // namespace deep_ep
