#pragma once

#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <unordered_map>
#include <string>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/compiled.cuh>

#include "../utils/format.hpp"
#include "../utils/hash.hpp"
#include "../utils/lazy_init.hpp"
#include "../utils/system.hpp"
#include "cache.hpp"
#include "device_runtime.hpp"

namespace deep_ep::jit {

class Compiler {
    inline static std::mutex compile_mutex;
    inline static std::unordered_map<std::string, std::shared_ptr<std::mutex>> compile_locks;

    static std::shared_ptr<std::mutex> get_compile_lock(const std::filesystem::path& path) {
        std::lock_guard<std::mutex> lock(compile_mutex);
        auto& mutex = compile_locks[std::filesystem::absolute(path).lexically_normal().string()];
        if (mutex == nullptr)
            mutex = std::make_shared<std::mutex>();
        return mutex;
    }

public:
    static std::filesystem::path library_root_path;
    static std::filesystem::path library_include_path;
    static std::filesystem::path sdk_home;
    static std::filesystem::path pccl_root;
    static std::filesystem::path hgobjdump_path;

    static void prepare_init(const std::string& library_root_path,
                             const std::string& sdk_home_path_by_python,
                             const std::string& pccl_root_path_by_python,
                             const std::string& hgobjdump_path_by_python) {
        // NOTES: if you are adding some third-party includes for kernels, please add its hash value
        Compiler::library_root_path = library_root_path;
        Compiler::library_include_path = Compiler::library_root_path / "include";
        Compiler::sdk_home = sdk_home_path_by_python;
        Compiler::pccl_root = pccl_root_path_by_python;
        Compiler::hgobjdump_path = hgobjdump_path_by_python;
    }

    std::string signature, flags;
    // RDC-related flags kept separate from the always-applied `flags` so that
    // build() can opt-in per kernel via composition instead of removing tokens
    // from an already-assembled command line.  When the environment does not
    // provide sailSHMEM/NVSHMEM, this stays empty and no device link happens.
    // Format: "-rdc=true -L<dir>/lib -lsailshmem_device" (and future device libs).
    std::string rdc_flags;
    std::filesystem::path cache_dir_path;

    Compiler() {
        EP_HOST_ASSERT(not library_root_path.empty());
        EP_HOST_ASSERT(not library_include_path.empty());
        EP_HOST_ASSERT(not sdk_home.empty());
        // pccl_root is optional (only needed for elastic kernels)
        // EP_HOST_ASSERT(not pccl_root.empty());
        EP_HOST_ASSERT(not hgobjdump_path.empty());

        // Cache settings
        cache_dir_path = std::filesystem::path(get_env<std::string>("HOME")) / ".deep_ep";
        if (const auto env_cache_dir_path = get_env<std::string>("EP_JIT_CACHE_DIR"); not env_cache_dir_path.empty())
            cache_dir_path = env_cache_dir_path;

        // The compiler flags applied to all derived compilers
        signature = "unknown-compiler";
        flags = fmt::format("-std=c++{}", get_env<int>("EP_JIT_CPP_STANDARD", 20));
        if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_PTXAS_VERBOSE", 0))
            flags += " --llvm-options --resource-usage";
        if (get_env("EP_JIT_PTXAS_CHECK", 0))
            flags += " --llvm-options=--ppu-warn-lmem-usage";
        if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_WITH_LINEINFO", 0))
            flags += " -Xcompiler -rdynamic -lineinfo";
        // EP_JIT_SAVE_TEMPS=1 keeps HGCC intermediates with device source line
        // mapping in the per-call cache directory, alongside kernel.hgbin.
        if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_SAVE_TEMPS", 0))
            flags += " -keep -lineinfo";
        // The PCCL include path is needed by elastic (v2) JIT kernels as well, not
        // only by the GIN backend: `kernels/elastic/{barrier,combine,dispatch}.hpp`
        // include <pccl.h> / <pccl_device.h>. So add it whenever Python handed us a
        // PCCL root, otherwise a non-GIN build could not JIT the elastic kernels.
        if (not pccl_root.empty())
            flags += fmt::format(" -I {}/include", pccl_root.c_str());

        // EP_GIN_GDAKI_DEBUG toggles debug instrumentation inside the pccl GIN device
        // headers (pccl_device/gin/gdaki/*, gin_barrier__funcs.h). Those are compiled by
        // both the legacy GIN backend and the elastic (v2) engram-fetch kernels, so this
        // must not be gated on DEEPEP_LEGACY_BACKEND_GIN.
        if (get_env("EP_GIN_GDAKI_DEBUG", 0))
            flags += " -DPCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG=1";

        // Some special flags for EP
        // TODO: make it more general, e.g. `EP_JIT_EXTRA_FLAGS`
        const int num_topk_idx_bits = get_env<int>("EP_NUM_TOPK_IDX_BITS", EP_NUM_TOPK_IDX_BITS);
        EP_HOST_ASSERT(num_topk_idx_bits == EP_NUM_TOPK_IDX_BITS and
                       "EP_NUM_TOPK_IDX_BITS must match this wheel; rebuild DeepEP instead of overriding its ABI");
        flags += fmt::format(" -DEP_NUM_TOPK_IDX_BITS={}", EP_NUM_TOPK_IDX_BITS);

        // Mirror the AOT profiler switch: setup.py adds `-DENABLE_PROFILER` to the
        // main extension when DEEPEP_PROFILER_ENABLE=1. Tie JIT kernels to the same
        // build state so their INSPECT() instrumentation and the combine
        // launch_count increment are compiled in; otherwise JIT kernels stay silent
        // and dump_profiler() emits nothing (launch_count never advances).
#ifdef ENABLE_PROFILER
        flags += " -DENABLE_PROFILER";
#endif

        // Mirror the AOT backend selection: backend_traits.cuh only declares the
        // backend this build was configured for, so a JIT kernel compiled without
        // this macro would name a struct that does not exist in its own
        // translation unit (and would pick the wrong communication primitives).
        // The include path and the GDAKI debug switch are both handled above, since
        // elastic (v2) JIT kernels need them too; only the backend-selection macro
        // itself is legacy-GIN specific.
#ifdef DEEPEP_LEGACY_BACKEND_GIN
        flags += " -DDEEPEP_LEGACY_BACKEND_GIN";
        EP_HOST_ASSERT(not pccl_root.empty() and
                       "This DeepEP was built for the PCCL GIN backend but no PCCL root was found");
#endif
    }

    virtual ~Compiler() = default;

    std::filesystem::path make_tmp_dir() const {
        return make_dirs(cache_dir_path / "tmp");
    }

    static void fsync_path(const std::filesystem::path& path) {
        const auto fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            ::fsync(fd);
            ::close(fd);
        }
    }

    // Recursively fsync a directory: files and subdirectories first (bottom-up), then the directory itself
    // NOTES: ensures data and directory entries are visible on other nodes in distributed filesystems
    static void fsync_dir(const std::filesystem::path& dir_path) { // NOLINT(*-no-recursion)
        for (const auto& entry: std::filesystem::directory_iterator(dir_path)) {
            if (entry.is_directory())
                fsync_dir(entry.path());
            else if (entry.is_regular_file())
                fsync_path(entry.path());
        }
        fsync_path(dir_path);
    }

    static void put(const std::filesystem::path& path, const std::string& data) {
        std::ofstream out(path, std::ios::binary);
        EP_HOST_ASSERT(out.write(data.data(), data.size()));
        out.close();

        // NOTES: fsync to ensure the data is visible to other processes (e.g., HGCC)
        // on distributed filesystems, where `close()` alone does not guarantee persistence
        fsync_path(path);
    }

    // Acquire per-kernel exclusive lock, compile if needed.
    // Ensures only one process compiles a given kernel; others wait and reuse the result.
    // NOTES: `compile_flags` is passed explicitly (rather than read from `this->flags`) so that
    // `build()` can supply a per-call, RDC-stripped variant without mutating the member.
    // This keeps the method const-correct and safe under concurrent invocation.
    void lock_and_compile(const std::string& lock_name, const std::string& code,
                          const std::filesystem::path& dir_path,
                          const std::string& compile_flags) const {
        // Fast path: if dir_path already exists on disk (warm cache), skip locking entirely
        if (KernelRuntime::check_validity(dir_path))
            return;

        // Ensure lock directory exists
        const auto lock_dir = make_dirs(cache_dir_path / "locks");
        const auto lock_path = lock_dir / (lock_name + ".lock");

        // POSIX record locks are process-scoped; serialize threads before opening the same lock file.
        const auto thread_mutex = get_compile_lock(lock_path);
        std::lock_guard<std::mutex> thread_lock(*thread_mutex);
        if (KernelRuntime::check_validity(dir_path))
            return;

        // Open lock file (create if not exists)
        int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        EP_HOST_ASSERT(lock_fd >= 0 && "Failed to open JIT lock file");

        // RAII guard for the lock fd.  Releases the POSIX flock and closes the fd
        // on any exit path — normal return or exception.  Without this, a throw from
        // compile() (EP_HOST_ASSERT → EPException) would leak the fd and leave the
        // F_WRLCK held until process exit, potentially deadlocking other ranks
        // waiting on F_SETLKW for the same kernel lock.
        struct FlockGuard {
            int fd;
            ~FlockGuard() {
                if (fd >= 0) {
                    struct flock ul{};
                    ul.l_type = F_UNLCK;
                    ul.l_whence = SEEK_SET;
                    ::fcntl(fd, F_SETLK, &ul);
                    ::close(fd);
                }
            }
        } lock_guard{lock_fd};

        // Acquire exclusive lock (blocks until available).
        // F_SETLKW is interruptible by signals (returns -1 with errno=EINTR);
        // retry transparently so a stray signal (e.g., SIGCHLD, profiler) doesn't
        // cause us to bypass the lock and race with another compiler.
        struct flock fl{};
        fl.l_type = F_WRLCK;
        fl.l_whence = SEEK_SET;
        int ret;
        do {
            ret = ::fcntl(lock_fd, F_SETLKW, &fl);
        } while (ret == -1 && errno == EINTR);
        EP_HOST_ASSERT(ret == 0 && "Failed to acquire JIT compile lock");

        // Double-check: another process may have completed the compile while we waited
        if (KernelRuntime::check_validity(dir_path))
            return;  // lock_guard destructor releases

        // We are the exclusive compiler for this kernel.
        // RAII guard for the temp directory: if compile() or any subsequent step
        // throws, the orphaned temp dir is cleaned up automatically.
        const auto tmp_dir_path = make_tmp_dir() / get_uuid();
        make_dirs(tmp_dir_path);

        struct TmpDirGuard {
            const std::filesystem::path& path;
            bool consumed = false;
            ~TmpDirGuard() {
                if (!consumed) {
                    std::error_code ec;
                    std::filesystem::remove_all(path, ec);  // best-effort
                }
            }
        } tmp_guard{tmp_dir_path};

        // Compile into the temporary directory
        const auto tmp_hgbin_path = tmp_dir_path / "kernel.hgbin";
        compile(code, tmp_dir_path, tmp_hgbin_path, compile_flags);

        // Disassemble if needed
        if (get_env<int>("EP_JIT_DUMP_ISA")) {
            const auto tmp_isa_path = tmp_dir_path / "kernel.isa";
            disassemble(tmp_hgbin_path, tmp_isa_path);
        }

        // Fsync before rename to ensure visibility on distributed filesystems
        fsync_dir(tmp_dir_path);

        // Atomically rename the temporary directory to the final cache path
        make_dirs(dir_path.parent_path());
        std::error_code error_code;
        std::filesystem::rename(tmp_dir_path, dir_path, error_code);
        if (error_code) {
            // Only accept a concurrent publisher if its artifact is complete.
            EP_HOST_ASSERT(KernelRuntime::check_validity(dir_path) and
                           "Failed to publish JIT cache artifact");
            safe_remove_all(tmp_dir_path);
        }

        // Mark tmp dir as consumed (either renamed or explicitly cleaned above);
        // prevents TmpDirGuard destructor from double-removing.
        tmp_guard.consumed = true;

        // lock_guard destructor releases flock and closes fd
    }

    std::string get_effective_flags(bool init_sailshmem, bool skip_rdc) const {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
        EP_HOST_ASSERT(not init_sailshmem and "SailSHMEM initialization is unavailable in a PCCL GIN build");
#else
        EP_HOST_ASSERT((not init_sailshmem or
                        (not skip_rdc and not rdc_flags.empty() and rdc_flags.find("-rdc=true") != std::string::npos)) and
                       "SailSHMEM device-state initialization requires RDC and the device library");
#endif
        auto effective_flags = flags;
        if (not skip_rdc and not rdc_flags.empty())
            effective_flags += " " + rdc_flags;
        return effective_flags;
    }

    std::shared_ptr<KernelRuntime> build(const std::string& name, const std::string& code,
                                         bool init_sailshmem = false, bool skip_rdc = false) const {
        // Compose the effective flag list per call:
        //   base `flags`  — always applied (include paths, arch, common defines)
        //   `rdc_flags`   — appended only when the caller needs device-linked NVSHMEM
        //                   (i.e., !skip_rdc and the environment supplied sailSHMEM/NVSHMEM).
        // This avoids the previous "stuff everything into `flags` then string-surgery it out"
        // pattern, which was brittle against future device libraries (e.g., -lpccl_device),
        // adjacent -L flags in extra user flags, and token-boundary edge cases.
        const auto effective_flags = get_effective_flags(init_sailshmem, skip_rdc);

        const auto kernel_signature = fmt::format("{}$${}$${}$${}", name, signature, effective_flags, code);
        const auto kernel_hash = get_hex_digest(kernel_signature);
        const auto dir_path = cache_dir_path / "cache" / fmt::format("kernel.{}.{}", name, kernel_hash);

        // Capture may only reuse a kernel that was already loaded before capture began.
        if (const auto runtime = kernel_runtime_cache->get(dir_path, init_sailshmem, /*allow_load=*/false); runtime != nullptr)
            return runtime;

        // Guard: compilation inside CUDA graph capture is not supported
        hggcStreamCaptureStatus capture_status;
        HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &capture_status));
        if (capture_status != hggcStreamCaptureStatusNone) {
            printf("ERROR: JIT kernel '%s' is not pre-warmed but we are inside CUDA graph capture.\n"
                   "Run this config once outside torch.cuda.graph() first.\n", name.c_str());
            EP_HOST_ASSERT(false && "JIT hgbin not pre-warmed; capture-time compile is unsupported");
        }

        // Compile under per-kernel exclusive lock (only one process compiles a given kernel;
        // others wait for the winner and reuse its result — eliminates cold-start race)
        lock_and_compile(fmt::format("{}.{}", name, kernel_hash), code, dir_path, effective_flags);

        // Put into the runtime cache
        const auto runtime = kernel_runtime_cache->get(dir_path, init_sailshmem);
        EP_HOST_ASSERT(runtime != nullptr);
        return runtime;
    }

    static void disassemble(const std::filesystem::path &hgbin_path, const std::filesystem::path &isa_path) {
        // Disassemble the HGBIN file to PPU ISA
        const auto command = fmt::format("{} --dump-isa {} > {}", hgobjdump_path.c_str(), hgbin_path.c_str(), isa_path.c_str());
        if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_PRINT_COMPILER_COMMAND", 0))
            printf("Running hgobjdump command: %s\n", command.c_str());
        const auto [return_code, output] = call_external_command(command);
        if (return_code != 0) {
            printf("hgobjdump failed: %s\n", output.c_str());
            EP_HOST_ASSERT(false and "hgobjdump failed");
        }
    }

    virtual void compile(const std::string &code, const std::filesystem::path& dir_path, const std::filesystem::path &hgbin_path, const std::string &compile_flags) const = 0;
};

EP_DECLARE_STATIC_VAR_IN_CLASS(Compiler, library_root_path);
EP_DECLARE_STATIC_VAR_IN_CLASS(Compiler, library_include_path);
EP_DECLARE_STATIC_VAR_IN_CLASS(Compiler, sdk_home);
EP_DECLARE_STATIC_VAR_IN_CLASS(Compiler, pccl_root);
EP_DECLARE_STATIC_VAR_IN_CLASS(Compiler, hgobjdump_path);

class HGCCCompiler final: public Compiler {
    std::filesystem::path hgcc_path;

    std::pair<int, int> get_hgcc_version() const {
        EP_HOST_ASSERT(std::filesystem::exists(hgcc_path));

        // Call the version command
        const auto command = std::string(hgcc_path) + " --version";
        const auto [return_code, output] = call_external_command(command);
        EP_HOST_ASSERT(return_code == 0);

        int major, minor;
        std::smatch match;
        EP_HOST_ASSERT(std::regex_search(output, match, std::regex(R"((?:release|version)\s+(\d+\.\d+))")));
        std::sscanf(match[1].str().c_str(), "%d.%d", &major, &minor);
        return {major, minor};
    }

public:
    explicit HGCCCompiler(const std::string& target_arch = "") {
        hgcc_path = sdk_home / "bin/hgcc";
        if (const auto override_path = get_env<std::string>("EP_JIT_HGCC_COMPILER"); not override_path.empty())
            hgcc_path = override_path;
        const auto [hgcc_major, hgcc_minor] = get_hgcc_version();
        signature = fmt::format("HGCC{}.{}", hgcc_major, hgcc_minor);
        int arch;
        if (target_arch.empty()) {
            const auto [major, minor] = device_runtime->get_arch_pair();
            arch = major * 10 + minor;
        } else {
            EP_HOST_ASSERT(target_arch == "80" or target_arch == "89");
            arch = std::stoi(target_arch);
        }
        switch (arch) {
            case 80: flags += " -arch=ppu_10"; break;
            case 89: flags += " -arch=ppu_15"; break;
            default: EP_HOST_ASSERT(false and "Unsupported PPU architecture");
        }
        flags += " -O3 -dopt 3 -Xcompiler -fPIC --expt-relaxed-constexpr --expt-extended-lambda";

        // PPU does not support aggressive PTX cache-hint instructions (ld.global.nc.L1::no_allocate,
        // st.global.L1::no_allocate) on P2P IPC mapped memory.  The AOT build already passes this
        // define via setup.py; mirror it here for JIT-compiled kernels.
        flags += " -DDISABLE_AGGRESSIVE_PTX_INSTRS";

        for (const auto& path : {library_include_path, sdk_home / "include", sdk_home / "include/hgtx3"})
            flags += fmt::format(" -I{}", path.c_str());
        if (std::filesystem::is_regular_file(sdk_home / "include/sail/cooperative_groups.h"))
            flags += " -DDEEPEP_USE_SDK_2V3";
        if (std::filesystem::exists(sdk_home / "include/sail"))
            flags += fmt::format(" -I{}", (sdk_home / "include/sail").c_str());
        // NVSHMEM/sailSHMEM include path (required for legacy kernel JIT).
        // NOTE: include path is always applied via `flags` (cheap, harmless).
        // The RDC + device-link piece goes into `rdc_flags` so build() can opt
        // in per-kernel (see build() and the `skip_rdc` parameter).  Concretely:
        //   * legacy dispatch/combine kernels use the NVSHMEM device API -> need rdc
        //   * legacy helper kernels (intranode, get_dispatch_layout, ...) don't
        //     touch nvshmem device symbols -> pass skip_rdc=true and get single-step hgbin
#ifndef DEEPEP_LEGACY_BACKEND_GIN
        if (const auto sailshmem_dir = get_env<std::string>("SAILSHMEM_DIR"); not sailshmem_dir.empty()) {
            flags += fmt::format(" -I{}/include", sailshmem_dir);
            rdc_flags = fmt::format("-rdc=true -L{}/lib -lsailshmem_device", sailshmem_dir);
        }
#endif
        // Extra user-specified flags (e.g., additional -I paths, -D defines)
        if (const auto extra = get_env<std::string>("EP_JIT_EXTRA_FLAGS"); not extra.empty())
            flags += " " + extra;

        // Parent csrc/ directory for cross-module includes (e.g., "../../jit/...").
        // Wheel layout uses <library_root>/include/ as the csrc-equivalent root; the dev tree uses csrc/.
        auto csrc_wheel_path = library_root_path / "include";
        auto csrc_devtree_path = library_root_path.parent_path() / "csrc";
        if (std::filesystem::exists(csrc_wheel_path / "jit"))
            flags += fmt::format(" -I{}", std::filesystem::canonical(csrc_wheel_path).c_str());
        else if (std::filesystem::exists(csrc_devtree_path))
            flags += fmt::format(" -I{}", std::filesystem::canonical(csrc_devtree_path).c_str());
    }

    void compile(const std::string& code, const std::filesystem::path& dir_path,
                 const std::filesystem::path& hgbin_path, const std::string& compile_flags) const override {
        // Write the code into the cache directory
        const auto code_path = dir_path / "kernel.cu";
        put(code_path, code);

        // Compile to HGBIN
        // Use per-call unique dir_path as cwd to avoid intermediate file races
        const auto compile_dir = dir_path;

        // Check if RDC mode is enabled (requires two-step: compile + device link)
        const bool use_rdc = compile_flags.find("-rdc=true") != std::string::npos;
        std::string output;

        if (use_rdc) {
            // Two-step compilation for RDC (needed for NVSHMEM device linking):
            // Step 1: Compile to relocatable device code (.o)
            // NOTES: per-kernel exclusive lock in lock_and_compile() ensures only one process
            // compiles a given kernel — no need for inner flock serialization.
            // TMPDIR isolates each compile's intermediate files into its own per-call dir.
            const auto obj_path = dir_path / "kernel.o";
            const auto compile_command = fmt::format("cd {} && TMPDIR={} {} {} -dc -o {} {}",
                compile_dir.c_str(), compile_dir.c_str(), hgcc_path.c_str(), code_path.c_str(), obj_path.c_str(), compile_flags);
            if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_PRINT_COMPILER_COMMAND", 0))
                printf("Running HGCC compile command: %s\n", compile_command.c_str());
            const auto [compile_rc, compile_out] = call_external_command(compile_command);
            if (compile_rc != 0) {
                printf("HGCC compilation (step 1) failed: %s\n", compile_out.c_str());
                EP_HOST_ASSERT(false and "HGCC compilation failed");
            }
            output = compile_out;

            // Step 2: Device-link to produce final hgbin with resolved NVSHMEM symbols
            const auto dlink_command = fmt::format("cd {} && TMPDIR={} {} {} -dlink -hgbin -o {} {}",
                compile_dir.c_str(), compile_dir.c_str(), hgcc_path.c_str(), obj_path.c_str(), hgbin_path.c_str(), compile_flags);
            if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_PRINT_COMPILER_COMMAND", 0))
                printf("Running HGCC dlink command: %s\n", dlink_command.c_str());
            const auto [dlink_rc, dlink_out] = call_external_command(dlink_command);
            if (dlink_rc != 0) {
                printf("HGCC device-link (step 2) failed: %s\n", dlink_out.c_str());
                EP_HOST_ASSERT(false and "HGCC device-link failed");
            }
        } else {
            // Single-step compilation (no RDC)
            const auto command = fmt::format("cd {} && {} {} -hgbin -o {} {}",
                compile_dir.c_str(), hgcc_path.c_str(), code_path.c_str(), hgbin_path.c_str(), compile_flags);
            if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_PRINT_COMPILER_COMMAND", 0))
                printf("Running HGCC command: %s\n", command.c_str());
            const auto [return_code, cmd_output] = call_external_command(command);
            if (return_code != 0) {
                printf("HGCC compilation failed: %s\n", cmd_output.c_str());
                EP_HOST_ASSERT(false and "HGCC compilation failed");
            }
            output = cmd_output;
        }

        // Check local memory usage
        if (get_env("EP_JIT_PTXAS_CHECK", 0))
            EP_HOST_ASSERT(not std::regex_search(output, std::regex(R"(Local memory (is )?used)")));

        // Print PTXAS log
        if (get_env("EP_JIT_DEBUG", 0) or get_env("EP_JIT_PTXAS_VERBOSE", 0))
            printf("%s", output.c_str());
    }
};

inline auto compiler = LazyInit<Compiler>([]() -> std::shared_ptr<Compiler> {
    return std::make_shared<HGCCCompiler>();
});

} // namespace deep_ep::jit
