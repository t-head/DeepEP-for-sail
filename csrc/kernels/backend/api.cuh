#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#ifndef DEEPEP_LEGACY_BACKEND_GIN
namespace deep_ep::sailshmem {

std::vector<uint8_t> get_unique_id();

int init(const std::vector<uint8_t> &root_unique_id_val,
         const int& rank,
         const int& local_ranks,
         const int& num_ranks,
         const bool& low_latency_mode);

void* alloc(const size_t& size, const size_t& alignment);

void free(void* ptr);

void barrier();

void finalize();

}  // deep_ep::sailshmem
#endif
