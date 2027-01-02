#pragma once

#include <deep_ep/legacy/common/ibgda_common_device.cuh>
#include <deep_ep/legacy/common/ibgda_eic_device.h>

namespace deep_ep::legacy::eic {

#ifdef __HGGC_ARCH__

// The dispatch marker selects EIC paths independently of data batching.
constexpr uint32_t kPutDispatch = 1u << 2;
constexpr uint64_t kRecvCqBatch = 32;
constexpr uint8_t kDisableEvenPaths = 0x50;
constexpr uint8_t kDisableOddPaths = 0xa0;

__device__ static __forceinline__ uint32_t ll_dispatch_put_flags(int /*num_tokens*/) {
    return kPutDispatch;
}

// With one PE per PPU and an even number of PEs per node, local and
// global PE parity agree. SE bits 4..7 disable paths 0..3 respectively.
__device__ static __forceinline__ void select_ll_paths(ibgda_eic_sqe &sqe, int pe) {
    sqe.se |= (pe & 1) ? kDisableEvenPaths : kDisableOddPaths;
    sqe.round_robin = 1;
}

__device__ static __forceinline__ void *
get_wqe_ptr(nvshmemi_ibgda_device_qp_t *qp, uint64_t index) {
    return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(qp->tx_wq.wqe) +
        ((index & (qp->tx_wq.nwqes - 1)) << kIbgdaEicSendWqeShift));
}

__device__ static __forceinline__ void
store_sqe(void *out, const ibgda_eic_sqe &sqe) {
    auto *dst = static_cast<int4 *>(out);
    const auto *src = reinterpret_cast<const int4 *>(&sqe);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        ibgda_store_relaxed(dst + i, src[i]);
}

__device__ static __forceinline__ void
write_put(nvshmemi_ibgda_device_qp_t *qp, uint64_t laddr,
          __be32 lkey, uint64_t raddr, __be32 rkey,
          uint32_t bytes, uint64_t index, void *out, bool dispatch) {
    ibgda_eic_sqe sqe = {};
    sqe.opcode = IBGDA_EIC_WR_WRITE;
    sqe.length.sge_count = 1;
    sqe.ctrl = kIbgdaEicSgeFlag;
    sqe.se = kIbgdaEicEnableSe;
    if (dispatch)
        select_ll_paths(sqe, nvshmemi_device_state_d.node_mype);
    sqe.req_id = static_cast<uint16_t>(index);
    sqe.debug_order_id = static_cast<uint16_t>(index);
    sqe.local_cid = qp->qpn + kIbgdaEicCidOffset;
    sqe.remote_addr = raddr;
    sqe.remote_key = rkey;
    sqe.payload.sge[0].addr = laddr;
    sqe.payload.sge[0].key_hi = (lkey >> 16) & 1;
    sqe.payload.sge[0].key_lo = lkey & 0xffff;
    sqe.payload.sge[0].length = bytes;
    store_sqe(out, sqe);
}

__device__ static __forceinline__ void
write_write_imm(nvshmemi_ibgda_device_qp_t *qp, uint32_t value,
                uint64_t raddr, __be32 rkey, uint64_t index,
                void *out, int path_pe) {
    ibgda_eic_sqe sqe = {};
    sqe.opcode = IBGDA_EIC_WR_WRITE_IMM;
    sqe.length.inline_length = sizeof(value);
    sqe.ctrl = kIbgdaEicInlineFlag;
    sqe.se = kIbgdaEicEnableSe;
    if (path_pe >= 0)
        select_ll_paths(sqe, path_pe);
    sqe.req_id = static_cast<uint16_t>(index);
    sqe.debug_order_id = static_cast<uint16_t>(index);
    sqe.local_cid = qp->qpn + kIbgdaEicCidOffset;
    sqe.remote_addr = raddr;
    sqe.remote_key = rkey;
    sqe.immediate = value;
    memcpy(sqe.payload.data, &value, sizeof(value));
    store_sqe(out, sqe);
}

template <bool kPowerOfTwo = false>
__device__ static __forceinline__ void
update_cq_dbr(nvshmemi_ibgda_device_cq_t *cq, uint64_t consumer) {
    const uint32_t capacity = cq->depth * kIbgdaEicEndpoints;
    // LL initialization validates the specialized ring capacity.
    // Generic callers retain their original arithmetic.
    const uint64_t slot = kPowerOfTwo ? consumer & (capacity - 1) : consumer % capacity;
    const uint32_t value =
        (static_cast<uint32_t>(slot) << 16) |
        cq->cqn;
    st_na_release(reinterpret_cast<uint32_t *>(cq->dbrec), value);
}

__device__ static __forceinline__ bool
cqe_is_single_endpoint(uint8_t opcode) {
    return opcode == IBGDA_EIC_WC_SEND || opcode == IBGDA_EIC_WC_SEND_IMM ||
           opcode == IBGDA_EIC_WC_WRITE || opcode == IBGDA_EIC_WC_WRITE_IMM;
}

__device__ static __forceinline__ uint16_t
cqe_req_id(const ibgda_eic_cqe *cqe) {
    const auto *raw = reinterpret_cast<const uint8_t *>(cqe);
    return static_cast<uint16_t>(ld_na_relaxed(raw + 4)) |
           (static_cast<uint16_t>(ld_na_relaxed(raw + 5)) << 8);
}

template <bool kPowerOfTwo = false>
__device__ static __forceinline__ bool
cqe_ready(nvshmemi_ibgda_device_cq_t *cq, uint64_t index,
          uint32_t capacity, ibgda_eic_cqe **out, uint8_t *ready_opcode = nullptr) {
    // LL initialization guarantees the specialized capacity is a power of two.
    // Generic callers retain the original arithmetic.
    const uint64_t slot = kPowerOfTwo ? index & (capacity - 1) : index % capacity;
    auto *cqe = static_cast<ibgda_eic_cqe *>(cq->cqe) + slot;
    const uint8_t owner = ld_na_relaxed(&cqe->owner);
    const uint8_t software_owner = kPowerOfTwo ? !(index & capacity) : !((index / capacity) & 1);
    // Expected owners are 0 or 1; mismatch also rejects the initial value 255.
    if (owner != software_owner)
        return false;
    const uint8_t opcode = ld_na_relaxed(&cqe->opcode);
    if (!cqe_is_single_endpoint(opcode) &&
        ld_na_relaxed(&(cqe + 1)->owner) != software_owner)
        return false;
    *out = cqe;
    if (ready_opcode)
        *ready_opcode = opcode;
    return true;
}

template <bool kPowerOfTwo = false>
__device__ static __forceinline__ void
advance_cq(nvshmemi_ibgda_device_cq_t *cq, uint64_t consumer) {
    atomicMax(reinterpret_cast<unsigned long long *>(cq->cons_idx),
              static_cast<unsigned long long>(consumer));
    ibgda_membar();
    update_cq_dbr<kPowerOfTwo>(cq, ld_na_relaxed(cq->cons_idx));
    ibgda_membar();
}

template <bool kPowerOfTwo = false>
__device__ static __forceinline__ int
drain_cq_once(nvshmemi_ibgda_device_cq_t *cq, uint64_t target_prod,
              bool check_target, uint16_t target_req,
              bool *target_found, int *error) {
    if (target_found)
        *target_found = false;
    if (target_prod == 0)
        return 0;
    const uint32_t capacity = cq->depth * kIbgdaEicEndpoints;
    const uint64_t target = target_prod * kIbgdaEicEndpoints;
    const uint64_t consumer = ld_na_relaxed(cq->cons_idx);
    if (consumer >= target) {
        if (target_found)
            *target_found = true;
        return 0;
    }
    uint64_t scan_end = target > capacity ? target - capacity : 0;
    scan_end = max(scan_end, consumer);
    scan_end = ((scan_end + kIbgdaEicEndpoints - 1) / kIbgdaEicEndpoints) *
               kIbgdaEicEndpoints;
    bool saw_ready = false;
    bool found = false;
    uint64_t newest = consumer;
    for (uint64_t scan = target; scan > scan_end;) {
        scan -= kIbgdaEicEndpoints;
        ibgda_eic_cqe *cqe = nullptr;
        if (!cqe_ready<kPowerOfTwo>(cq, scan, capacity, &cqe))
            continue;
        const uint8_t status = ld_na_relaxed(reinterpret_cast<uint8_t *>(&cqe->status.raw));
        if (unlikely(status != IBGDA_EIC_CQE_SUCCESS)) {
            if (error)
                *error = status;
            return -1;
        }
        if (!saw_ready) {
            newest = scan + kIbgdaEicEndpoints;
            saw_ready = true;
        }
        if (check_target && cqe_req_id(cqe) == target_req) {
            found = true;
            break;
        }
        if (!check_target)
            break;
    }
    if (saw_ready && newest > consumer)
        advance_cq<kPowerOfTwo>(cq, newest);
    if (target_found)
        *target_found = found;
    return 0;
}

__device__ static __forceinline__ int
poll_cq(nvshmemi_ibgda_device_cq_t *cq, uint64_t target, int *error) {
    if (target == 0)
        return 0;
    const uint16_t req_id = static_cast<uint16_t>(target - 1);
    const uint64_t start = clock64();
    bool found = false;
    while (!found) {
        if (clock64() - start > NUM_TIMEOUT_CYCLES)
            return -1;
        const int status = drain_cq_once(
            cq, target, true, req_id, &found, error);
        if (status != 0)
            return status;
    }
    return 0;
}

__device__ static __forceinline__ bool
has_send_window(nvshmemi_ibgda_device_qp_t *qp, uint64_t posted,
                uint64_t count) {
    auto *cq = qp->tx_wq.cq;
    const uint64_t completed = ld_na_relaxed(cq->cons_idx) / kIbgdaEicEndpoints;
    // Initialization validates CQ capacity >= SQ capacity for this LL QP.
    const uint64_t capacity = qp->tx_wq.nwqes;
    const uint64_t limit = capacity > 1 ? capacity - 1 : capacity;
    const uint64_t outstanding = posted > completed ? posted - completed : 0;
    return count <= limit && outstanding <= limit - count;
}

__device__ static __forceinline__ void
wait_for_send_window(nvshmemi_ibgda_device_qp_t *qp, uint64_t posted,
                     uint64_t count) {
    if (has_send_window(qp, posted, count))
        return;
    int error = 0;
    if (drain_cq_once<true>(qp->tx_wq.cq, posted, false, 0, nullptr, &error) != 0) {
        printf("DeepEP EIC send CQ error: QP=%u, CQ=%u, posted=%llu, count=%llu, status=%d\n",
               qp->qpn, qp->tx_wq.cq->cqn, (unsigned long long)posted,
               (unsigned long long)count, error);
        trap();
    }
    const uint64_t start = clock64();
    while (!has_send_window(qp, posted, count)) {
        if (clock64() - start > NUM_TIMEOUT_CYCLES) {
            printf("DeepEP EIC send window timeout: QP=%u, CQ=%u, posted=%llu, count=%llu, "
                   "completed=%llu, SQ depth=%llu, CQ depth=%llu\n",
                   qp->qpn, qp->tx_wq.cq->cqn, (unsigned long long)posted,
                   (unsigned long long)count,
                   (unsigned long long)(ld_na_relaxed(qp->tx_wq.cq->cons_idx) / kIbgdaEicEndpoints),
                   (unsigned long long)qp->tx_wq.nwqes, (unsigned long long)qp->tx_wq.cq->depth);
            trap();
        }
        if (drain_cq_once<true>(
            qp->tx_wq.cq, posted, false, 0, nullptr, &error) != 0) {
            printf("DeepEP EIC send CQ error: QP=%u, CQ=%u, posted=%llu, count=%llu, status=%d\n",
                   qp->qpn, qp->tx_wq.cq->cqn, (unsigned long long)posted,
                   (unsigned long long)count, error);
            trap();
        }
    }
}

__device__ static __forceinline__ void
update_sq_dbr(nvshmemi_ibgda_device_qp_t *qp, uint64_t producer) {
    // LL initialization validates that the SQ/doorbell depth is a power of two.
    const uint32_t value =
        (static_cast<uint32_t>(producer & (qp->depth - 1)) << 16) | qp->qpn;
    // submit_requests orders GPU WQEs before publishing ready_head. Keep the
    // release store and compiler ordering here; post_send drains it before unlock.
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b32 [%0], %1;"
                 :: "l"(qp->tx_wq.dbrec), "r"(value) : "memory");
}

template <bool kStrong>
__device__ static __forceinline__ void
post_send(nvshmemi_ibgda_device_qp_t *qp, uint64_t new_prod_idx) {
    auto *mvars = &qp->mvars;
    ibgda_lock_acquire(&mvars->post_send_lock);
    uint64_t old = ld_na_relaxed(&mvars->tx_wq.prod_idx);
    if (new_prod_idx > old)
        wait_for_send_window(qp, old, new_prod_idx - old);
    old = kStrong
        ? atomicMax(reinterpret_cast<unsigned long long *>(&mvars->tx_wq.prod_idx),
                    static_cast<unsigned long long>(new_prod_idx))
        : atomicMax_block(reinterpret_cast<unsigned long long *>(&mvars->tx_wq.prod_idx),
                          static_cast<unsigned long long>(new_prod_idx));
    if (new_prod_idx > old) {
        update_sq_dbr(qp, new_prod_idx);
        ibgda_membar();
    }
    ibgda_lock_release(&mvars->post_send_lock);
}

template <bool kStrong, bool kAlwaysDoPostSend>
__device__ static __forceinline__ void
submit_requests(nvshmemi_ibgda_device_qp_t *qp, uint64_t base,
                uint32_t count, int message_idx = 0) {
    auto *mvars = &qp->mvars;
    const uint64_t next = base + count;
    auto *ready = reinterpret_cast<unsigned long long *>(&mvars->tx_wq.ready_head);
    if (kStrong)
        ibgda_membar();
    else
        memory_fence_cta();
    if (kStrong) {
        while (atomicCAS(ready, base, next) != base);
    } else {
        while (atomicCAS_block(ready, base, next) != base);
    }
    if (ibgda_should_post_send<kAlwaysDoPostSend>(message_idx))
        post_send<kStrong>(qp, next);
}

__device__ static __forceinline__ void
quiet(nvshmemi_ibgda_device_qp_t *qp) {
    const uint64_t target = ld_na_relaxed(&qp->mvars.tx_wq.ready_head);
    post_send<true>(qp, target);
    int error = 0;
    if (unlikely(poll_cq(qp->tx_wq.cq, target, &error) != 0)) {
        printf("DeepEP EIC quiet failed: QP=%u, CQ=%u, target=%llu, CQ consumer=%llu, status=%d\n",
               qp->qpn, qp->tx_wq.cq->cqn, (unsigned long long)target,
               (unsigned long long)ld_na_relaxed(qp->tx_wq.cq->cons_idx), error);
        trap();
    }
}

__device__ static __forceinline__ uint64_t
reserve_wqes(nvshmemi_ibgda_device_qp_t *qp, uint64_t count) {
    // The LL caller bounds in-flight WQEs; post_send reclaims CQ space on demand.
    uint64_t base;
    asm volatile("ppu.atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(base) : "l"(&qp->mvars.tx_wq.resv_head), "l"(count));
    return base;
}

__device__ static __forceinline__ void
put_nbi_warp(nvshmemi_ibgda_device_qp_t *qp, uint64_t req_rptr,
             uint64_t req_lptr, size_t bytes, int dst_pe,
             int lane_id, int message_idx, uint32_t flags = 0) {
    constexpr uint64_t kMaxMessage = 0x2000000ULL;
    uint32_t count = 0;
    __be32 lane_lkey = 0;
    uint64_t lane_laddr = 0;
    __be32 lane_rkey = 0;
    uint64_t lane_raddr = 0;
    uint64_t lane_size = 0;
    size_t remaining = bytes;
    // One lane holds each segment, including splits at the 32 MiB WQE limit.
    // Check the bound before a shuffle; whole-buffer size no longer bounds it.
    while (remaining > 0 && count < 32) {
        if (lane_id == static_cast<int>(count)) {
            const auto key_size = ibgda_get_lkey_and_rkey<true>(
                lane_laddr = req_lptr, &lane_lkey, req_rptr, dst_pe,
                &lane_raddr, &lane_rkey);
            lane_size = min(remaining, min(key_size, kMaxMessage));
        }
        const auto chunk = __shfl_sync(0xffffffff, lane_size, count);
        remaining -= chunk;
        req_lptr += chunk;
        req_rptr += chunk;
        ++count;
    }
    EP_DEVICE_ASSERT(remaining == 0 && count <= 32);
    uint64_t base = 0;
    if (lane_id == 0)
        base = reserve_wqes(qp, count);
    base = __shfl_sync(0xffffffff, base, 0);
    if (lane_id < static_cast<int>(count))
        write_put(qp, lane_laddr, lane_lkey, lane_raddr, lane_rkey,
                  lane_size, base + lane_id,
                  get_wqe_ptr(qp, base + lane_id), (flags & kPutDispatch) != 0);
    __syncwarp();
    // Both LL data paths batch by message index. notify() flushes the tail.
    if (lane_id == 0)
        submit_requests<true, false>(qp, base, count, message_idx);
    __syncwarp();
}

__device__ static __forceinline__ void
notify(nvshmemi_ibgda_device_qp_t *qp, void *rptr,
       int64_t value, int dst_pe) {
    __be32 rkey;
    uint64_t raddr;
    ibgda_get_rkey(reinterpret_cast<uint64_t>(rptr), dst_pe, &raddr, &rkey);
    const uint64_t base = reserve_wqes(qp, 1);
    // Empty dispatches (-1) follow the destination. Nonempty dispatches
    // follow the payload's source. Combine (+1) keeps the default paths.
    int path_pe = -1;
    if (value == -1)
        path_pe = dst_pe;
    else if (value < -1)
        path_pe = nvshmemi_device_state_d.node_mype;
    write_write_imm(qp, static_cast<uint32_t>(value), raddr, rkey,
                    base, get_wqe_ptr(qp, base), path_pe);
    // Force publication of the notification and preceding batched payloads.
    // The LL receiver observes WRITE_IMM; the sender need not wait for completion.
    // post_send retains on-demand CQ progress independently of this notification.
    submit_requests<true, true>(qp, base, 1);
}

__device__ static __forceinline__ void *
get_rqe_ptr(nvshmemi_ibgda_device_qp_t *qp, uint64_t index) {
    return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(qp->rx_wq.wqe) +
        ((index & (qp->rx_wq.nwqes - 1)) << kIbgdaEicRecvWqeShift));
}

__device__ static __forceinline__ void
post_rq(nvshmemi_ibgda_device_qp_t *qp, uint64_t producer) {
    // This LL-only helper runs after init_recv_queue validates the RQ depth.
    const uint32_t value =
        (static_cast<uint32_t>(producer & (qp->rx_wq.nwqes - 1)) << 16) |
        (qp->qpn & 0xffffU);
    st_na_release(reinterpret_cast<uint32_t *>(qp->rx_wq.dbrec), value);
}

// Hardware CQ progress is derivable from the software consumer; no extra state
// is shared between QPs. Small CQs return credits on every notification.
// LL receive progress has one consumer per (peer, local expert) QP. Calls and
// receive hooks must preserve the same order on the Buffer's streams.
__device__ static __forceinline__ uint64_t
recv_cq_published(const nvshmemi_ibgda_device_cq_t *cq, uint64_t consumed) {
    return cq->depth < 2 * kRecvCqBatch
        ? consumed : consumed & ~(kRecvCqBatch - 1);
}

__device__ static __forceinline__ void
replenish_rq(nvshmemi_ibgda_device_qp_t *qp, uint64_t consumed) {
    const uint64_t posted = ld_na_relaxed(&qp->mvars.rx_wq.resv_head);
    if (posted - consumed >= 32)
        return;
    // Never grant RQ entries beyond the credits already returned to the CQ.
    // One WRITE_IMM consumes one RQE and two endpoint CQEs (one logical CQ slot).
    // This also bounds bursts from overlapping calls, not just the LL test case.
    const uint64_t published = recv_cq_published(qp->rx_wq.cq, consumed);
    const uint64_t cq_available = qp->rx_wq.cq->ncqes - (consumed - published);
    const uint64_t next = consumed + min(uint64_t(qp->rx_wq.nwqes), cq_available);
    if (next <= posted)
        return;
    // This is the ordered LL consumer's software producer, not a ready flag.
    // The following fence and release doorbell retain device publication order.
    ibgda_store_relaxed(&qp->mvars.rx_wq.resv_head, next);
    asm volatile("" ::: "memory");
    __threadfence();
    post_rq(qp, next);
}

__device__ static __forceinline__ void
init_recv_queue(nvshmemi_ibgda_device_qp_t *qp) {
    auto *cq = qp->rx_wq.cq;
    EP_DEVICE_ASSERT(qp->tx_wq.cq != nullptr && qp->tx_wq.nwqes > 0 &&
                     qp->depth == qp->tx_wq.nwqes &&
                     (qp->depth & (qp->depth - 1)) == 0 &&
                     qp->tx_wq.cq->depth >= qp->tx_wq.nwqes &&
                     (qp->tx_wq.cq->depth & (qp->tx_wq.cq->depth - 1)) == 0 &&
                     // Physical CQ slots occupy the doorbell's upper 16 bits.
                     qp->tx_wq.cq->depth <= (1u << 16) / kIbgdaEicEndpoints);
    EP_DEVICE_ASSERT(qp->rx_wq.wqe != nullptr && cq != nullptr &&
                     qp->rx_wq.dbrec != nullptr && qp->rx_wq.nwqes > 0 &&
                     (qp->rx_wq.nwqes & (qp->rx_wq.nwqes - 1)) == 0 &&
                     cq->cqe != nullptr && cq->dbrec != nullptr &&
                     cq->cons_idx == &qp->mvars.rx_wq.cons_idx && cq->ncqes > 0 &&
                     cq->depth == cq->ncqes &&
                     (cq->ncqes & (cq->ncqes - 1)) == 0);
    const int lane = get_lane_id();
    const ibgda_eic_rqe empty = {};
    for (uint32_t i = lane; i < qp->rx_wq.nwqes; i += 32) {
        auto *dst = static_cast<int4 *>(get_rqe_ptr(qp, i));
        const auto *src = reinterpret_cast<const int4 *>(&empty);
        st_na_relaxed(dst, src[0]);
        st_na_relaxed(dst + 1, src[1]);
    }
    __syncwarp();
    if (lane == 0) {
        st_na_release(&qp->mvars.rx_wq.cons_idx, 0ULL);
        st_na_release(&qp->mvars.rx_wq.resv_head, 0ULL);
        replenish_rq(qp, 0);
    }
    __syncwarp();
}

// Under the ordered LL notification contract, both endpoint CQEs identify this
// epoch. Acquire the terminal flag before publishing progress or consuming data.
__device__ static __forceinline__ int64_t
consume_recv(nvshmemi_ibgda_device_qp_t *qp, const int64_t *notify_addr) {
    auto *cq = qp->rx_wq.cq;
    const uint64_t consumer = ld_na_relaxed(cq->cons_idx);
    const uint64_t physical = consumer * kIbgdaEicEndpoints;
    const uint32_t capacity = cq->ncqes * kIbgdaEicEndpoints;
    ibgda_eic_cqe *cqe = nullptr;
    uint8_t opcode;
    const uint64_t start = clock64();
    while (!cqe_ready<true>(cq, physical, capacity, &cqe, &opcode)) {
        if (clock64() - start > NUM_TIMEOUT_CYCLES) {
            printf("DeepEP EIC receive timeout: QP=%u, CQ=%u, consumer=%llu, CQ depth=%u\n",
                   qp->qpn, cq->cqn, (unsigned long long)consumer, capacity);
            trap();
        }
    }
    const uint8_t status = ld_na_relaxed(reinterpret_cast<uint8_t *>(&cqe->status.raw));
    if (unlikely(status != IBGDA_EIC_CQE_SUCCESS ||
                 opcode != IBGDA_EIC_WC_RECV_WRITE_IMM)) {
        printf("DeepEP EIC receive CQ error: QP=%u, CQ=%u, consumer=%llu, status=%u, opcode=%u\n",
               qp->qpn, cq->cqn, (unsigned long long)consumer,
               (unsigned)status, (unsigned)opcode);
        trap();
    }
    // WRITE_IMM writes a nonzero 32-bit payload into the zeroed 64-bit flag.
    // Use the LL flag's system-acquire visibility contract, as on the P2P path,
    // instead of releasing unrelated stores with a full system fence. Send and
    // next-buffer cleanup already publish their own writes before notification.
    int64_t notify_value;
    while ((notify_value = ld_acquire_sys_global(notify_addr)) == 0) {
        if (clock64() - start > NUM_TIMEOUT_CYCLES) {
            printf("DeepEP EIC receive flag timeout: QP=%u, CQ=%u, consumer=%llu\n",
                   qp->qpn, cq->cqn, (unsigned long long)consumer);
            trap();
        }
    }
    // The common acquire-load helper has no compiler memory clobber. Keep all
    // CQ/RQ progress publication after the successful acquire in compiler order.
    asm volatile("" ::: "memory");
    const uint64_t next = consumer + 1;
    // This GPU-only cursor is not a payload-ready signal: the terminal flag's
    // acquire above establishes visibility. The ordered LL consumer owns it,
    // and initialization validates the CQ alias. Hardware credit publication
    // retains its own fences below; do not release unrelated stores here.
    ibgda_store_relaxed(&qp->mvars.rx_wq.cons_idx, next);
    // The sole LL consumer owns this counter. Preserve compiler ordering here;
    // device-visible CQ publication still receives its system fence below.
    asm volatile("" ::: "memory");
    // Keep software progress and visibility per notification, but amortize the
    // NIC MMIO write. replenish_rq caps future arrivals using this same boundary,
    // so an incomplete batch need not be flushed at a kernel/hook boundary.
    if (recv_cq_published(cq, next) == next) {
        memory_fence();
        update_cq_dbr<true>(cq, next * kIbgdaEicEndpoints);
    }
    replenish_rq(qp, next);
    // Dispatch also needs the count. Reuse this acquire instead of requiring
    // another flag load; Combine only tests whether the result is nonzero.
    return notify_value;
}

#endif

}  // namespace deep_ep::legacy::eic
