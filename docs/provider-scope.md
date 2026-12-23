# MLX5/EIC/TROCE release scope

The SailSHMEM backend in this release supports MLX5, EIC and TROCE. TSOE is
not part of this release. Unsupported QP paths fail LL initialization or the
generic device-dispatch check.

The public API, Normal IBRC path, per-QP dispatch framework, MLX5/EIC
provider implementations, JIT launch configuration and generic fallback
remain unchanged. TROCE is added as an independent per-QP data path using
the device semantics from DeepEP commit `c82b008e17`, adapted to the current
provider architecture and the matching SailSHMEM TROCE provider.

TROCE low-latency remote signals use an 8-byte atomic SET operation. This
covers Dispatch receive-count publication and the normal, token-balanced and
overlap Combine completion flags. Their target slots are zero-initialized and
have one writer, so the absolute SET preserves the previous add-from-zero
result. The SET is encoded as one inline SEND_INVAL WQEBB and does not append
the zero-length RDMA_READ required by the old TROCE atomic fetch-and-add
sequence. Normal cumulative counters retain the SailSHMEM SIGNAL_ADD path.
Build and deploy DeepEP and SailSHMEM as a matched pair; do not reuse old
vendored headers or static libraries.

## EIC Normal initialization

On homogeneous EIC nodes (`fic2` / virtualized `vsolar`), the SailSHMEM Normal
IBRC path sets `EIC_SIM_ATOMIC_TYPE=1` before SailSHMEM opens verbs devices.
It also sets the older `EIC_ENABLE_SIM_ATOMIC=1` compatibility spelling. This
matches the existing EIC absolute-counter protocol with two 32-bit copies;
incompatible explicit values are replaced, not preserved as overrides.
The check only reads sysfs, without opening a verbs context. It does not rely
on `SAILSHMEM_NIC_TYPE`, which is not a SailSHMEM provider selector.
LL, GIN, network-disabled paths, and non-EIC nodes do not perform this setup.
Mixed MLX5/EIC nodes are outside the homogeneous-provider deployment contract
and are not guessed from one of their devices.
