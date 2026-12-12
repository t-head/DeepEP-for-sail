metadata = dict(
    name="test_ppu_low_latency_890P_CX8_experts256_hiddensize6144_ranks8_nodes1_tokens128_topk8",
    creator="DeepEP CI",
)

labels = ["DeepEP_perf", "daily"]

work_root = "DeepEP/tests"
case_name = "test_ppu_low_latency_890P_CX8_experts256_hiddensize6144_ranks8_nodes1_tokens128_topk8"
command = "python /home/image/DeepEP/tests/test_low_latency.py --daily --num-experts 256 --hidden-size 6144 --num-pernode 8 --num-tokens 128 --num-topk 8 --ll-with-icn 1 --without-barrier --allow-mnnvl"
pipeline = [
    dict(type="DeepEP_perf.OnePlanRunner",
        case_name=case_name,
        work_root=work_root,
        mpi_command=command
        ),
    dict(
        type="DeepEP_perf.DeepEPDataCollector",
        category="DeepEP_perf",
    ),
    dict(
        type='ppu.UploadResult',
        suite="DeepEP",
        category="low_latency",
        run_type="performance",
    ),
]
