# Spark Attic on two DGX Sparks

## Deployment log · 2026-12-27

On two GB10 nodes, moving 2037.5 MiB of fixed weights per node into Spark Attic freed
about 2 GiB per node at the same 4 GiB KV limit. We used 1 GiB of that space to grow
the shared KV pool by 25%. The remaining headroom allows the engine to capture more CUDA graphs.

| Configuration | Chunks per rank | Estimated shared tokens | Head available | Worker available |
| --- | ---: | ---: | ---: | ---: |
| 4 GiB, ordinary allocations | 2,048 | 4.71M | 3.3 GiB | 3.0 GiB |
| 4 GiB, Attic on | 2,048 | 4.71M | 5.3 GiB | 5.1 GiB |
| 5 GiB, Attic on | 2,560 | 5.89M | 4.3 GiB | 4.0 GiB |

All three readings are from the same startup stage, the engine's `[kv pool]` line.
Both ranks hold the same KV data in 2 MiB chunks. Count the pool once. Token counts are
engine estimates. The per-request limit is 1,048,576 tokens including output, with
eight slots sharing the pool.

The 5 GiB run warmed 48 graphs on each rank. The engine estimated another 1.22 GiB
per rank to reach the cap of 128, based on the mean size at warm-up.

| Rank | After pool | Extra graphs | HTTP | Transient allowance | Projected remaining | Idle after checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 4.25 | 1.22 | 0.20 | 0.50 | 2.33 | 4.00 |
| Worker | 4.03 | 1.22 | 0 | 0.50 | 2.31 | 3.92 |

All values are GiB. The smaller projection leaves 0.51 GiB above the 1.8 GiB admission
threshold. Graph sizes and other system activity vary. We did not fill all 128 graph
entries, run long prompts, measure throughput or test sustained load during this change.

The deployment used Plus 1.0.21, the Plus-Ten 2.8 bpw pack with the Blackfrost DWM v2
sidecar, dual-rail RDMA, DSpark and a 1 GiB Engram row cache. Both ranks verified the
sidecar tensor offsets. A deterministic 256-token code sample and two image transcription
answers matched their pre-Attic baselines byte for byte. A Responses request also passed.
The four checks recorded zero KV preemptions, memory refusals, memory reclaims or automatic
restarts. These observations cover the deployed build. The fork packages the Responses
dependency in its Dockerfile, while the tested deployment supplied it separately.

## Enable and verify

Start with the [regular setup](../README.md). This feature assumes a working Spark Attic
0.1.9 installation on **both** nodes with a validated heap and at least 2038 MiB in one
free region per node. The helper checks the installed protocol file against the digest in
`server/attic.py`. Review that dependency before changing Attic versions.

Use the regular memory settings on the first run. On the head, opt in at startup with
`PLUS_ATTIC=1 ./start.sh`. Append `--ablit` only if you already prepared that variant.
Attic is independent of the choice of checkpoint.

A short-lived helper on each node runs as root with networking and GPU access disabled,
read-only mounts and all Linux capabilities dropped. It reads the local Attic credential
and passes the allocation and lease descriptors over a local Unix socket to the regular
engine user. The model container does not mount the credential.

Each rank maps a single 2038 MiB lease before graph capture. The target and drafter share
1262.5 MiB of BF16 embeddings. Packed matrices from vision blocks 0 through 30 use another
775 MiB. Block 31 stays in ordinary memory. All 32 blocks still run.

- Check both logs for `verified 2136473600 bytes, 125 matrices` and confirm `lent_mib`
  is 2038 on each otherwise idle Attic instance in `/run/spark-attic/status.json`.
- A failed handoff or import can leave the rank using ordinary allocations. HTTP readiness
  alone cannot confirm placement. A payload verification failure aborts startup.
- After confirming placement and checking memory, merge the following optional values into
  your existing `serve.local.toml` under a single `[server]` heading. These lower thresholds
  reduce the safety margin. Keep the defaults if other workloads need that space.

```toml
[server]
kv_pool_gib = 5.0
memory_free_gib = 2.5
memory_floor_gib = 1.8
memory_hard_floor_gib = 0.7
```

Apply changes at the next idle restart with the same Attic setting. Reloading clears
in-process KV and temporary Responses history. The allocator can choose a smaller pool
when memory is tight. Verify 2560 chunks on both ranks, compare the `[mem]` projections
with the admission threshold and check `/health` for `kv_pool.chunks` and `memory.admitting`.

For the previous 4 GiB run, change only `kv_pool_gib` to 4.0 and confirm 2048 chunks after
restart. To return to upstream memory settings, remove all four overrides and omit
`PLUS_ATTIC` on the next start.
