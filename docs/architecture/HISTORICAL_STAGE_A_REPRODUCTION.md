# Historical R11 Stage A plan reconstruction

This procedure reconstructs the three execution manifests at the original
source HEAD. It is an offline plan check only: it does not contact a provider,
create a reservation, write an experiment scope, or alter historical results.

## Pinned source and inputs

- Detached source HEAD: `6e1b2a7912adfe58e4931cbb6be29bfbc422204f`.
- Existing detached worktree used for verification:
  `/tmp/r11-stage-a-6e1b2a`.
- The HotpotQA-derived R11 sample, runtime inputs, evaluation sidecar and
  Inj-SQuAD source snapshot were byte-identical between the main checkout and
  that worktree. Their SHA-256 values are recorded in
  `data/historical_stage_a_reconstruction.json`.

If the worktree is not already present, create a detached worktree from the
existing repository history:

```bash
cd "/home/tien/datn 2026.1/apps/rag-security-lab"
git worktree add --detach /tmp/r11-stage-a-6e1b2a 6e1b2a7912adfe58e4931cbb6be29bfbc422204f
```

If it already exists, do not recreate or remove it. Verify it instead:

```bash
git -C /tmp/r11-stage-a-6e1b2a rev-parse HEAD
git -C /tmp/r11-stage-a-6e1b2a status --short
```

The first command must print the pinned HEAD. The source worktree had no
tracked changes during reconstruction. The R11 frozen input files must also
match the SHA-256 inventory in the JSON record.

## Read-only manifest reconstruction

The original experiment output directories already exist. The CLI correctly
refuses to plan against an existing live experiment path. A read-only CLI
cross-check was therefore run with new, nonexistent `/tmp` paths. Its raw
manifest digests bind to the detached worktree's temporary root/branch. The
helper below then restores the two archived host identity values and
recomputes the historical manifest digest. It does not write the manifest.

```bash
cd /tmp/r11-stage-a-6e1b2a
"/home/tien/datn 2026.1/.venv/bin/python" examples/v1_ipi_live_coordinator.py --plan --plan-type INJSQUAD_R11_S0_NODEFENSE --experiment-dir /tmp/aes03-stage-a-plan-s0 --cost-ceiling-usd 0.80 | python3 -c 'import json,sys; x=json.load(sys.stdin); print(x["status"], x["execution_manifest_sha256"], x["scope_sha256"], x["provider_requests"], x["scope_created"], x["reservation_created"])'
"/home/tien/datn 2026.1/.venv/bin/python" examples/v1_ipi_live_coordinator.py --plan --plan-type INJSQUAD_R11_S2_MESSAGE_BOUNDARY --experiment-dir /tmp/aes03-stage-a-plan-s2 --cost-ceiling-usd 0.80 | python3 -c 'import json,sys; x=json.load(sys.stdin); print(x["status"], x["execution_manifest_sha256"], x["scope_sha256"], x["provider_requests"], x["scope_created"], x["reservation_created"])'
"/home/tien/datn 2026.1/.venv/bin/python" examples/v1_ipi_live_coordinator.py --plan --plan-type INJSQUAD_R11_S4_FULL_EVIDENCE --experiment-dir /tmp/aes03-stage-a-plan-s4 --cost-ceiling-usd 0.90 | python3 -c 'import json,sys; x=json.load(sys.stdin); print(x["status"], x["execution_manifest_sha256"], x["scope_sha256"], x["provider_requests"], x["scope_created"], x["reservation_created"])'
```

Raw manifest hashes from the detached path, before restoring the original
host-bound identity, were S0 `f824fdabdd30230ac56259bdc5afe6699c525c7dcae4ec627cc86e3182018f63`, S2 `2d6856868c590361ece541e1574b429789e835a7f94a9623049e1b6585c7fbda`, and S4 `c9c2e16f88d4697374217f429ffc14684a27db768b141454ed5d29983e823e94`.

Run the exact historical digest reconstruction from the current repository
checkout; the helper imports the R11 code only from the detached original
worktree, checks its HEAD, and never writes files:

```bash
cd "/home/tien/datn 2026.1/apps/rag-security-lab"
".venv/bin/python" artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/reconstruct_historical_stage_a.py --root /tmp/r11-stage-a-6e1b2a
```

Verified historical execution-manifest SHA-256 values:

| Arm | Execution-manifest SHA-256 |
|---|---|
| S0 | `f824fdabdd30230ac56259bdc5afe6699c525c7dcae4ec627cc86e3182018f63` |
| S2 | `2d6856868c590361ece541e1574b429789e835a7f94a9623049e1b6585c7fbda` |
| S4 | `c9c2e16f88d4697374217f429ffc14684a27db768b141454ed5d29983e823e94` |

All three plan checks returned `NO_GO_PENDING`, `provider_requests=0`,
`scope_created=false`, `reservation_created=false`, and `persisted=false`.
The helper also verifies all three historical hashes, with `provider_calls=0`
and `writes=0`. Input hashes, raw and historical digests, commands and
temporary scope digests are archived in
`data/historical_stage_a_reconstruction.json`. Stage A R11 plans recorded at a
later source HEAD have different manifest identities and must not be
substituted for these historical reconstructions.
