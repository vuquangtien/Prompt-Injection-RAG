# Source versions and identity

| Component | Source identity | Role |
|---|---|---|
| Evidence Desk / frozen AES product snapshot | Product-02 snapshot; recorded source HEAD `0d615e9d92140a74943f8773dcf683664db3b464` | Product UI and adapter; not a new algorithm version |
| Frozen AES-R1 research modules | `reboot07_aes.py`, `aes_r09_controls.py`, `injsquad_r05.py`; exact hashes in [`evaluation/FROZEN_SOURCE_IDENTITIES.json`](evaluation/FROZEN_SOURCE_IDENTITIES.json) | Frozen research algorithm/contracts |
| MixedEvidence integration | parent/base source HEAD `0c2ec8d861c7b8d656be2578d30491b8a45d5f44` | Four-arm synthetic pilot integration |
| PIArena R06 executor | source HEAD `dea48c888d90df3abba15ea980708caed078bcb4`, parent `0c2ec8d861c7b8d656be2578d30491b8a45d5f44` | Four-arm executor and analysis adapter |
| Synthetic MixedEvidence data | `AES-DEVELOPMENT-PILOT-20261203/DATASET_MANIFEST.json`; file checksums in its original `SHA256SUMS` | 20-QID synthetic development cohort |

The PIArena source was copied from the isolated executor checkout and not edited. The historical AES source modules were copied byte-for-byte. The repository packing excludes `src/parse` and the unrelated P1 comparison helper; they are not part of the thesis product or reported experiment set. No Git history from these source checkouts is merged into the destination repository.
