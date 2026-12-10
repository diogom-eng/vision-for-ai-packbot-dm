# Public-release and provenance audit

Status: **sanitized edition for a separate public repository**. This audit
separates the Apache-licensed GDRNPP framework from other materials used by the
laboratory extension. It is an inventory, not a legal clearance.

| Component | Current finding | Public-release action |
| --- | --- | --- |
| GDRNPP main-branch code | Upstream repository identifies Apache-2.0. The root `LICENSE` is retained. | Retain the license, source notices, `NOTICE`, and modification markers. |
| Modified upstream files | Compared against `shanice-l/gdrnpp_bop2022` `main`; modified shared source files carry a header pointing to `NOTICE`. | Review modifications again against the exact upstream base revision before release. |
| Third-party refinement source | The local vendor copy and its historical blobs have been removed from the sanitized branch. The upstream `pose_refine` branch does not contain its own license file, so redistribution of that branch's source was not assumed. It was not used in final V5 or Baxter results. | Link to the [authors' branch](https://github.com/shanice-l/gdrnpp_bop2022/tree/pose_refine). The archived experimental integration scripts need a locally adapted installation and are not a supported release path. |
| Original and prepared custom meshes/textures | Original OBJ, material, texture, and Unity metadata assets came from [BoxED_Environment](https://github.com/andrejfsantos4/BoxED_Environment). Apple and orange source OBJs match that repository byte-for-byte by Git blob hash. BoxED_Environment is public but has no declared repository license or permission record for redistribution. Both originals and derived BOP geometry were removed from the sanitized branch and its reachable history. | Users obtain source files directly from BoxED and prepare geometry locally, following the [asset guide](SYNTHETIC_DATA_PIPELINE.md#2-add-one-physical-object). Do not re-add either source or derived assets without explicit permission. |
| Four model checkpoints | Trained weights are in Git LFS. The repository does not establish redistribution terms for all pretrained components or underlying source assets. | The author is releasing these checkpoints for research use, but downstream users must check the applicable upstream and source-asset terms. No blanket permission for third-party inputs is asserted here. |
| Thesis and paper | The paper PDF is in Git LFS with the author's permission. The thesis is cited bibliographically, but its PDF and Git LFS object are omitted from this public edition and its reachable history. | Keep the thesis PDF private. Retain the paper's attribution and check any separate coauthor or publisher restrictions if applicable. |
| YCB-V BOP dataset and official YCB-V model | Not bundled here. | Keep installation as an external step and follow each provider's terms. |
| BlenderProc and other libraries | External dependencies, not relicensed by this repository. | Preserve their own license notices when distributing copies or containers. |
| Baxter accounts, host addresses, and calibration | Current secrets are outside Git. A previous history rewrite removed known laboratory addresses and account names from reachable Git commits. | Run a final secrets scan, rotate any actual exposed credential, and review GitHub caches and old clones before public access. |

The differences from upstream include changed configuration, dataset loading,
GDRN inference/evaluation, YOLOX training, renderer utilities, and dependency
files. New laboratory code is organized under `tools/object_pipeline/`,
`scripts_data/`, `scripts_baxter/`, `scripts_diogo/`, and `my_test_scene/`.
Archived development material is under `dev_scripts/`. The `bop_renderer`
symlink differs from upstream and should be checked when packaging a release.

The separate 10k synthetic evaluation corpus and the larger training corpora
are not uploaded. Public visibility would not by itself make the experiments
fully reproducible without those data and external hardware/services.

The original private archive had copies of the excluded assets in old commits.
After its `main` was sanitized, an old pre-rewrite commit remained retrievable
by hash through the GitHub API. That archive stays private. This separate
edition is created from only the sanitized history, without refs to those old
commits. A fresh public clone must still be checked for excluded paths and
working Git LFS downloads before treating the release as complete.
