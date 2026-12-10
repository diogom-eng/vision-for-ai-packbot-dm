# Public-release and provenance audit

Status: **private repository; not approved for public release**. This audit
separates the Apache-licensed GDRNPP framework from other materials bundled
with the laboratory extension. It is an inventory, not a legal clearance.

| Component | Current finding | Public-release action |
| --- | --- | --- |
| GDRNPP main-branch code | Upstream repository identifies Apache-2.0. The root `LICENSE` is retained. | Retain the license, source notices, `NOTICE`, and modification markers. |
| Modified upstream files | Compared against `shanice-l/gdrnpp_bop2022` `main`; modified shared source files carry a header pointing to `NOTICE`. | Review modifications again against the exact upstream base revision before release. |
| Third-party refinement source in `third_party/gdrnpp_pose_refine/` | Compared with the GDRNPP authors' public `pose_refine` branch: 64 shared files have identical Git blobs, 6 differ, and 3 are local-only. This copy has no included license file, and the upstream `pose_refine` branch itself does not contain one. It was not used in final V5 or Baxter results. | Confirm that the upstream project's Apache-2.0 grant covers this branch and retain the relevant license/attribution, or omit the vendored copy from a public edition and link to the authors' branch. |
| Original and prepared custom meshes/textures | Original OBJ, material, texture, and Unity metadata assets came from [BoxED_Environment](https://github.com/andrejfsantos4/BoxED_Environment), where they appear under `Assets/My Assets/YCB objects/Object Models/`. Apple and orange source OBJs match that repository byte-for-byte by Git blob hash. Derived BOP meshes/textures are in `datasets/BOP_DATASETS/`. BoxED_Environment is public but has no declared repository license or permission record for redistribution. | Request a written redistribution license/permission from the asset rights holder, or omit both originals and derived versions from a public edition. |
| Four model checkpoints | Trained weights are in Git LFS. The repository does not establish redistribution terms for all pretrained components or underlying source assets. | Confirm training-weight and asset terms, and obtain any required permission before opening LFS downloads publicly. |
| Thesis and paper PDFs | The exact files supplied by Diogo Martins are in Git LFS and match `/home/diogomartins/Documents/gdrnpp_bop2022/Thesis_Diogo_Martins.pdf` and `Paper_Diogo_Martins.pdf` by SHA-256. Diogo Martins, the author, has explicitly authorized publication of these copies in this repository. | Author authorization is recorded. Keep the thesis and paper attribution intact; confirm any separate coauthor or publisher restrictions if applicable. These PDFs are not the reason this repository remains private. |
| YCB-V BOP dataset and official YCB-V model | Not bundled here. | Keep installation as an external step and follow each provider's terms. |
| BlenderProc and other libraries | External dependencies, not relicensed by this repository. | Preserve their own license notices when distributing copies or containers. |
| Baxter accounts, host addresses, and calibration | Current secrets are outside Git. A history rewrite removed known laboratory addresses and account names from reachable Git commits. | Run a final secrets scan, rotate any actual exposed credential, and review GitHub caches and old clones before public access. |

The differences from upstream include changed configuration, dataset loading,
GDRN inference/evaluation, YOLOX training, renderer utilities, and dependency
files. New laboratory code is organized under `tools/object_pipeline/`,
`scripts_data/`, `scripts_baxter/`, `scripts_diogo/`, and `my_test_scene/`.
Archived development material is under `dev_scripts/`. The `bop_renderer`
symlink differs from upstream and should be checked when packaging a release.

The separate 10k synthetic evaluation corpus and the larger training corpora
are not uploaded. Public visibility would not by itself make the experiments
fully reproducible without those data and external hardware/services.

Do not switch repository visibility until the unresolved rows have evidence
and a final tracked-file, history, LFS, and publication-rights audit passes.
