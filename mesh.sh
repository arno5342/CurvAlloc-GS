#!/usr/bin/env bash
# Extract bounded 2DGS meshes from saved DTU checkpoints.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

scans=()
mesh_args=()
output_root="${OUTPUT_ROOT:-}"
run_id=1
mesh_python="${MESH_PYTHON:-${PYTHON:-/mnt/nvme1n1/zhutianchi/.venvs/plainoctree2dgs-mesh/bin/python}}"
if [[ -z ${MESH_PYTHON:-} && -z ${PYTHON:-} && ! -x $mesh_python ]]; then mesh_python=python; fi
experiment=""
iterations=40000
gpu="${GPU:--1}"
dry_run=false
overwrite=false

fail() { printf '%s\n' "$*" >&2; exit 2; }
run() {
    printf '%q ' "$@"; printf '\n'
    if ! "$dry_run"; then "$@"; fi
}

while (($#)); do
    case "$1" in
        -h|--help)
            cat <<'HELP'
Usage: ./mesh.sh [-d scan24 ...] [--gpu N] [--dry-run]
Defaults: all 15 DTU scans, iteration 40000, median-depth TSDF.
-d/--data SCAN         Repeat to select scenes
-l/--logdir NAME       Experiment under DTU_OUTPUT_ROOT (same as train_DTU.sh)
--run 1|2              Training run (default: 1)
--iterations N         Extract from this saved iteration
--output-root DIR      Parent of scan directories (explicit path overrides --run)
--overwrite            Re-extract meshes, including when changing mesh settings
Mesh options: --mesh_res, --depth_ratio, --voxel_size, --sdf_trunc,
  --depth_trunc, --num_cluster, --min_cluster_size, --no_mask.
Both mesh files are saved in MODEL/mesh/iteration_N/.
HELP
            exit 0 ;;
        --mesh-only) shift; continue ;; # Compatibility with older invocations
        --dry-run) dry_run=true; shift; continue ;;
        --overwrite) overwrite=true; shift; continue ;;
        --no_mask) mesh_args+=("$1"); shift; continue ;;
    esac
    (($# >= 2)) || fail "Missing value for $1"
    case "$1" in
        -d|--data) scan="${2#DTU/}"; scan="${scan#scan}"
            [[ "$scan" =~ ^[1-9][0-9]*$ ]] || fail "Invalid scan: $2"
            scans+=("$scan") ;;
        --gpu) gpu="$2" ;;
        --run) run_id="$2" ;;
        --iterations) iterations="$2" ;;
        -l|--logdir) experiment="$2" ;;
        --output-root) output_root="$2" ;;
        --mesh_res|--voxel_size|--sdf_trunc|--depth_trunc|--num_cluster|--min_cluster_size|--depth_ratio)
            mesh_args+=("$1" "$2") ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift 2
done
[[ "$iterations" =~ ^[1-9][0-9]*$ ]] || fail "Invalid iteration: $iterations"
[[ "$gpu" =~ ^(-1|[0-9]+)$ ]] || fail "Invalid GPU: $gpu"
[[ "$experiment" != /* && "/$experiment/" != */../* ]] || fail "Invalid experiment name"
[[ $run_id =~ ^[12]$ ]] || fail "Invalid --run"
if [[ -z $output_root ]]; then
    output_root="${DTU_OUTPUT_ROOT:-outputs/patch_rl}${experiment:+/$experiment}/run$run_id"
    experiment=""
fi
if [[ "$gpu" != -1 ]]; then export CUDA_VISIBLE_DEVICES="$gpu"; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
(("${#scans[@]}")) || scans=(24 37 40 55 63 65 69 83 97 105 106 110 114 118 122)
if ! "$dry_run"; then command -v "$mesh_python" >/dev/null || fail "Missing mesh interpreter: $mesh_python"; fi
failed=()
for scan in "${scans[@]}"; do
    model="$output_root/scan$scan${experiment:+/$experiment}"
    ckpt="$model/point_cloud/iteration_$iterations"
    out="$model/mesh/iteration_$iterations"
    for file in "$model/cfg_args" "$ckpt/point_cloud.ply" "$ckpt/cov_mlp.pt" "$ckpt/color_mlp.pt" "$ckpt/opacity_mlp.pt"; do
        [[ -s "$file" ]] || fail "scan$scan: missing or empty checkpoint file: $file"
    done
    if ! "$overwrite" && [[ -s "$out/fuse.ply" && -s "$out/fuse_post.ply" ]]; then
        (("${#mesh_args[@]}" == 0)) || fail "Meshes already exist in $out; pass --overwrite to apply new settings."
        printf 'scan%s: existing mesh %s/fuse_post.ply\n' "$scan" "$out"
        continue
    fi
    cmd=("$mesh_python" mesh.py -m "$model" --iteration "$iterations" "${mesh_args[@]}")
    if "$overwrite"; then cmd+=(--overwrite); fi
    if ! run "${cmd[@]}"; then
        printf 'scan%s: mesh extraction failed at iteration %s\n' "$scan" "$iterations" >&2
        failed+=("scan$scan")
    fi
done
if (("${#failed[@]}")); then
    printf 'Mesh extraction failed for: %s (iteration %s)\n' "${failed[*]}" "$iterations" >&2
    exit 1
fi
