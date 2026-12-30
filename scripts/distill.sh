#!/usr/bin/env bash
# Launch once per node. torchrun sets per-GPU ranks and rendezvous variables.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  init|train|infer) mode=$1; shift ;;
  *) echo 'Usage: bash scripts/distill.sh init|train|infer [options]' >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export WAN_HIER_INFER_KERNEL=sdpa
export PYTHONUNBUFFERED=1
if [[ "$mode" == train ]]; then
    export WAN_HIER_BLOCKMASK_COMPILE=1 WAN_FLEX_KOPT=1 WAN_FLEX_MODE=default
fi
nodes=${NNODES:-1}
workers=${NPROC_PER_NODE:-1}
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ || ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo 'NNODES and NPROC_PER_NODE must be positive integers' >&2; exit 2
fi
if [[ "$mode" == init && ( "$nodes" != 1 || "$workers" != 1 ) ]]; then
    echo 'Run init once with NNODES=1 NPROC_PER_NODE=1 before distributed training.' >&2
    exit 2
fi
if [[ ${1:-} == --help || ${1:-} == -h ]] || (( nodes == 1 && workers == 1 )); then
    exec python -m "multics.distill.$mode" "$@"
fi
if (( nodes == 1 )); then
    launch=(--standalone)
else
    : "${NODE_RANK:?Set the zero-based node index}" "${MASTER_ADDR:?Set the rank-zero host address}"
    [[ "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] && (( NODE_RANK < nodes )) || exit 2
    launch=(--nnodes="$nodes" --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}")
fi
exec python -m torch.distributed.run "${launch[@]}" --nproc_per_node="$workers" --module "multics.distill.$mode" "$@"
