CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$CODE_DIR/stage_b_env.sh"
export PXR_WORK_THREAD_LIMIT=2 TBB_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export RP_RGB_WARMUP_S="${RP_RGB_WARMUP_S:-240}"
