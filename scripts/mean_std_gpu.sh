# !/bin/bash

subdirs=(
    "ACCAD"
    "BioMotionLab_NTroje"
    "BMLmovi"
    "CMU"
    "DFaust_67"
    "Eyes_Japan_Dataset"
    "MPI_HDM05"
    "MPI_Limits"
    "MPI_mosh"
    "SSM_synced"
    "HumanEva"
    "SFU"
    "SOMA"
)

# subdirs=(
#     "HumanEva"
#     "SFU"
# )

# subdirs=(
#     "ACCAD"
# )

AMASS_ROOT="/scratch2/smsm0307/AMASS_30fps/SMPLX-G"

for sub in "${subdirs[@]}"; do
  TOP_DIR="${AMASS_ROOT}/${sub}"
  # 토픽 레벨 디렉토리가 존재하는지 확인
  if [ ! -d "$TOP_DIR" ]; then
    echo "[WARN] 디렉토리 없음: $TOP_DIR (스킵)"
    continue
  fi

  echo "Submitting job for sub-subdir: ${sub}"

  sbatch \
      --qos="big_qos" \
      --partition="big_suma_rtx3090" \
      --gres="gpu:1" \
      --job-name="${sub}" \
      --output="/scratch2/smsm0307/datasets/AMASS_log_250805/${sub}_mean.log" \
      --wrap="python compute_mean_gpu.py --amass_root ${AMASS_ROOT} --subdir_dir ${sub} --save_dir /scratch2/smsm0307/AMASS_STATS_250805"
done

# sbatch -q big_qos -p big_suma_rtx3090 --gres=gpu:1 --job-name=ACCAD --output=/scratch2/smsm0307/datasets/AMASS_log_250805/ACCAD_mean.log --wrap="python compute_mean_gpu.py --amass_root /scratch2/smsm0307/AMASS_30fps/SMPLX-G --subdir_dir ACCAD --save_dir /scratch2/smsm0307/AMASS_STATS_250805"