# !/bin/bash

# subdirs=(
#     "ACCAD/Female1General_c3d"
#     "ACCAD/Female1Gestures_c3d"
#     "ACCAD/Female1Running_c3d"
#     "ACCAD/Female1Walking_c3d"
#     "ACCAD/Male1General_c3d"
#     "ACCAD/Male1Running_c3d"
#     "ACCAD/Male1Walking_c3d"
#     "ACCAD/Male2General_c3d"
#     "ACCAD/Male2MartialArtsExtended_c3d"
#     "ACCAD/Male2MartialArtsKicks_c3d"
#     "BioMotionLab_NTroje"
#     "BMLmovi"
#     "CMU"
#     "DFaust_67"
#     "Eyes_Japan_Dataset"
#     "MPI_HDM05"
#     "MPI_Limits"
#     "MPI_mosh"
#     "SSM_synced"
#     "HumanEva"
#     "SFU"
# )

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
#   "SOMA"
# )

# "SOMA"

# subdirs=(
#     "SSM_synced"
# )

AMASS_ROOT="/scratch2/smsm0307/AMASS_30fps/SMPLX-G"

for sub in "${subdirs[@]}"; do
  TOP_DIR="${AMASS_ROOT}/${sub}"
  # 토픽 레벨 디렉토리가 존재하는지 확인
  if [ ! -d "$TOP_DIR" ]; then
    echo "[WARN] 디렉토리 없음: $TOP_DIR (스킵)"
    continue
  fi

  # TOP_DIR 아래에 있는 “폴더들”만 순회
  for child in "$TOP_DIR"/*; do
    # child가 디렉토리가 아닐 경우 건너뜀
    [ -d "$child" ] || continue

    # AMASS_ROOT를 기준으로 한 상대경로를 뽑아내자
    # (compute_mean.py --subdir_dir 인자로 이 상대경로를 넘겨줄 예정)
    sublevel_rel="${sub}/$(basename "$child")"

    echo "Submitting job for sub-subdir: ${sublevel_rel}"

    sbatch \
      # --qos=cpu_qos \
      # --partition=dell_cpu \
      --qos=big_qos \
      --partition=big_suma_rtx3090
      --gres=gpu:1 \
      --job-name="${sub}_$(basename "$child")" \
      --output="/scratch2/smsm0307/datasets/AMASS_log_canon_gpu/${sub}_$(basename "$child")_mean.log" \
      --wrap="python compute_mean.py --amass_root ${AMASS_ROOT} --subdir_dir ${sublevel_rel}"
  done
done


# for sub in "${subdirs[@]}"; do
#   echo "Submitting job for subdir: ${sub}"
  
#   sbatch \
#     --qos=cpu_qos \
#     --partition=dell_cpu \
#     --job-name="${sub}" \
#     --output="${sub}_log.out" \
#     --wrap="python compute_mean.py --amass_root ${AMASS_ROOT} --subdir_dir ${sub}"
# done


# ACCAD, BioMotionLab_NTroje, CNRS, DanceDB, Eyes_Japan_Dataset, HUMAN4D, KIT, MPI_Limits, 
# SFU, SSM_synced, TotalCapture, BMLmovi, CMU, DFaust_67, EKUT, GRAB, HumanEva, MPI_HDM05, 
# MPI_mosh, SOMA, TCD_handMocap, Transitions_mocap

# sbatch \
#   --qos=cpu_qos \
#   --partition=dell_cpu \
#   --job-name="SOMA" \
#   --output="SOMA_log.out" \
#   --wrap="python compute_mean.py --subdir_dir SOMA"