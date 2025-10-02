import os
import numpy as np

# 설정: AMASS_STATS 최상위 디렉토리 경로와 저장할 global stats 파일 경로
stats_root = "/scratch2/smsm0307/AMASS_STATS_250805"
# global_stats_save_path = os.path.join(stats_root, "global_stats.npz")
global_stats_save_path = os.path.join('/scratch2/smsm0307/amass_temp_250805', 'global_stats.npz')

# 전역 변수 초기화
global_sum = None
global_sum_square = None
global_num = None

# AMASS_STATS 하위의 모든 .npz 파일을 순회하며 aggregation 수행
for root, _, files in os.walk(stats_root):
    for fname in files:
        if not fname.endswith(".npz"):
            continue
        
        file_path = os.path.join(root, fname)
        print(f"Processing file: {file_path}")
        data = np.load(file_path)
        print(f"Loaded data from {file_path}: {data.files}")
        
        # 개별 파일에서 sum, sum_square, num 읽기
        local_sum = data.get("sum_all")
        local_sum_square = data.get("sum_of_squares")
        local_num = data.get("count")
        
        # 첫 번째 파일이면 그대로 할당, 이후 파일부터 누적
        if global_sum is None:
            global_sum = local_sum.astype(np.float64)  # 안전한 누적을 위해 float64로 변환
            global_sum_square = local_sum_square.astype(np.float64)
            global_num = local_num.astype(np.float64)
        else:
            global_sum += local_sum
            global_sum_square += local_sum_square
            global_num += local_num

# 파일이 하나도 발견되지 않은 경우 경고 메시지 출력
if global_sum is None:
    print("경고: stats_root에서 .npz 파일을 찾지 못했습니다. 경로를 확인해주세요.")
else:
    # 계산된 전역 통계 정보로부터 mean, var, std 계산
    global_mean = global_sum / global_num
    global_var = (global_sum_square / global_num) - (global_mean ** 2)

    # 수치 오차로 음수가 될 수 있는 분산 값을 방지
    global_var = np.maximum(global_var, 0.0)
    global_std = np.sqrt(global_var)

    # 모든 정보를 하나의 npz로 저장
    np.savez(
        global_stats_save_path,
        global_sum=global_sum,
        global_sum_square=global_sum_square,
        global_num=global_num,
        global_mean=global_mean,
        global_var=global_var,
        global_std=global_std
    )

    print(f"Global stats가 {global_stats_save_path}에 저장되었습니다.")
