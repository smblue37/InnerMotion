import numpy as np

original_data = np.load('/scratch2/smsm0307/AMASS_30fps/global_stats.npz', allow_pickle=True)
temp_data = np.load('/scratch2/smsm0307/amass_temp/global_stats_for_check.npz', allow_pickle=True)

print("Original Data Keys:", original_data.files)
print("Temp Data Keys:", temp_data.files)

all_keys = original_data.files  # 같으니 하나만 써도 됨

for key in all_keys:
    orig_array = original_data[key]
    temp_array = temp_data[key]
    
    if orig_array.shape != temp_array.shape:
        print(f"Key '{key}': shape mismatch {orig_array.shape} vs {temp_array.shape}")
        continue
    
    if np.issubdtype(orig_array.dtype, np.floating):
        # 실수형이면 근사 비교 (소수점 오차 허용)
        if np.allclose(orig_array, temp_array, atol=1e-8):
            print(f"Key '{key}': arrays are approximately equal.")
        else:
            print(f"Key '{key}': arrays differ (approximate comparison failed).")
    else:
        # 정수나 기타 타입이면 정확 비교
        if np.array_equal(orig_array, temp_array):
            print(f"Key '{key}': arrays are exactly equal.")
        else:
            print(f"Key '{key}': arrays differ.")

print(original_data['global_mean'][:10])
print(temp_data['global_mean'][:10])