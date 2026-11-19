[basic]
type = axmodel
model_npu = dart_target_pose_npu.axmodel
model_vnpu = dart_target_pose_vnpu.axmodel

[extra]
model_type = yolo11
type = pose
input_type = rgb
labels = dart_target
input_cache = true
output_cache = true
input_cache_flush = true
output_cache_inval = true
mean = 0,0,0
scale = 0.00392156862745098,0.00392156862745098,0.00392156862745098
