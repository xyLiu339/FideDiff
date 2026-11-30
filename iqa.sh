export CUDA_VISIBLE_DEVICES=0

python test_metrics.py \
    --inp_imgs results/GoPro \
    --gt_imgs /data1/dataset/GoPro/test/target \
    --log results/GoPro/metrics/

python test_metrics.py \
    --inp_imgs results/HIDE \
    --gt_imgs /data1/dataset/HIDE_test/target \
    --log results/HIDE/metrics/

python test_metrics.py \
    --inp_imgs results/RealBlur_J \
    --gt_imgs /data1/dataset/RealBlur/test/RealBlur_J/target \
    --log results/RealBlur_J/metrics/

python test_metrics.py \
    --inp_imgs results/RealBlur_R \
    --gt_imgs /data1/dataset/RealBlur/test/RealBlur_R/target \
    --log results/RealBlur_R/metrics/
