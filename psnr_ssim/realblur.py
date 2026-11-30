
import argparse
import os
import numpy as np
from glob import glob
from natsort import natsorted
from skimage import io
import cv2
from skimage.metrics import structural_similarity
from tqdm import tqdm
import concurrent.futures

def image_align(deblurred, gt):
  # this function is based on kohler evaluation code
  z = deblurred
  c = np.ones_like(z)
  x = gt

  zs = (np.sum(x * z) / np.sum(z * z)) * z # simple intensity matching

  warp_mode = cv2.MOTION_HOMOGRAPHY
  warp_matrix = np.eye(3, 3, dtype=np.float32)

  # Specify the number of iterations.
  number_of_iterations = 100

  termination_eps = 0

  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
              number_of_iterations, termination_eps)

  # Run the ECC algorithm. The results are stored in warp_matrix.
  (cc, warp_matrix) = cv2.findTransformECC(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.cvtColor(zs, cv2.COLOR_RGB2GRAY), warp_matrix, warp_mode, criteria, inputMask=None, gaussFiltSize=5)

  target_shape = x.shape
  shift = warp_matrix

  zr = cv2.warpPerspective(
    zs,
    warp_matrix,
    (target_shape[1], target_shape[0]),
    flags=cv2.INTER_CUBIC+ cv2.WARP_INVERSE_MAP,
    borderMode=cv2.BORDER_REFLECT)

  cr = cv2.warpPerspective(
    np.ones_like(zs, dtype='float32'),
    warp_matrix,
    (target_shape[1], target_shape[0]),
    flags=cv2.INTER_NEAREST+ cv2.WARP_INVERSE_MAP,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=0)

  zr = zr * cr
  xr = x * cr

  return zr, xr, cr, shift

def compute_psnr(image_true, image_test, image_mask, data_range=None):
  # this function is based on skimage.metrics.peak_signal_noise_ratio
  err = np.sum((image_true - image_test) ** 2, dtype=np.float64) / np.sum(image_mask)
  return 10 * np.log10((data_range ** 2) / err)


def compute_ssim(tar_img, prd_img, cr1):
    ssim_pre, ssim_map = structural_similarity(tar_img, prd_img, multichannel=True, gaussian_weights=True, use_sample_covariance=False, data_range = 1.0, full=True)
    ssim_map = ssim_map * cr1
    r = int(3.5 * 1.5 + 0.5)  # radius as in ndimage
    win_size = 2 * r + 1
    pad = (win_size - 1) // 2
    ssim = ssim_map[pad:-pad,pad:-pad,:]
    crop_cr1 = cr1[pad:-pad,pad:-pad,:]
    ssim = ssim.sum(axis=0).sum(axis=0)/crop_cr1.sum(axis=0).sum(axis=0)
    ssim = np.mean(ssim)
    return ssim

def proc(filename):
    tar,prd = filename
    tar_img = io.imread(tar)
    prd_img = io.imread(prd)
    
    tar_img = tar_img.astype(np.float32)/255.0
    prd_img = prd_img.astype(np.float32)/255.0
    try:
        prd_img, tar_img, cr1, shift = image_align(prd_img, tar_img)
    except:
        print('x: ' + prd.split('/')[-1])
        cr1 = np.ones_like(prd_img)
    # print(prd_img.shape, tar_img.shape, cr1.shape, cr1.max(), cr1.min())
    PSNR = compute_psnr(tar_img, prd_img, cr1, data_range=1)
    SSIM = compute_ssim(tar_img, prd_img, cr1)
    return (PSNR,SSIM)

def main():
    parser = argparse.ArgumentParser(description="Compute the paper's aligned PSNR and SSIM for RealBlur.")
    parser.add_argument("--pred-dir", required=True, help="Directory of restored images")
    parser.add_argument("--gt-dir", required=True, help="Directory of ground-truth images")
    args = parser.parse_args()

    predictions = natsorted(
        glob(os.path.join(args.pred_dir, "*.png")) + glob(os.path.join(args.pred_dir, "*.jpg"))
    )
    targets = natsorted(
        glob(os.path.join(args.gt_dir, "*.png")) + glob(os.path.join(args.gt_dir, "*.jpg"))
    )
    if not predictions or len(predictions) != len(targets):
        parser.error(
            f"Expected matching nonempty sets of images, got "
            f"{len(predictions)} restored and {len(targets)} ground-truth images."
        )

    workers = min(8, os.cpu_count() or 1, len(targets))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        scores = list(tqdm(executor.map(proc, zip(targets, predictions)), total=len(targets)))
    psnr, ssim = zip(*scores)
    print(f"PSNR (dB): {sum(psnr) / len(psnr):.6f}  SSIM: {sum(ssim) / len(ssim):.6f}")


if __name__ == "__main__":
    main()
