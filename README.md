# FideDiff: Efficient Diffusion Model for High-Fidelity Image Motion Deblurring

[Xiaoyang Liu](https://xyliu339.github.io/), [Zhengyan Zhou](https://github.com/zillal1), [Zihang Xu](https://github.com/faithxuz), [Jiezhang Cao](https://www.jiezhangcao.com/), [Zheng Chen](https://zhengchen1999.github.io/) and [Yulun Zhang](http://yulunzhang.com/), "FideDiff: Efficient Diffusion Model for High-Fidelity Image Motion Deblurring", ICLR, 2026.

[![releases](https://img.shields.io/github/downloads/xyLiu339/FideDiff/total)](https://github.com/xyLiu339/FideDiff/releases) 
[![visitors](https://visitor-badge.laobi.icu/badge?page_id=xyLiu339.FideDiff)](https://github.com/xyLiu339/FideDiff) 
[![GitHub Stars](https://img.shields.io/github/stars/xyLiu339/FideDiff)](https://github.com/xyLiu339/FideDiff) 

[[arXiv](https://arxiv.org/abs/2510.01641)] [[supplementary material](https://github.com/xyLiu339/FideDiff/releases)] [[visual results](https://drive.google.com/drive/folders/1g4MTOcWcD3O4TG8Ro_5tqFlc2Vv0fHZ_?usp=sharing)] [[pretrained weights](https://drive.google.com/drive/folders/1u5a73TuOCn6qfSFR64zT-QRAKjIDMuOp?usp=sharing)]


## 🔥🔥🔥 News

- 📦 **2026-11-30:** We have released the [pretrained weights](https://drive.google.com/drive/folders/1u5a73TuOCn6qfSFR64zT-QRAKjIDMuOp?usp=sharing) and evaluation code to reproduce the [numerical results](https://drive.google.com/drive/folders/1g4MTOcWcD3O4TG8Ro_5tqFlc2Vv0fHZ_?usp=sharing) in our paper.
- 📂 **2026-06-02:** We have released the [visual results](https://drive.google.com/drive/folders/1g4MTOcWcD3O4TG8Ro_5tqFlc2Vv0fHZ_?usp=sharing) on GoPro, HIDE, RealBlur_J, and RealBlur_R.
- 🔥 **2026-01-26:** FideDiff is accepted to ICLR 2026.
- 🎉 **2025-10-03:** This repository is created.


---

> **Abstract:** Recent advancements in image motion deblurring, driven by CNNs and transformers, have made significant progress. Large-scale pre-trained diffusion models, which are rich in true-world modeling, have shown great promise for high-quality image restoration tasks such as deblurring, demonstrating stronger generative capabilities than CNN and transformer-based methods. However, challenges such as unbearable inference time and compromised fidelity still limit the full potential of the diffusion models. To address this, we introduce FideDiff, a novel single-step diffusion model designed for high-fidelity deblurring. We reformulate motion deblurring as a diffusion-like process where each timestep represents a progressively blurred image, and we train a consistency model that aligns all timesteps to the same clean image. By reconstructing training data with matched blur trajectories, the model learns temporal consistency, enabling accurate one-step deblurring. We further enhance model performance by integrating Kernel ControlNet for blur kernel estimation and introducing adaptive timestep prediction. Our model achieves superior performance on full-reference metrics, surpassing previous diffusion-based methods and matching the performance of other state-of-the-art models. FideDiff offers a new direction for applying pre-trained diffusion models to high-fidelity image restoration tasks, establishing a robust baseline for further advancing diffusion models in real-world industrial applications.

<div align=center>
    <img src="assets/cmp1.jpg" alt="cmp1" style="width: 100%;">
</div>

---
## Testing

Place the pretrained weights in `pretrained/`. [Download weights](https://drive.google.com/drive/folders/1u5a73TuOCn6qfSFR64zT-QRAKjIDMuOp?usp=sharing)

Adjust the paths in the two scripts and run them from the repository root.

```bash
bash infer_add_controlnet.sh
bash iqa.sh
```

Use the scripts in `psnr_ssim/` for the paper's PSNR and SSIM. They follow the evaluation protocol of prior work. The PSNR and SSIM printed by `iqa.sh` use a different protocol and are excluded from the paper's results.

❗❗ Reference evaluation logs are available in [`reproduction_ref/`](reproduction_ref/) for comparison with your own results.

## 💡 Methodology

In this work, we build a strong foundation model and augment it with a Kernel ControlNet for detail restoration, and reformulate the forward/backward processes. A consistency-training strategy based on matched blur trajectories further enables one-step sampling, as illustrated below:
<div align=center>
    <img src="assets/ddpm.jpg" alt="ddpm" style="width: 50%;">
</div>
The whole pipeline:
<div align=center>
    <img src="assets/pipeline.jpg" alt="pipeline" style="width: 90%;">
</div>

## 📂 Results

We release the visual and numerical results of FideDiff on [Google Drive](https://drive.google.com/drive/folders/1g4MTOcWcD3O4TG8Ro_5tqFlc2Vv0fHZ_?usp=sharing). These results are fully consistent with the quantitative results reported in our paper. You are welcome to re-evaluate the restored images according to your own needs and IQA calculation protocols, and we also encourage comparisons with our method.


## <a name="results"></a>🔎 Results

<details open>
<summary>Quantitative Results on Full-Reference Metrics. </summary>

<p align=left>
  <img src="assets/results.jpg" alt="pipeline" style="width: 100%;">
</p>
</details>


<details open>
<summary>Visual Results on GoPro and RealBlur. For more visualizations, please refer to <a href="https://github.com/xyLiu339/FideDiff/releases">supplementary material</a>. </summary>


<div align=center>
    <img src="assets/visual.jpg" alt="grid" style="width: 100%;">
</div>
</details>



## <a name="citation"></a>📎 Citation

```
@inproceedings{ICLR2026_FideDiff,
        title = {FideDiff: Efficient Diffusion Model for High-Fidelity Image Motion Deblurring},
        author = {Liu, Xiaoyang and Zhou, Zhengyan and Xu, Zihang and Cao, Jiezhang and Chen, Zheng and Zhang, Yulun},
        booktitle = {ICLR},
        year = {2026}
}


@article{liu2025fidediffefficientdiffusionmodel,
        title={FideDiff: Efficient Diffusion Model for High-Fidelity Image Motion Deblurring}, 
        author={Liu, Xiaoyang and Zhou, Zhengyan and Xu, Zihang and Cao, Jiezhang and Chen, Zheng and Zhang, Yulun},
        journal={arXiv preprint arXiv:2510.01641},
        year={2025}
}
```


## 🔗 Contents

- [ ] Datasets
- [x] Models
- [ ] Training
- [x] [Testing](#testing)
- [x] [Citation](#citation)
