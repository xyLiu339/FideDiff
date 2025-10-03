# FideDiff: Efficient Diffusion Model for High-Fidelity Image Motion Deblurring

[Xiaoyang Liu](https://xyliu339.github.io/), [Zhengyan Zhou](https://github.com/zillal1), [Zihang Xu](https://github.com/faithxuz), [Jiezhang Cao](https://www.jiezhangcao.com/), [Zheng Chen](https://zhengchen1999.github.io/) and [Yulun Zhang](http://yulunzhang.com/), "FideDiff: Efficient Diffusion Model for High-Fidelity Image Motion Deblurring", arxiv, 2025.

[![releases](https://img.shields.io/github/downloads/xyLiu339/FideDiff/total)](https://github.com/xyLiu339/FideDiff/releases) 
[![visitors](https://visitor-badge.laobi.icu/badge?page_id=xyLiu339.FideDiff)](https://github.com/xyLiu339/FideDiff) 
[![GitHub Stars](https://img.shields.io/github/stars/xyLiu339/FideDiff)](https://github.com/xyLiu339/FideDiff) 

[[arXiv](https://arxiv.org/abs/2510.01641)] [[supplementary material](https://github.com/xyLiu339/FideDiff/releases)]

---

> **Abstract:** Recent advancements in image motion deblurring, driven by CNNs and transformers, have made significant progress. Large-scale pre-trained diffusion models, which are rich in true-world modeling, have shown great promise for high-quality image restoration tasks such as deblurring, demonstrating stronger generative capabilities than CNN and transformer-based methods. However, challenges such as unbearable inference time and compromised fidelity still limit the full potential of the diffusion models. To address this, we introduce FideDiff, a novel single-step diffusion model designed for high-fidelity deblurring. We reformulate motion deblurring as a diffusion-like process where each timestep represents a progressively blurred image, and we train a consistency model that aligns all timesteps to the same clean image. By reconstructing training data with matched blur trajectories, the model learns temporal consistency, enabling accurate one-step deblurring. We further enhance model performance by integrating Kernel ControlNet for blur kernel estimation and introducing adaptive timestep prediction. Our model achieves superior performance on full-reference metrics, surpassing previous diffusion-based methods and matching the performance of other state-of-the-art models. FideDiff offers a new direction for applying pre-trained diffusion models to high-fidelity image restoration tasks, establishing a robust baseline for further advancing diffusion models in real-world industrial applications.
---