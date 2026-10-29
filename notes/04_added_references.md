# references added after the proposal's study

Read for the extension (variant E, LOL-v2, reference methods). PDFs in `../papers/<key>/` where the
paper is open access.

## zero-dce (guo et al. 2020), `papers/guo2020_zero_dce/`

C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, R. Cong. "Zero-Reference Deep Curve Estimation
for Low-Light Image Enhancement". CVPR 2020. doi:10.1109/CVPR42600.2020.00185. arXiv 2001.06826.

- DCE-Net: 7 conv layers, 32 channels, 3 x 3, ReLU, symmetric skip concatenations (3+4, 2+5, 1+6),
  tanh output of 24 maps = 8 iterations x 3 channels of a pixel-wise curve parameter.
- curve per iteration: `LE(x) = x + a x (1 - x)`; the released code writes it as
  `x + r (x^2 - x)`, i.e. `a = -r`.
- trained without reference images, on "360 multi-exposure sequences from the Part1 of SICE"
  (2,422 training images); not on LOL. So it can be compared on every LOL image.
- weights: `Zero-DCE_code/snapshots/Epoch99.pth` in github.com/Li-Chongyi/Zero-DCE (CC BY-NC 4.0,
  research use). Our port: `src/lowlight/zero_dce.py`; `tools/download_zero_dce.sh` checks the hash.

## llie survey (li et al. 2022), `papers/li2022_llie_survey/`

C. Li, C. Guo, L. Han, J. Jiang, M.-M. Cheng, J. Gu, C. C. Loy. "Low-Light Image and Video
Enhancement Using Deep Learning: A Survey". IEEE TPAMI 44(12), 2022. doi:10.1109/TPAMI.2021.3126387.

- table 5, "LOL-test" (the 15 eval15 pairs): input PSNR 7.773, SSIM 0.181, LPIPS 0.560; Zero-DCE
  PSNR 14.861, SSIM 0.589, LPIPS 0.335; Retinex-Net 16.774 / 0.462 / 0.474.
- our implementations give input 7.773 / 0.195 / 0.560 and Zero-DCE 14.861 / 0.559 / 0.335: PSNR and
  LPIPS agree to three decimals, SSIM does not (a different SSIM convention; ours is the Gaussian
  11 x 11 window per RGB channel, as in Wang et al. 2004 and skimage).

## lol-v2 (yang et al. 2021)

W. Yang, W. Wang, H. Huang, S. Wang, J. Liu. "Sparse Gradient Regularized Deep Retinex Network for
Robust Low-Light Image Enhancement". IEEE TIP 30, 2021. doi:10.1109/TIP.2021.3050850.

- real captured: 689 train / 100 test pairs (400 x 600); synthetic: 900 / 100 (384 x 384).
- our check: 91 of the 100 real test pairs have a reference identical (every pixel) to a LOL-v1
  reference; 40 of those are the same pair, 51 a different exposure of the scene, 9 scenes are new.
  The 9 test pairs whose scene is in our tune split are excluded (`lowlight.data`).
- we read only the two test folders from the archive linked by Retinexformer (below) with HTTP range
  requests (`tools/download_lolv2_test.py`).

## retinexformer (cai et al. 2023), `papers/cai2023_retinexformer/`

Y. Cai, H. Bian, J. Lin, H. Wang, R. Timofte, Y. Zhang. "Retinexformer: One-stage Retinex-based
Transformer for Low-light Image Enhancement". ICCV 2023. doi:10.1109/ICCV51070.2023.01149.

- used for the LOL-v2 download link and for context: trained deep models reach PSNR 20 to 25 and
  SSIM 0.8+ on LOL (their table 1, their SSIM convention). Its table has no Zero-DCE or LIME row.

## sice (cai, gu, zhang 2018)

J. Cai, S. Gu, L. Zhang. "Learning a Deep Single Image Contrast Enhancer from Multi-Exposure
Images". IEEE TIP 27(4), 2018. doi:10.1109/TIP.2018.2794218. Not downloaded (several GB).

- multi-exposure sequences with references; Zero-DCE's training data. A natural next test of the
  exposure analysis with real exposure changes instead of scaled 8-bit images.
