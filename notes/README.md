# reading notes

Notes from reading the papers behind the proposal (`../dip_modified_proposal.pdf`). Every PDF is
in `../papers/<key>/`.

| file | what it covers |
|---|---|
| `01_sun2022_core_paper.md` | the paper we reproduce: pipeline, every equation, settings, results, the gaps and errors we found |
| `02_methods.md` | Retinex, RTV (in depth, it is the module we change), MSRCR, GIF/WGIF, HE, bilateral filter, bilateral gamma, ABC |
| `03_evaluation.md` | LOL, the exact SD/IE/AG conventions recovered from the paper's tables, PSNR, SSIM, LPIPS, NIQE, LOE, statistics |
| `04_added_references.md` | papers read for the extension: Zero-DCE, the LLIE survey (external metric check), LOL-v2, Retinexformer, SICE |

Reading order if short on time: `01` then the RTV section of `02`, then `03`.

## the ten things to remember
1. Sun et al. fuse two copies of the image: HE + WGIF (main) and RTV + MSRCR + HE + bilateral
   gamma + bilateral filter (compensation). ABC picks the two fusion weights by maximising
   `(SD + IE + AG)/3`.
2. RTV's lambda and sigma are never reported. The official RTV code defaults are lambda = 0.01,
   sigma = 3.
3. RTV only affects the compensation layer. The main layer is independent of it.
4. The paper's 10 table images are LOL training images our485 6, 26, 40, 44, 59, 80, 101, 106,
   112, 123. We matched them through the original-image SD, IE and AG.
5. The paper's SD is over pooled RGB values, IE is on the gray image, and AG divides by
   (H-1)(W-1). These are not the textbook definitions in its equations.
6. The "intensity correction" box in fig. 2 is never described, and the printed bilateral gamma
   exponent contradicts its stated purpose.
7. ABC searches only two weights in [0, 1]^2, so a dense grid is a cheap exact check on it.
8. SD, IE and AG reward contrast and noise. LOL has ground truth, so PSNR, SSIM and LPIPS are
   the fairer test. NIQE and LOE cover naturalness without a reference.
9. A per-pixel lambda keeps RTV's linear system sparse and symmetric positive definite, so the
   proposal's variants A and B cost about the same as the baseline. Variant C costs one solve
   per scale.
10. LOL eval15 has only 15 pairs. Statistical power needs more images, taken from our485 and kept
    disjoint from the images used for tuning.

## sources
- Sun et al. 2022: https://doi.org/10.3389/fbioe.2022.865820
- Xu et al. 2012 (RTV): https://www.cse.cuhk.edu.hk/~leojia/projects/texturesep/
- Wei et al. 2018 (LOL): https://arxiv.org/abs/1808.04560
- Li et al. 2015 (WGIF): https://doi.org/10.1109/TIP.2014.2371234, accepted version from
  https://oar.a-star.edu.sg/communities-collections/articles/12800
- Karaboga 2005 (ABC TR06): https://abc.erciyes.edu.tr/pub/tr06_2005.pdf
- Land and McCann 1971: https://doi.org/10.1364/JOSA.61.000001
- Jobson, Rahman, Woodell (NASA report): https://ntrs.nasa.gov/citations/20040110411
- Petro et al. 2014 (IPOL Multiscale Retinex): https://doi.org/10.5201/ipol.2014.107
- Wang et al. 2004 (SSIM): https://www.cns.nyu.edu/pub/eero/wang03-reprint.pdf
- Zhang et al. 2018 (LPIPS): https://arxiv.org/abs/1801.03924
- Mittal et al. 2013 (NIQE) and release: http://live.ece.utexas.edu/research/quality/niqe_release.zip
- Guo et al. 2017 (LIME): https://arxiv.org/abs/1605.05034
- dongb5 Retinex code (MSRCR defaults): https://github.com/dongb5/Retinex
- not downloadable (closed): Karaboga and Akay 2009, Jobson et al. 1997, Wang et al. 2013 (NPE,
  defines LOE), Wang et al. 2021 (bilateral gamma source).
