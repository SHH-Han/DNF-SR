# DINOv3 ConvNeXt weights

The **training** stage uses a frozen DINOv3 ConvNeXt-Large backbone for the
perceptual (DISTS) loss and the discriminator. Its pretrained weights are **not**
bundled in this repo (~800 MB) and must be downloaded from Meta.

Download `dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth` from the official
DINOv3 release and place it in this directory:

```
dinov3_gan/dinov3_weights/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth
```

Source: https://github.com/facebookresearch/dinov3 (see the DINOv3 License Agreement).

Notes:
- Only the `large` variant is needed for the default configs
  (`dinov3_convnext_size: large`).
- These weights are only required for **training**. Inference (`infer/infer_dual.py`)
  does not need them.
