// Answers of /api/models for the tests: the real ones of three networks (English), cut down.
import type { ModelCatalog, ModelView } from "../lib/api";

export const catalog = (): ModelCatalog => ({
  "models": [
    {
      "id": "vit_base_patch16_224",
      "family": "vit",
      "family_label": "ViT",
      "headline": "The reference ViT, the one most of this project was measured with",
      "year": 2020,
      "img_size": 224,
      "params_m": 85.798656,
      "gflops": 17.5631,
      "saved_gb": 0.1182,
      "stages": [
        {
          "key": "stem",
          "name": "Input",
          "mixing": "",
          "blocks": 0,
          "grid": 14,
          "channels": 768,
          "params_m": 0.590592,
          "gflops": 0.11561
        },
        {
          "key": "blocks",
          "name": "Blocks",
          "mixing": "Attention among all the positions, 12 heads",
          "blocks": 12,
          "grid": 14,
          "channels": 768,
          "params_m": 85.054464,
          "gflops": 17.44745
        }
      ],
      "full_view": 1,
      "n_runs": 48
    },
    {
      "id": "matvit_small_patch16_224",
      "family": "vit",
      "family_label": "ViT",
      "headline": "An elastic ViT: one training gives a network that can run at four widths",
      "year": 2023,
      "img_size": 224,
      "params_m": 21.665664,
      "gflops": 4.5985,
      "saved_gb": 0.0591,
      "stages": [
        {
          "key": "stem",
          "name": "Input",
          "mixing": "",
          "blocks": 0,
          "grid": 14,
          "channels": 384,
          "params_m": 0.295296,
          "gflops": 0.0578
        },
        {
          "key": "blocks",
          "name": "Blocks",
          "mixing": "Attention among all the positions, 6 heads",
          "blocks": 12,
          "grid": 14,
          "channels": 384,
          "params_m": 21.293568,
          "gflops": 4.5407
        }
      ],
      "full_view": 1,
      "n_runs": 0
    },
    {
      "id": "swin_tiny_patch4_window7_224",
      "family": "swin",
      "family_label": "Swin",
      "headline": "The smallest Swin, similar in size to a ResNet-50",
      "year": 2021,
      "img_size": 224,
      "params_m": 27.519354,
      "gflops": 4.4898,
      "saved_gb": 0.1072,
      "stages": [
        {
          "key": "stem",
          "name": "Input",
          "mixing": "",
          "blocks": 0,
          "grid": 56,
          "channels": 96,
          "params_m": 0.004896,
          "gflops": 0.01445
        },
        {
          "key": "stage1",
          "name": "Stage 1",
          "mixing": "Attention inside 7×7 windows, 3 heads",
          "blocks": 2,
          "grid": 56,
          "channels": 96,
          "params_m": 0.224694,
          "gflops": 0.75264
        },
        {
          "key": "stage2",
          "name": "Stage 2",
          "mixing": "Attention inside 7×7 windows, 6 heads",
          "blocks": 2,
          "grid": 28,
          "channels": 192,
          "params_m": 0.966252,
          "gflops": 0.78094
        },
        {
          "key": "stage3",
          "name": "Stage 3",
          "mixing": "Attention inside 7×7 windows, 12 heads",
          "blocks": 6,
          "grid": 14,
          "channels": 384,
          "params_m": 10.9554,
          "gflops": 2.18296
        },
        {
          "key": "stage4",
          "name": "Stage 4",
          "mixing": "Attention inside 7×7 windows, 24 heads",
          "blocks": 2,
          "grid": 7,
          "channels": 768,
          "params_m": 15.366576,
          "gflops": 0.75881
        }
      ],
      "full_view": 6,
      "n_runs": 24
    }
  ],
  "families": [
    {
      "key": "vit",
      "label": "ViT",
      "idea": "The image is cut into patches and each patch becomes a token. In every block, each token compares itself with all the others and takes in a mix of them (self-attention). The grid never shrinks: the last block works at the same resolution as the first."
    },
    {
      "key": "swin",
      "label": "Swin",
      "idea": "Attention stays inside small windows, and every other block shifts the windows so that neighbours end up talking. Between stages the grid is halved and the channels double, like in a convolutional network."
    }
  ],
  "other_runs": 0,
  "unnamed_runs": 24
});

export const swinView = (): ModelView => ({
  "id": "swin_tiny_patch4_window7_224",
  "family": "swin",
  "family_label": "Swin",
  "headline": "The smallest Swin, similar in size to a ResNet-50",
  "year": 2021,
  "img_size": 224,
  "params_m": 27.519354,
  "gflops": 4.4898,
  "saved_gb": 0.1072,
  "stages": [
    {
      "key": "stem",
      "name": "Input",
      "mixing": "",
      "blocks": 0,
      "grid": 56,
      "channels": 96,
      "params_m": 0.004896,
      "gflops": 0.01445
    },
    {
      "key": "stage1",
      "name": "Stage 1",
      "mixing": "Attention inside 7×7 windows, 3 heads",
      "blocks": 2,
      "grid": 56,
      "channels": 96,
      "params_m": 0.224694,
      "gflops": 0.75264
    },
    {
      "key": "stage2",
      "name": "Stage 2",
      "mixing": "Attention inside 7×7 windows, 6 heads",
      "blocks": 2,
      "grid": 28,
      "channels": 192,
      "params_m": 0.966252,
      "gflops": 0.78094
    },
    {
      "key": "stage3",
      "name": "Stage 3",
      "mixing": "Attention inside 7×7 windows, 12 heads",
      "blocks": 6,
      "grid": 14,
      "channels": 384,
      "params_m": 10.9554,
      "gflops": 2.18296
    },
    {
      "key": "stage4",
      "name": "Stage 4",
      "mixing": "Attention inside 7×7 windows, 24 heads",
      "blocks": 2,
      "grid": 7,
      "channels": 768,
      "params_m": 15.366576,
      "gflops": 0.75881
    }
  ],
  "full_view": 6,
  "n_runs": 24,
  "idea": "Attention stays inside small windows, and every other block shifts the windows so that neighbours end up talking. Between stages the grid is halved and the channels double, like in a convolutional network.",
  "seen": [
    [
      112,
      112,
      140,
      140
    ],
    [
      84,
      84,
      140,
      140
    ],
    [
      84,
      84,
      196,
      196
    ],
    [
      28,
      28,
      196,
      196
    ],
    [
      28,
      28,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ],
    [
      0,
      0,
      224,
      224
    ]
  ],
  "summary": "",
  "weights_note": "",
  "weights": [
    {
      "tag": "ms_in1k",
      "label": "ImageNet-1k",
      "default": true,
      "n_runs": 23
    },
    {
      "tag": "ms_in22k_ft_in1k",
      "label": "ImageNet-22k, then ImageNet-1k",
      "default": false,
      "n_runs": 1
    }
  ],
  "batch": 32,
  "costs": [
    {
      "gpu": "RTX 3060 Ti",
      "vram_gb": 8.0,
      "img_s": 355.8489783113584,
      "measured_img_s": 296.7,
      "memory_gb": 2.690804372,
      "fits": true,
      "max_batch": 64
    },
    {
      "gpu": "Tesla T4",
      "vram_gb": 16.0,
      "img_s": 182.28197477204344,
      "measured_img_s": 162.4,
      "memory_gb": 2.690804372,
      "fits": true,
      "max_batch": 128
    },
    {
      "gpu": "Tesla V100",
      "vram_gb": 32.0,
      "img_s": 391.2159353379774,
      "measured_img_s": 395.4,
      "memory_gb": 2.690804372,
      "fits": true,
      "max_batch": 256
    }
  ],
  "measured": [
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 224,
      "batch": 8,
      "img_s": 188.8
    },
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 224,
      "batch": 16,
      "img_s": 250.1
    },
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 224,
      "batch": 32,
      "img_s": 296.7
    },
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 224,
      "batch": 64,
      "img_s": 320.3
    },
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 384,
      "batch": 16,
      "img_s": 96.8
    },
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 512,
      "batch": 8,
      "img_s": 53.0
    },
    {
      "gpu": "RTX 3060 Ti",
      "img_size": 512,
      "batch": 16,
      "img_s": 57.1
    },
    {
      "gpu": "Tesla T4",
      "img_size": 224,
      "batch": 8,
      "img_s": 127.0
    },
    {
      "gpu": "Tesla T4",
      "img_size": 224,
      "batch": 16,
      "img_s": 148.8
    },
    {
      "gpu": "Tesla T4",
      "img_size": 224,
      "batch": 32,
      "img_s": 162.4
    },
    {
      "gpu": "Tesla T4",
      "img_size": 224,
      "batch": 64,
      "img_s": 165.2
    },
    {
      "gpu": "Tesla T4",
      "img_size": 512,
      "batch": 16,
      "img_s": 28.9
    },
    {
      "gpu": "Tesla V100",
      "img_size": 224,
      "batch": 8,
      "img_s": 149.0
    },
    {
      "gpu": "Tesla V100",
      "img_size": 224,
      "batch": 16,
      "img_s": 262.2
    },
    {
      "gpu": "Tesla V100",
      "img_size": 224,
      "batch": 32,
      "img_s": 395.4
    },
    {
      "gpu": "Tesla V100",
      "img_size": 224,
      "batch": 64,
      "img_s": 440.2
    },
    {
      "gpu": "Tesla V100",
      "img_size": 512,
      "batch": 16,
      "img_s": 78.9
    }
  ],
  "speeds": [
    {
      "key": "RTX 3060 Ti",
      "metric_name": "",
      "points": [
        {
          "id": "swin_tiny_patch4_window7_224",
          "value": 57.1,
          "run_id": null
        },
        {
          "id": "vit_base_patch16_224",
          "value": 33.9,
          "run_id": null
        }
      ]
    },
    {
      "key": "Tesla T4",
      "metric_name": "",
      "points": [
        {
          "id": "swin_tiny_patch4_window7_224",
          "value": 28.9,
          "run_id": null
        },
        {
          "id": "vit_base_patch16_224",
          "value": 18.6,
          "run_id": null
        }
      ]
    },
    {
      "key": "Tesla V100",
      "metric_name": "",
      "points": [
        {
          "id": "swin_tiny_patch4_window7_224",
          "value": 78.9,
          "run_id": null
        },
        {
          "id": "vit_base_patch16_224",
          "value": 51.2,
          "run_id": null
        }
      ]
    }
  ],
  "results": [
    {
      "key": "panda",
      "metric_name": "QWK",
      "points": [
        {
          "id": "vit_base_patch16_224",
          "value": 0.8505166995768065,
          "run_id": "28112026_080600"
        },
        {
          "id": "swin_tiny_patch4_window7_224",
          "value": 0.8504121266084812,
          "run_id": "27112026_084214"
        }
      ],
      "run_id": "27112026_084214",
      "title": "swin_tiny_patch4_window7_224, AMP, seed 44, 1024 px (27 Nov 08:42)",
      "best_val": 0.8504121266084812,
      "test": null,
      "rank": 4,
      "n_runs": 23
    },
    {
      "key": "medmnist_derma",
      "metric_name": "AUC",
      "points": [
        {
          "id": "vit_base_patch16_224",
          "value": 0.9459052748459823,
          "run_id": "08122026_215626"
        },
        {
          "id": "swin_tiny_patch4_window7_224",
          "value": 0.9399659727112282,
          "run_id": "12122026_101847"
        }
      ],
      "run_id": "12122026_101847",
      "title": "swin_tiny_patch4_window7_224, AMP (12 Dec 10:18)",
      "best_val": 0.9399659727112282,
      "test": null,
      "rank": 4,
      "n_runs": 1
    }
  ],
  "facts": [
    {
      "key": "name",
      "label": "Name in the configuration",
      "value": "swin_tiny_patch4_window7_224"
    },
    {
      "key": "input",
      "label": "Input of these figures",
      "value": "224 × 224 px, 3 channels"
    },
    {
      "key": "patch",
      "label": "Patch",
      "value": "4 × 4 px"
    },
    {
      "key": "grid",
      "label": "First grid",
      "value": "56 × 56 = 3,136 positions"
    },
    {
      "key": "features",
      "label": "Features for the classifier",
      "value": "768"
    },
    {
      "key": "license",
      "label": "License of the weights",
      "value": "MIT"
    }
  ],
  "papers": [
    {
      "title": "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows",
      "authors": "Liu et al.",
      "year": 2021,
      "url": "https://arxiv.org/abs/2103.14030"
    }
  ],
  "doc_url": null
});
