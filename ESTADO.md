# Estado de VERODE

**Diagnóstico: TERMINADO** — actualizado el 30/11/2026 a las 03:07 (hora de Canarias).

Se actualiza cada 20 minutos. Si esta hora tiene más de una hora, el vigilante o el
nodo de login de VERODE han caído. Diagnósticos: EN_MARCHA, EN_MARCHA_CON_FALLOS (algún
run falló y la cola siguió), BLOQUEO (hay trabajo pero nada escribe desde hace
120 min), PARADO (no hay trabajo y la cola no ha terminado), TERMINADO.

## Trabajos en Slurm
```
ninguno
```
## queue_diag_30112026.out
```
=== vitb_512_diag (vit_base_patch16_224.augreg2_in21k_ft_in1k) 29/11 22:35
=== swint_512_diag (swin_tiny_patch4_window7_224) 30/11 00:01
=== swinv2t_512_diag (swinv2_tiny_window8_256) 30/11 00:43
=== convnextt_512_diag (convnext_tiny.fb_in22k) 30/11 01:28
=== resnet50_512_diag (resnet50) 30/11 02:00
=== effb0_512_diag (efficientnet_b0) 30/11 02:39
=== fin 30/11 02:57
```
## Último entrenamiento
`epoch_metrics_30112026_023926.csv` (modificado: 30/11 02:56)
```
época, s/época, QWK val
13, 55.04, 0.778902
14, 54.91, 0.782068
15, 54.63, 0.782909
```
## QWK de test por run (eval normal y TTA x8)
```
convnext36_1536_s42 eval_test.out          0.8507
convnext36_1536_s42 eval_test_tta8.out     0.8536
effb0_36_1536_s42  eval_test.out          0.8171
effb0_36_1536_s42  eval_test_tta8.out     0.8314
swin16_s42         eval_test.out          0.8206
swin16_s42         eval_test_tta8.out     0.8314
swin36_1024_s42    eval_test.out          0.8444
swin36_1024_s42    eval_test_tta8.out     0.8518
swin36_1024_s43    eval_test.out          0.8244
swin36_1024_s43    eval_test_tta8.out     0.8384
swin36_1024_s44    eval_test.out          0.8411
swin36_1024_s44    eval_test_tta8.out     0.8451
swin36_s42         eval_test.out          0.8485
swin36_s42         eval_test_tta8.out     0.8519
swin36_s43         eval_test.out          0.8288
swin36_s43         eval_test_tta8.out     0.8393
swin36_s44         eval_test.out          0.7998
swin36_s44         eval_test_tta8.out     0.8082
swin64_s42         eval_test.out          0.8293
swin64_s42         eval_test_tta8.out     0.8383
swin64_s43         eval_test.out          0.8262
swin64_s43         eval_test_tta8.out     0.8269
swin64_s44         eval_test.out          0.8142
swin64_s44         eval_test_tta8.out     0.8172
swinv2_36_1024_s42 eval_test.out          0.8466
swinv2_36_1024_s42 eval_test_tta8.out     0.8546
swinv2_36_1536_s42 eval_test.out          0.8420
swinv2_36_1536_s42 eval_test_tta8.out     0.8489
swinv2_36_s42      eval_test.out          0.8475
swinv2_36_s42      eval_test_tta8.out     0.8491
swinv2_36_s43      eval_test.out          0.8515
swinv2_36_s43      eval_test_tta8.out     0.8555
swinv2_36_s44      eval_test.out          0.8331
swinv2_36_s44      eval_test_tta8.out     0.8436
vitb36_1024_s42    eval_test.out          0.8487
vitb36_1024_s42    eval_test_tta8.out     0.8643
vitb36_1024_s43    eval_test.out          0.8439
vitb36_1024_s43    eval_test_tta8.out     0.8582
vitb36_1024_s44    eval_test.out          0.8411
vitb36_1024_s44    eval_test_tta8.out     0.8483
vitb36_s42         eval_test.out          0.8409
vitb36_s42         eval_test_tta8.out     0.8508
vitb36_s43         eval_test.out          0.8506
vitb36_s43         eval_test_tta8.out     0.8545
vitb36_s44         eval_test.out          0.8594
vitb36_s44         eval_test_tta8.out     0.8506
```
