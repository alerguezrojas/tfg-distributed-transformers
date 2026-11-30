# Estado de VERODE

**Diagnóstico: EN_MARCHA** — actualizado el 30/11/2026 a las 02:26 (hora de Canarias).

Se actualiza cada 20 minutos. Si esta hora tiene más de una hora, el vigilante o el
nodo de login de VERODE han caído. Diagnósticos: EN_MARCHA, EN_MARCHA_CON_FALLOS (algún
run falló y la cola siguió), BLOQUEO (hay trabajo pero nada escribe desde hace
120 min), PARADO (no hay trabajo y la cola no ha terminado), TERMINADO.

## Trabajos en Slurm
```
13312 v100diag RUNNING 3:51:20 verode21
```
## queue_1536_29112026.out
```
=== convnext36_1536_s42 (configs/train_panda_36.yaml, semilla 42, --set data.image_size=1536 --set model.img_size=1536 --set training.batch_size=8 --set training.grad_accum_steps=2) 29/11 11:42
convnext36_1536_s42 tta1:   QWK (cuadrático)  : 0.8507
convnext36_1536_s42 tta8:   QWK (cuadrático)  : 0.8536
=== effb0_36_1536_s42 (configs/train_panda_36.yaml, semilla 42, --set data.image_size=1536 --set model.img_size=1536 --set training.batch_size=8 --set training.grad_accum_steps=2) 29/11 14:55
effb0_36_1536_s42 tta1:   QWK (cuadrático)  : 0.8171
effb0_36_1536_s42 tta8:   QWK (cuadrático)  : 0.8314
=== swinv2_36_1536_s42 (configs/train_panda_36.yaml, semilla 42, --set data.image_size=1536 --set model.img_size=1536 --set training.batch_size=8 --set training.grad_accum_steps=2 --set training.grad_checkpointing=true) 29/11 16:43
swinv2_36_1536_s42 tta1:   QWK (cuadrático)  : 0.8420
swinv2_36_1536_s42 tta8:   QWK (cuadrático)  : 0.8489
=== fin 29/11 22:34
```
## Último entrenamiento
`/home/bejeque/alu0101317038/tfg-distributed-transformers/logs/verode/panda/single/swinv2_tiny_window8_256/epoch_metrics_29112026_164316.csv` (modificado: 29/11 21:56)
```
época, s/época, QWK val
13, 1207.45, 0.857468
14, 1210.68, 0.85506
15, 1209.34, 0.862433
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
