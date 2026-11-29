# Estado de VERODE

**Diagnóstico: EN_MARCHA** — actualizado el 29/11/2026 a las 10:03 (hora de Canarias).

Se actualiza cada 20 minutos. Si esta hora tiene más de una hora, el vigilante o el
nodo de login de VERODE han caído. Diagnósticos: EN_MARCHA, EN_MARCHA_CON_FALLOS (algún
run falló y la cola siguió), BLOQUEO (hay trabajo pero nada escribe desde hace
120 min), PARADO (no hay trabajo y la cola no ha terminado), TERMINADO.

## Trabajos en Slurm
```
13308 v100q1024 RUNNING 15:24:29 verode21
```
## queue_1024_28112026.out
```
=== vitb36_1024_s43 (configs/train_panda_36.yaml, semilla 43, --set data.image_size=1024 --set model.img_size=1024) 28/11 18:38
vitb36_1024_s43 tta1:   QWK (cuadrático)  : 0.8439
vitb36_1024_s43 tta8:   QWK (cuadrático)  : 0.8582
=== vitb36_1024_s44 (configs/train_panda_36.yaml, semilla 44, --set data.image_size=1024 --set model.img_size=1024) 29/11 01:10
vitb36_1024_s44 tta1:   QWK (cuadrático)  : 0.8411
vitb36_1024_s44 tta8:   QWK (cuadrático)  : 0.8483
=== swinv2_36_1024_s42 (configs/train_panda_36.yaml, semilla 42, --set data.image_size=1024 --set model.img_size=1024) 29/11 07:47
swinv2_36_1024_s42 tta1:   QWK (cuadrático)  : 0.8466
```
## Último entrenamiento
`/home/bejeque/alu0101317038/tfg-distributed-transformers/logs/verode/panda/single/swinv2_tiny_window8_256/epoch_metrics_29112026_074745.csv` (modificado: 29/11 09:48)
```
época, s/época, QWK val
13, 435.91, 0.836768
14, 436.0, 0.837801
15, 437.91, 0.842669
```
## QWK de test por run (eval normal y TTA x8)
```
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
