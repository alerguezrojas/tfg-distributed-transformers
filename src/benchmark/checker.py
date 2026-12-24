"""BenchmarkChecker — Facade coordinating probes, benchmark, prediction and
DDP analysis into one BenchmarkReport."""
from __future__ import annotations

from pathlib import Path

import torch

from src.data.registry import dataset_spec_from_config
from src.models.vit import DEFAULT_IMG_SIZE, build_model, input_size
from src.benchmark.value_objects import BenchmarkReport
from src.benchmark.model_analyzer import ModelAnalyzer
from src.benchmark.probes import HardwareProbe, DiskProbe, DatasetProfiler
from src.benchmark.predictor import PerformancePredictor
from src.benchmark.ddp_optimizer import DDPOptimizer
from src.benchmark.benchmarker import Benchmarker
from src.benchmark.dataset_sizes import is_bigearthnet


class BenchmarkChecker:
    def __init__(
        self,
        model_name: str,
        batch_sizes: list[int],
        epochs_list: list[int],
        trace_modes: list[str],
        dataset_train: int,
        dataset_val: int,
        nfs_factor: float = 1.0,
        dataset_path: str | None = None,
        profile_disk: bool = True,
        predict_performance: bool = True,
        analyze_ddp: bool = True,
        config: dict | None = None,
        convergence_study: bool = False,
        study_steps: int = 60,
        device_index: int = 0,
        precision: str = "fp32",
        compare_precision: bool = False,
    ):
        self._model_name = model_name
        self._batch_sizes = batch_sizes
        self._epochs_list = epochs_list
        self._trace_modes = trace_modes
        self._dataset_train = dataset_train
        self._dataset_val = dataset_val
        self._nfs_factor = nfs_factor
        self._dataset_path = dataset_path
        self._profile_disk = profile_disk
        self._predict_performance = predict_performance
        self._analyze_ddp = analyze_ddp
        self._config = config or {}
        self._convergence_study = convergence_study
        self._study_steps = study_steps
        self._precision = precision
        self._compare_precision = compare_precision
        self._device_index = device_index if torch.cuda.is_available() else 0
        self._device = torch.device(
            f"cuda:{self._device_index}" if torch.cuda.is_available() else "cpu"
        )
        # Input channels / classes / loss come from the dataset in the config
        # (BigEarthNet when there is no config): the synthetic batches match it.
        self._spec = dataset_spec_from_config(self._config)
        # Input side the training uses (model.img_size); 224 when unset.
        self._img_size = (self._config.get("model") or {}).get("img_size")
        self._task = self._spec.make_task(self._config)   # con las cabezas auxiliares de la config
        # Opciones de memoria del entrenamiento (training.grad_accum_steps / grad_checkpointing)
        # que el benchmark también aplica, para medir su efecto real.
        self._train_cfg = self._config.get("training") or {}
        # The *.tif patch profile and the F1 prior only exist for BigEarthNet.
        self._is_ben = is_bigearthnet(self._config)

    def run(self) -> BenchmarkReport:
        print(f"Cargando modelo {self._model_name}...")
        model = build_model(model_name=self._model_name, pretrained=False,
                            num_classes=self._spec.head_outputs(self._config.get("data")),
                            in_chans=self._spec.in_channels,
                            img_size=self._img_size,
                            pooling=(self._config.get("model") or {}).get("pooling"))
        if self._train_cfg.get("grad_checkpointing", False):   # training.grad_checkpointing
            model.set_grad_checkpointing(True)

        hw_probe = HardwareProbe()
        model_info = ModelAnalyzer(model, self._model_name, self._device).analyze()
        hardware_info = hw_probe.probe_gpu(self._device_index)
        cpu_info = hw_probe.probe_cpu()

        print("Perfilando CPU y disco...")
        disk_probe = DiskProbe()
        disk_info = disk_probe.probe(self._dataset_path, measure_io=self._is_ben) if self._profile_disk else None

        if disk_info and self._profile_disk and self._is_ben:
            # Usar el primer resultado viable del benchmark para el ratio I/O
            # (lo calculamos después del benchmark, lo actualizamos en _finalize)
            DatasetProfiler(
                self._dataset_path, disk_info
            ).profile(0.5, self._batch_sizes[0])  # placeholder, actualizado después

        benchmarker = self._benchmarker(model, self._precision)
        report = BenchmarkReport(
            model_info=model_info,
            hardware_info=hardware_info,
            dataset_train=self._dataset_train,
            dataset_val=self._dataset_val,
            nfs_factor=self._nfs_factor,
            batch_sizes=self._batch_sizes,
            epochs_list=self._epochs_list,
            trace_modes=self._trace_modes,
            precision=self._precision,
            cpu_info=cpu_info,
            disk_info=disk_info,
            dataset_name=self._spec.name,
            img_size=input_size(model),
            grad_checkpointing=bool(self._train_cfg.get("grad_checkpointing", False)),
            grad_accum_steps=int(self._train_cfg.get("grad_accum_steps") or 1),
            in_chans=self._spec.in_channels,
        )

        total = len(self._batch_sizes) * len(self._trace_modes)
        done = 0
        for batch_size in self._batch_sizes:
            for mode in self._trace_modes:
                done += 1
                print(f"Benchmark {done}/{total}: batch={batch_size}, trace={mode}...")
                result = benchmarker.run(batch_size, mode)
                report.results.append(result)

        # Actualizar dataset profile con tiempo de cómputo real
        if disk_info and self._profile_disk and self._is_ben:
            base = next((r for r in report.results if not r.oom), None)
            if base:
                report.dataset_profile = DatasetProfiler(
                    self._dataset_path, disk_info
                ).profile(base.seconds_per_batch_train, base.batch_size)

        # Predicción de rendimiento
        if self._predict_performance and not self._is_ben:
            # predict_quality is anchored on BigEarthNet's F1: no prior for other data.
            report.prediction_note = (
                f"Sin prior calibrado para el dataset '{self._spec.name}' "
                f"(otra métrica que el F1 de BigEarthNet); la predicción empírica de "
                f"calidad solo existe para BigEarthNet.")
        elif self._predict_performance:
            target_epochs = max(self._epochs_list)
            report.performance_prediction = PerformancePredictor().predict(
                model_name=self._model_name,
                n_epochs=target_epochs,
                dataset_size=self._dataset_train,
            )

        # Análisis DDP
        if self._analyze_ddp:
            optimizer = DDPOptimizer(
                model_info=model_info,
                hardware_info=hardware_info,
                cpu_info=cpu_info,
                disk_info=disk_info,
                benchmark_results=report.results,
                dataset_train=self._dataset_train,
                dataset_val=self._dataset_val,
                nfs_factor=self._nfs_factor,
            )
            report.ddp_scenarios = optimizer.compute_scenarios(max(self._epochs_list))

        # Comparación de precisión FP32 vs Tensor cores (mismo batch, dos pasadas)
        if self._compare_precision and self._device.type == "cuda":
            report.precision_comparison = self._compare_precisions(model, hardware_info)

        # Estudio empírico de convergencia (mini-training real)
        if self._convergence_study:
            report.study_report = self._run_convergence_study(model)

        return report

    def _compare_precisions(self, model, hardware_info) -> dict | None:
        """Benchmark FP32 vs the best Tensor-core precision at one batch size,
        to quantify the speedup the Tensor cores give."""
        from src import precision as precision_mod
        avail = precision_mod.available_precisions(hardware_info.compute_capability, True)
        tc = next((p for p in ("amp", "bf16", "tf32") if p in avail), None)
        if tc is None:
            return None
        bs = self._batch_sizes[0]
        out = {"batch_size": bs, "tc_precision": tc}
        for key, prec in (("fp32", "fp32"), ("tc", tc)):
            bench = self._benchmarker(model, prec)
            try:
                res = bench.run(bs, "off")
            except Exception:
                return None
            out[f"{key}_imgs_s"] = round(res.images_per_second_train, 1)
            out[f"{key}_vram_gb"] = round(res.peak_vram_gb, 2)
        f, t = out.get("fp32_imgs_s", 0), out.get("tc_imgs_s", 0)
        out["speedup"] = round(t / f, 2) if f > 0 else 0.0
        print(f"  Precisión: FP32 {f:.0f} img/s  vs  {tc.upper()} {t:.0f} img/s  "
              f"→ {out['speedup']}× (Tensor cores)")
        return out

    def _model_family(self) -> str:
        n = self._model_name.lower()
        for fam in ("vit_base", "vit_small", "vit_tiny", "resnet", "efficientnet"):
            if fam in n:
                return "resnet50" if fam == "resnet" else fam
        return "vit_base"

    def _benchmarker(self, model, precision: str) -> Benchmarker:
        return Benchmarker(model, self._device, precision=precision,
                           num_classes=self._spec.num_classes,
                           in_chans=self._spec.in_channels, task=self._task,
                           grad_accum_steps=self._train_cfg.get("grad_accum_steps", 1))

    def _build_real_loader(self, batch_size: int):
        """Construye un DataLoader del dataset real para el estudio.

        Devuelve None si el dataset no está disponible (se hace fallback a sintético).
        """
        data_cfg = self._config.get("data", {})
        paths = [data_cfg.get(k) for k in self._spec.required_keys]
        if not all(paths) or not all(Path(p).exists() for p in paths):
            return None
        try:
            from torch.utils.data import DataLoader
            ds = self._spec.dataset(data_cfg, "train")
            return DataLoader(ds, batch_size=batch_size, shuffle=True,
                              num_workers=data_cfg.get("num_workers", 2),
                              pin_memory=(self._device.type == "cuda"))
        except Exception as exc:
            print(f"  [aviso] no se pudo construir loader real: {exc}")
            return None

    def _build_synthetic_loader(self, batch_size: int):
        """Loader sintético de respaldo si el dataset no está disponible."""
        from torch.utils.data import DataLoader, TensorDataset
        n = batch_size * (self._study_steps + 25)
        side = self._img_size or DEFAULT_IMG_SIZE
        x = torch.randn(n, self._spec.in_channels, side, side)
        y = self._task.random_targets(n, self._spec.num_classes)
        return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)

    def _study_model(self, model):
        """La red del estudio y si es preentrenada: el benchmark mide tiempos con pesos aleatorios, pero la loss
        y el gradiente dependen de con qué pesos vaya a empezar el entrenamiento (``model.pretrained``)."""
        cfg = self._config.get("model") or {}
        if not cfg or not cfg.get("pretrained", True):
            return model, False
        try:
            trained = build_model(model_name=self._model_name, pretrained=True,
                                  num_classes=self._spec.head_outputs(self._config.get("data")),
                                  in_chans=self._spec.in_channels, img_size=self._img_size,
                                  pooling=cfg.get("pooling"), dropout=cfg.get("dropout", 0.1),
                                  freeze_backbone=cfg.get("freeze_backbone", False))
        except Exception as exc:            # sin red, o un modelo sin pesos publicados
            print(f"  [aviso] sin pesos preentrenados, el estudio usa pesos aleatorios: {exc}")
            return model, False
        if self._train_cfg.get("grad_checkpointing", False):
            trained.set_grad_checkpointing(True)
        return trained, True

    def _run_convergence_study(self, model):
        from src.training.convergence_study import ConvergenceStudy

        # Elegir el batch viable más grande para el estudio
        batch_size = min(self._batch_sizes)  # conservador (menos VRAM)
        lr = float(self._config.get("training", {}).get("lr", 1e-4))
        target_epochs = max(self._epochs_list)

        loader = self._build_real_loader(batch_size)
        source = "datos reales"
        if loader is None:
            loader = self._build_synthetic_loader(batch_size)
            source = "datos sintéticos (dataset no disponible)"

        model, pretrained = self._study_model(model)
        weights = "pesos preentrenados" if pretrained else "pesos aleatorios"
        print(f"Estudio de convergencia ({self._study_steps} steps, batch={batch_size}, {source}, {weights})…")
        study = ConvergenceStudy(self._device, self._model_family(), task=self._task)
        try:
            report = study.run_full_study(
                model, loader, lr=lr, batch_size=batch_size,
                n_train_images=self._dataset_train, n_epochs_target=target_epochs,
                n_steps=self._study_steps,
            )
            report.notes += f" Fuente: {source}, {weights}."
            report.pretrained = pretrained
            return report
        except Exception as exc:
            print(f"  [aviso] estudio de convergencia falló: {exc}")
            return None
