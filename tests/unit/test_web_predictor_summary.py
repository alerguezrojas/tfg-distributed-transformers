"""The sentences that open the Predictor page (src/views/predictor_summary.py)."""
from src.views.predictor_summary import (Plan, benchmark_line, prediction_line, short_gpu,
                                       short_model, typical_error, validation_sentence)


def _plan(**kw) -> Plan:
    base = {"model": "vit_small_patch16_224", "gpu": "Tesla T4", "n_gpus": 2, "strategy": "ddp",
            "epoch_s": 240.0, "epochs": 15, "total_s": 3720.0, "vram_gb": 3.14,
            "gpu_vram_gb": 16.0, "fits": True, "energy_kwh": 0.21}
    return Plan(**{**base, **kw})


def test_names_are_shortened_like_the_rest_of_the_web():
    assert short_model("vit_base_patch16_224") == "vit_base"
    assert short_gpu("Tesla T4") == "T4"
    assert short_gpu("NVIDIA GeForce RTX 3060 Ti") == "RTX 3060 Ti"
    assert short_gpu("RTX 3060 Ti") == "RTX 3060 Ti"


def test_prediction_line_answers_time_memory_and_energy_with_the_typical_error():
    assert prediction_line(_plan(), 15.2) == (
        "vit_small on 2 x T4 (ddp): 4 min per epoch, 1 h 02 min for 15 epochs, 3.1 GB per GPU, "
        "0.21 kWh. Typical error 15 %.")


def test_prediction_line_for_one_gpu_without_a_known_error():
    line = prediction_line(_plan(n_gpus=1, strategy="single", energy_kwh=0.0042), None)
    assert line.startswith("vit_small on T4: ")
    assert line.endswith("0.004 kWh.")
    assert "Typical error" not in line


def test_a_configuration_that_does_not_fit_says_so_first():
    line = prediction_line(_plan(fits=False, vram_gb=18.2))
    assert line.startswith("Does not fit in memory: it needs 18.2 GB per GPU and the GPU has "
                           "16 GB. vit_small on 2 x T4")


def test_typical_error_is_the_median_of_the_absolute_errors():
    assert typical_error([-30.0, 10.0, 12.0]) == 12.0
    assert typical_error([]) is None


def test_validation_sentence_counts_the_runs_and_gives_the_error():
    assert validation_sentence([10.0, -20.0, 12.0], "Tesla T4") == (
        "Against 3 real runs on this GPU the median time error is 12 %.")
    assert validation_sentence([-8.0], "Tesla T4") == (
        "Against 1 real run on this GPU the median time error is 8 %.")


def test_validation_sentence_without_runs_says_it_is_not_checked():
    assert validation_sentence([], "Tesla T4").startswith("No real run on Tesla T4")


def test_benchmark_line_uses_what_the_report_has():
    assert benchmark_line("vit_base_patch16_224", "Tesla T4", 210.4, 3.2, 128) == (
        "vit_base on T4, measured: up to 210 img/s, fastest epoch 3.2 min, largest batch 128.")
    assert benchmark_line("vit_base_patch16_224", "Tesla T4", None, None, 64) == (
        "vit_base on T4, measured: largest batch 64.")
    assert benchmark_line("vit_base_patch16_224", "Tesla T4", None, None, None) is None
