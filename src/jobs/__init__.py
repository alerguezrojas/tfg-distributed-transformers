"""Launching trainings as detached processes (no Streamlit, no torch).

``spec`` describes and validates a job, ``runner`` starts/inspects/stops it, ``hardware`` reads the
GPUs through ``nvidia-smi`` and ``preflight`` checks that the launch makes sense. Used by
``paravit train --detach`` / ``paravit jobs`` and, later, by the web.
"""
