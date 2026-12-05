@echo off
docker run -it -v "%~dp0:/workspace" -w /workspace --entrypoint=/bin/bash pcb_alignment_cv