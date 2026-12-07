# Additional decoder-only generator

This isolated runner compares one decoder-only chat model against saved
FLAN-T5 results. It does not modify existing benchmark code, data, thresholds,
or result files. Thresholds remain fixed at `tau = 0.390` and
`theta = 0.571`.

From the repository root in Windows PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& .\.venv\Scripts\python.exe .\extra_generator\run_extra_generator.py --prepare
```

Preparation tries the configured model candidates in order, validates a chat
generation, prints one fully rendered chat prompt per condition, runs five
target timing trials, and saves the selected model/revision. Review the
prompts and estimate before continuing. If the estimate is above six hours,
the runner stops before the full benchmark.

After review, run or resume:

```powershell
& .\.venv\Scripts\python.exe .\extra_generator\run_extra_generator.py --run
```

Rows are appended and flushed to `results_raw.csv` after each trial. A restart
skips rows already present using `(condition, question_id)` as the key. It
continues with the model selected during preparation and will not switch
models during a run. Memory/paging errors are recorded in metadata and stop
the current run clearly.

Outputs include `run_metadata.json` and `summary.md`. The optional Qwen
1.5B fallback is attempted only after both smaller candidates fail, with
low-memory loading and bfloat16/float32 as recorded in metadata.
