# eegagent-mini

`eegagent-mini` is a clean Python scaffold for a minimal EEGAgent-style project focused on Exploration and Reporting, with a structure that is ready for later LLM integration.

## Project structure

```text
.
|-- configs/
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- reports/
|-- scripts/
|-- src/
|   `-- eegagent_mini/
|       |-- io/
|       |-- llm/
|       |-- pipelines/
|       |-- prompts/
|       |-- templates/
|       |-- tools/
|       |-- __init__.py
|       `-- cli.py
|-- tests/
|-- .env.example
|-- .gitignore
|-- pyproject.toml
`-- requirements.txt
```

## Setup

Create the local virtual environment:

```powershell
python -m venv .venv
```

Install dependencies into the local environment:

```powershell
python -m pip --python .\.venv\Scripts\python.exe install -r requirements.txt
```

## Usage

Run the CLI module directly:

```powershell
.\.venv\Scripts\python.exe -m eegagent_mini.cli --help
```

Placeholder exploration command:

```powershell
.\.venv\Scripts\python.exe -m eegagent_mini.cli explore --file path\to\recording.edf --start 300 --end 360
```

Placeholder reporting command:

```powershell
.\.venv\Scripts\python.exe -m eegagent_mini.cli report --file path\to\recording.edf --output data\reports\report.md
```

Natural-language command entrypoint:

```powershell
.\.venv\Scripts\python.exe -m eegagent_mini.cli ask --text "Analyze the first minute of data/raw/aaaaabdo_s003_t000.edf"
```

Natural-language report generation:

```powershell
.\.venv\Scripts\python.exe -m eegagent_mini.cli ask --text "Generate a report for data/raw/aaaaabdo_s003_t000.edf and save it to data/reports/nl_report.md"
```

Inspect available raw data:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_data.py
```

Run a short demo exploration and reporting pass:

```powershell
.\.venv\Scripts\python.exe scripts\run_demo.py --file data\raw\aaaaabdo_s003_t000.edf --output data\reports\demo_report.md
```

## Future LLM usage

By default, exploration and reporting use rule-based text generation.

If you want to enable the optional LLM abstraction layer later, configure environment variables or `configs/default.yaml`, then pass `--use-llm` and optionally `--model`:

```powershell
set EEGAGENT_LLM_PROVIDER=mock
.\.venv\Scripts\python.exe -m eegagent_mini.cli explore --file data\raw\aaaaabdo_s003_t000.edf --start 0 --end 60 --use-llm
```

For an OpenAI-compatible backend, set:

```powershell
set EEGAGENT_LLM_PROVIDER=openai-compatible
set OPENAI_API_KEY=your_key
set OPENAI_BASE_URL=https://your-endpoint/v1
set EEGAGENT_LLM_MODEL=your_model
```

Current design keeps all raw EEG processing local. Only structured summary payloads are sent to the optional LLM layer.

## Supported file formats

- `.edf` is currently supported for EEG loading through MNE.
- Other EEG file formats are not implemented yet and will raise a clear error.
- Current analysis defaults to canonical `EEG ...` channels and excludes obvious auxiliary channels such as photic, cardiac, burst-suppression, and other non-EEG traces.

## Tools overview

- `segmenter`: splits a time interval into safe analysis windows.
- `amplitude`: computes per-channel amplitude summaries such as mean absolute value and RMS.
- `psd`: computes simple delta/theta/alpha/beta power summaries.
- `symmetry`: computes left-right Pearson correlation for configured channel pairs.

## Dependencies

Runtime dependencies:

- `mne`
- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `pyyaml`
- `jinja2`
- `typer`
- `rich`
- `pydantic`
- `python-dotenv`
- `openai`

Development dependency:

- `pytest`

## Notes

- The current CLI commands are placeholders and intentionally do not make clinical claims.
- The package is importable with `python -m eegagent_mini.cli`.
- The structure is designed so deterministic pipelines, prompts, and future LLM adapters can be added without reorganizing the package.
- A future LLM integration path is available through `LLMClient`, `MockLLMClient`, and `OpenAICompatibleLLMClient`; current pipelines still run fully offline and do not require network calls.
