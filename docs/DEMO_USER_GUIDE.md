# Inference demonstration user guide

## Set up the environment

Run from the repository root with 64-bit Python 3.12. The existing pinned requirements include Streamlit and the frozen model runtimes. Use CPU execution. A GPU and Google Colab are unnecessary. Close memory-intensive programs if CNN loading is slow or memory is constrained. The Windows feasibility measurements appear in the [Phase 09 report](PHASE_09_INFERENCE_DEMO_REPORT.md).

~~~powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip check
~~~

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
~~~

## Place and verify local artifacts

- Use the six approved Keras files under `artifacts/models/local/phase06c/segment-400/CNN-A-400/` and `artifacts/models/local/phase06c/segment-400/CNN-D-400/`. Track A requires epochs 102, 200 and 400. Track D requires epochs 17, 200 and 400. See the [Segment 400 audit](PHASE_06C_SEGMENT_400_REPORT.md).
- Use the matching joblib files for `A_logistic`, `A_forest`, `D_logistic` and `D_forest` under `artifacts/evaluation/local/phase08/`. Use the original selected artifacts supplied by the approved Phase 08 run.
- Put the approved Track A vocabulary at `artifacts/features/local/run-a/vocabulary.json`. The Track D selected encoder and other provenance metadata come from the Git checkout.
- Keep the corpus, model binaries, and prior local predictions in their authorized ignored locations. The demo reads the published evaluation aggregates and never needs independent test request inputs or saved prediction arrays.

The CLI model list checks the binaries. The manifest verifier checks the recorded demonstration configuration and hashes across the ten models. The inference service verifies the selected encoder and binary before loading the pair.

~~~powershell
.venv/Scripts/python -m scripts.demo_inference list
.venv/Scripts/python -m scripts.verify_inference_demo --verify
~~~

~~~bash
.venv/bin/python -m scripts.demo_inference list
.venv/bin/python -m scripts.verify_inference_demo --verify
~~~

## Analyze a synthetic capture

~~~powershell
.venv/Scripts/python -m scripts.demo_inference analyze --model A-102 --example browse --json
.venv/Scripts/python -m scripts.demo_inference analyze --model D_forest --file synthetic-http.txt
cmd /d /c ".venv\Scripts\python.exe -m scripts.demo_inference analyze --model D_forest --stdin < synthetic-http.txt"
~~~

Use direct file input or the command above to preserve capture bytes. PowerShell's text pipeline can append a newline or recode the capture.

~~~bash
.venv/bin/python -m scripts.demo_inference analyze --model A-102 --example browse --json
.venv/bin/python -m scripts.demo_inference analyze --model D_forest --file synthetic-http.txt
.venv/bin/python -m scripts.demo_inference analyze --model D_forest --stdin < synthetic-http.txt
~~~

Use a UTF-8 HTTP/1.0 or HTTP/1.1 capture with a request line, optional ordinary header lines and a blank line before the optional body. Use consistent LF or CRLF header framing. HTTP/1.1 requires a Host header. A supplied Content-Length must match the captured body byte count. Transfer encodings, unexpected controls and inputs over 65,536 bytes are rejected. The original parser and tokenizer encode the target, query, and payload. Headers and HTTP method do not enter the approved feature representation. Demo text is a UTF-8 subset of the original byte-capture format.

Built-in examples are `browse`, `head`, `form`, `unseen`, `empty` and `malformed`. Names describe synthetic characteristics. The classifier supplies every prediction. CLI exit code 2 signals invalid input or arguments. Exit code 3 signals an unavailable or invalid artifact or input file. Restore a missing original artifact from an authorized verified copy. On a checksum failure, check the exact release and file bytes before retrying.

## Launch Streamlit

~~~powershell
.venv/Scripts/python -m streamlit run scripts/streamlit_inference.py --server.address 127.0.0.1 --server.headless true --server.port 8501 --browser.gatherUsageStats false
~~~

~~~bash
.venv/bin/python -m streamlit run scripts/streamlit_inference.py --server.address 127.0.0.1 --server.headless true --server.port 8501 --browser.gatherUsageStats false
~~~

Open `http://127.0.0.1:8501`. Select an approved model, choose and load an example or type a synthetic capture, and select **Analyze**. Use **Clear request** to reset the input and result. If the port is occupied, pick another local port and use it in the browser URL. A missing artifact prevents analysis of the corresponding model.

The result includes the model seal, anomaly score, label and milliseconds for inference, feature preprocessing and loading. A score strictly above 0.5 maps to Anomalous. The tie maps to Normal. CNN inputs use a binary 200 × 170 × 1 representation. Classical estimators use sparse binary rows with 34,000 positions. Track A reports unknown-token occurrences. Track D displays the keyed hashing configuration. Active cells describe representation occupancy. The score has no established probability calibration.

## Academic presentation sequence

1. Launch the local app and select the fixed demonstration default, Track A CNN at epoch 102.
2. Load the ordinary catalog GET, run it and show the actual label and score. Explain that a synthetic case illustrates behavior.
3. Inspect token count, active cells and the Track A OOV summary. Point out the CNN input shape and reserved OOV cell.
4. Select Track D Random Forest and analyze the same GET. Show its sparse row and keyed hashing configuration.
5. Compare the recorded independent recall and false-positive rates, identifying the Phase 07 CNN and Phase 08 classical follow-up results separately.
6. Explain the weak CNN generalization, single seed, reconstructed benchmark and representation limitations, and the lack of established operational reliability.

Research prototype for academic demonstration. Not validated for operational security use. Inputs are inert synthetic text. The app does not execute or send the request and does not persist raw capture logs.
