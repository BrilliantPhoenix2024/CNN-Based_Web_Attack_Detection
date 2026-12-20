# Live academic demonstration guide

Use the approved model artifacts at the locations specified by the [original demo guide](../../docs/DEMO_USER_GUIDE.md). Start from repository root with 64-bit Python 3.12. Choose an existing verified environment or create a fresh one using the [Windows lock instructions](../../locks/README.md). Restore artifacts only from approved sources. The demo needs no original request corpus or independent prediction archive.

## Two-minute presenter sequence

1. Verify local model availability and the frozen demo manifest. Launch the loopback interface.
2. Select **A-102**, load **browse**, choose **Analyze** and read the actual result. The ordinary fictional catalog example was labeled Anomalous at score 1.0 in the approved observation. Preserve this unfavorable example. Seven terms made four active cells, with four OOV occurrences.
3. Select **D Random Forest**, then load the same example and analyze it again. The saved Normal result was 0.4230895746000417. Seven terms made seven active positions, approximately 0.0206% density.
4. Explain the strict >0.5 decision and distinguish the score from calibrated probability. Compare A-102 independent ROC-AUC 0.4505 and FPR 67.93% with D forest ROC-AUC 0.6810, FPR 18.08% and recall 30.65%. These are aggregate comparisons on the retained independent population.
5. Conclude that the demo illustrates parsing, encoding and display. The project has no established operational reliability.

## Windows commands

~~~powershell
$python = '.\.venv-closure\Scripts\python.exe'
& $python -m pip check
& $python -m scripts.demo_inference list
& $python -m scripts.verify_inference_demo --verify
& $python -m scripts.demo_inference analyze --model A-102 --example browse --json
& $python -m scripts.demo_inference analyze --model D_forest --example browse --json
& $python -m streamlit run scripts/streamlit_inference.py --server.address 127.0.0.1 --server.headless true --server.port 8501 --browser.gatherUsageStats false
~~~

Open `http://127.0.0.1:8501`. On Linux select the environment's `bin/python`. Inputs are inert synthetic examples. The app does not dispatch requests.

## Troubleshooting and fallback

A missing or invalid model should stop that demonstration path. Verify the approved original file, its encoder and the repository root. Exit 2 means invalid input/arguments. Exit 3 means unavailable or invalid artifact or input file. If port 8501 is busy, choose another loopback port and adjust the browser URL. If loading is slow, use the smaller classical demo or the record below.

| Model on saved browse example | Recorded score | Recorded class | Active positions |
|---|---:|---|---:|
| A-102 | 1.0 | Anomalous | 4 |
| D Random Forest | 0.4230895746000417 | Normal | 7 |

The fallback is the verified saved result and existing Phase 09 notes. Use the table on screen as an archival result. Slide 16 includes an authenticated Phase 09 browser capture cropped to the A-102 synthetic result panel. The screenshot records one previous run and its timing is historical. This guide uses the genuinely recorded Phase 09 CLI, real AppTest and localhost health evidence. Phase 11 rechecks the frozen metrics without generating new model predictions. [Saved manifest](../../artifacts/evaluation/phase09/demo_manifest.json) · [Recorded demo test details](../../docs/PHASE_09_INFERENCE_DEMO_REPORT.md)
