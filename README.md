# TSM Agent V14

TSM Agent turns video demonstrations into a graph of **tasks, stages, and modes**. Compare how different demonstrations reach the same goal, then select a node in the workbench to replay the clips and check where each stage begins and ends.

[Quick start](#quick-start) · [Analysis settings](#analysis-settings) · [Results and privacy](#results-and-privacy) · [Development](#development) · [Example runs](#example-runs)

![Six T-shirt folding demonstrations split into two paths. Three start on the left and three on the right. Both paths merge at the hem fold.](assets/examples/folding-graph.png)

In these six demonstrations, the **task** is to fold a T-shirt. Folding one side toward the center is the first **stage**. The robot can start on the left or the right, giving it two **modes** for that stage. The numbers on the arrows count how many videos follow each path. Both paths converge when the robot folds the hem upward.

## Quick start

We recommend **Windows x64 and Python 3.11**. Select **Add Python to PATH** during installation. The repository includes a prebuilt frontend, so you can run the workbench without Node.js.

1. Clone the repository or extract the release archive. Open the directory containing [start.bat](start.bat).
2. Double-click `start.bat`. If the launcher cannot find an existing virtual environment, it creates `.venv` and downloads the dependencies.
3. The [local workbench](http://127.0.0.1:8734) opens in your browser. Keep the terminal window open while you use it.

**Want to explore the examples first?** If you downloaded the archive with job history, choose **Not now** in the **API settings** dialog and open a saved run under **Jobs**. You can view all three without an API key. The Git repository excludes job history, but the [example runs](#example-runs) below include keyframes and a timeline comparison.

### Connect a vision model

Choose a model that accepts multiple images per request and can return JSON. The workbench includes presets for Qwen, OpenAI Chat Completions, OpenAI Responses, OpenRouter, Gemini, Claude, and Ollama. For other services that implement the Chat Completions API, select **Custom · OpenAI-compatible**.

1. Open **API settings**, select a **Provider**, and enter its **Model ID** and **Base URL**. Use HTTPS for remote services. HTTP is allowed on localhost.
2. Enter your own **API key**. For a local service that accepts unauthenticated requests, you can leave this field blank. Under **Advanced settings**, set **Max images per request** to match the model's limit.
3. Click **Test connection**. The workbench sends generated color samples to check image recognition and JSON responses. Once the test passes, click **Save**.

### Run your first analysis

1. Drag videos into **Video library**, or click **choose files** or **choose a folder**. Supported formats include MP4, MOV, M4V, AVI, WebM, and MKV.
2. Select 1–24 videos, up to the model's image limit per request. A few short demonstrations of the same task make it easier to compare techniques.
3. Start with **Standard** sampling and **Full** analysis. Leave **Export video clips** enabled to replay segments after the job finishes. Click **Start analysis**.
4. Open the job under **Jobs**. Explore branches in **TSM graph**, check segment boundaries in **Timeline & playback**, and download reports and data from **Export results**.

## Analysis settings

| Strategy | What it does | When to use it |
| --- | --- | --- |
| **Direct** | Identifies top-level stages and modes in a single pass | Get a quick overview |
| **Lite** | Detects events and groups them into top-level stages and modes | Compare the main steps across demonstrations |
| **Full** | Explores substages, checks splits and boundaries, and reviews which modes to merge across videos | Inspect fine-grained actions and alternative paths |

**Sampling quality** controls the initial frame rate. The default settings sample 1 frame per second for **Fast**, 2 for **Standard**, and 4 for **Fine**. Increase the sampling rate if brief actions fall between frames.

**Full** analysis supports a maximum depth of 1–16 levels, with a default of 8. Set it to 1 to keep only the top level. Individual branches can stop earlier. See [config.yaml](config.yaml) for sampling rates, review limits, and concurrency settings.

## Results and privacy

Each job has a record at `data/jobs/<job-id>.json` containing its settings, status, logs, source filenames, and file fingerprints for matching the originals. The first analysis writes results to `outputs/<job-id>/`. Later revisions go into subdirectories such as `rev1/` and `rev2/`.

| Output | Contents |
| --- | --- |
| `tsm.json` | Tasks, stages, modes, time intervals, and review findings |
| `flow.html`, `report.html`, `flows.zip` | Interactive graph, analysis report, and downloadable graph bundle |
| `segments.csv`, `modes.csv`, `evidence.json` | Segment times, mode definitions, and keyframe references |
| `keyframes/`, `clips/` | Still frames and optional MP4 clips |

- **API settings** stay in the local server's memory and are shared across browser tabs. Clearing the settings or stopping the server removes them. When you use a remote model, the selected service receives sampled frames and analysis text.
- **Uploaded videos** are temporary. The workbench removes each copy when the last job using it finishes. Keep your originals. Click **Select original videos** to restore full playback, rerun an analysis, or export new clips.
- **Job history** includes reports, keyframes, and exported clips. Review the images, filenames, and report contents before sharing them. To remove a job and all its revisions, choose **Delete job** under **Jobs**.

## Development

The backend uses Python and FastAPI. The frontend uses React and TypeScript. The analysis pipeline lives in [agents/](agents/), model integrations and job management in [core/](core/), prompt templates in [prompts/](prompts/), and HTTP routes in [server/](server/).

To set up a virtual environment manually, run the tests, and launch the workbench, open PowerShell in the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py --open
```

After changing [frontend/src/](frontend/src/), rebuild the frontend with Node.js and pnpm.

```powershell
cd frontend
pnpm install --frozen-lockfile
pnpm build
```

When reporting an issue, include the analysis strategy, sampling settings, expected stages, and the time interval where the result diverged. Remove credentials and personal information from logs and screenshots.

## Example runs

These three runs cover two sets of six videos. All three used `qwen3.8-max`, **Standard** sampling, **Full** analysis, and a maximum depth of 8. Manual review of the top-level stages and main execution paths found **two correct results and one incorrect result**.

| Run | Label in Jobs | Top-level stages | Exported clips | Manual review |
| --- | --- | ---: | ---: | --- |
| 1. Tower of Hanoi round trip | `2` | 3 | 126 | Correct |
| 2. T-shirt folding, first run | `1 #ce12` | 4 | 24 | Correct |
| 3. T-shirt folding, rerun | `1 #9ae5` | 5 | 33 | Incorrect · over-segmentation |

Clip counts include both parent stages and substages, so clips at different levels can cover the same footage.

### 1. Tower of Hanoi round trip — correct

All three disks start on the right peg. The demonstrator moves the stack to the middle peg in V1–V3 and to the left peg in V4–V6. The analysis distinguished both routes and correctly identified the three stages of each demonstration — moving the stack to another peg, returning it to the right peg, and withdrawing the hand.

| Video | Start | First transfer complete | Stack restored |
| --- | --- | --- | --- |
| V1 | ![V1 starts with all disks on the right peg](assets/examples/hanoi-v1-start.jpg) | ![V1 at 11.5 s with all disks on the middle peg](assets/examples/hanoi-v1-turn.jpg) | ![V1 at 25 s with the stack back on the right peg](assets/examples/hanoi-v1-end.jpg) |
| V4 | ![V4 starts with all disks on the right peg](assets/examples/hanoi-v4-start.jpg) | ![V4 at 11.5 s with all disks on the left peg](assets/examples/hanoi-v4-turn.jpg) | ![V4 at 25.5 s with the stack back on the right peg](assets/examples/hanoi-v4-end.jpg) |

A connection failure interrupted the global mode review. The workbench kept the previously verified structure. The verdict above reflects a manual check of the keyframes and both routes.

### 2. T-shirt folding, first run — correct

The first run identified four top-level stages in all six videos. The robot folded the left side first in V1–V3 and the right side first in V4–V6. Once the shirt formed a narrow strip, both groups followed the same sequence.

| Video | Fold one side | Fold the other side | Fold the hem up | Release and retract |
| --- | --- | --- | --- | --- |
| V3 | ![V3 starts with the left side](assets/examples/fold-v3-side.jpg) | ![V3 folds the right side in to form a strip](assets/examples/fold-v3-strip.jpg) | ![V3 folds the hem up to form a rectangle](assets/examples/fold-v3-hem.jpg) | ![Both arms retract in V3](assets/examples/fold-v3-end.jpg) |
| V4 | ![V4 starts with the right side](assets/examples/fold-v4-side.jpg) | ![V4 folds the left side in to form a strip](assets/examples/fold-v4-strip.jpg) | ![V4 folds the hem up to form a rectangle](assets/examples/fold-v4-hem.jpg) | ![Both arms retract in V4](assets/examples/fold-v4-end.jpg) |

### 3. T-shirt folding, rerun — incorrect

Runs `9ae5` and `ce12` used identical video files, input order, and analysis settings. Only V3 gained an extra top-level stage on the rerun. The model treated the alignment, arm withdrawal, and brief pause from **5.0 to 7.0 seconds** as a separate stage. The other five videos still had four stages each.

![Two timelines for V3. The first run starts the hem fold at 6.5 seconds. The rerun adds a stage from 5 to 7 seconds.](assets/examples/folding-timeline.svg)

| 5.0 s | 6.0 s | 6.5 s | 7.0 s |
| --- | --- | --- | --- |
| ![Both grippers still touch the shirt, which already forms a strip](assets/examples/rerun-v3-5s.jpg) | ![Both arms briefly move away](assets/examples/fold-v3-strip.jpg) | ![The right gripper approaches the hem again](assets/examples/rerun-v3-6-5s.jpg) | ![The right gripper starts lifting the hem](assets/examples/rerun-v3-7s.jpg) |

The shirt already forms a strip at 5 seconds. Both arms move away at 6 seconds, and the right gripper returns to lift the hem around 7 seconds. The shirt keeps its shape throughout the pause. Under the review criteria for this task, the pause belongs to the transition between folds. Counting it as a separate stage turns a four-stage task into five stages.

### Stability across runs

In the author's assessment, **V14 segments demonstrations into stages less consistently than the original algorithm**. With identical inputs and settings, the first folding run produced four top-level stages and the rerun produced five. Three runs on two video sets are too few to estimate overall accuracy or quantify the gap between the algorithms.
