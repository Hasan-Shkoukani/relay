# Relay

A small Flask app for asking questions about dental X-rays, PDFs/Word files, YouTube videos and a built-in
knowledge base, by typing or by voice. Each answer shows where it came from.

![Relay workspace](docs/workspace.png)

## What it does

| Tab | Input | Answers cite |
|---|---|---|
| X-ray or photo | JPG/PNG up to 20 MB | the dental model's findings, or GPT vision |
| Document | PDF, DOCX or TXT up to 50 MB | page, paragraph or line |
| Video | public YouTube link under an hour | timestamp |
| Knowledge | built in (`knowledge.json`) | the entry, or web pages searched |

On X-rays, Relay's own YOLO26m detector (`models/relay-yolo26.pt`, trained from scratch)
runs first and draws its findings on the image. If a source can't answer, the question falls back to the next one
(GPT vision, then web search for the knowledge tab, then general GPT knowledge, which is always labelled as such).

## Run it

You need Python 3.12, an OpenAI API key, and ffmpeg (only for videos without captions).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env     # set OPENAI_API_KEY and SECRET_KEY
python app.py
```

Open <http://127.0.0.1:5000/app>. The model weights are in `models/` and are downloaded if missing.
The X-ray tab has three sample images to try.

## Configuration

Set in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none | Required |
| `SECRET_KEY` | random per start | Set it, or loaded sources are lost on restart |
| `CHAT_MODEL` / `VISION_MODEL` | `gpt-5.4-mini` | Models used for answers and images |
| `DENTAL_CONF` | `0.4` | Detection confidence; lower finds more, with more false alarms |
| `PORT` | `5000` | Server port |

More options (rate limits, cookie settings, model path) are in `.env.example`.

## Files

```
app.py        Flask routes, per-tab source store, rate limiting
main.py       text extraction, retrieval, cited answers, fallback chain
dental.py     dental model, X-ray check, annotated image
evaluation.py reads saved detector results for the /evaluation page
knowledge.json, dental_knowledge.json   knowledge-base entries
test_*.py     tests (OpenAI stubbed)
report_eval/  evaluation scripts, saved results, model comparison (training/)
colab/        notebook that trained and compared the detectors
docs/model-results/   comparison charts
```

## Tests and deployment

```bash
python test_app.py      # OpenAI stubbed, free
python -m unittest test_knowledge test_vector_evaluation   # persistent KB + evaluation data
python main.py          # self-checks
python dental.py        # self-checks
```

```bash
docker build -t relay . && docker run -p 8000:8000 --env-file .env relay
```

The Dockerfile builds but hasn't been run-tested. It uses one worker because sources and rate limits are kept in memory.

## How well it works

On 73 held-out Kaggle X-rays (image-level, conf 0.4) the detector scores F1 0.97 for fillings, 0.95 implants, 0.79 impacted teeth and 0.74 cavities (mean 0.864, against 0.620 for the pretrained model Relay used before). Patient-level split separation is unverified and box accuracy isn't measured. On 20 test questions, 17 had a
supporting citation. That test was small and partly judged by Claude, so treat it as a rough guide.
Details are in `report_eval/`.

## Limitations

- Not a diagnosis. Treat anything other than fillings as a hint.
- Positions (upper/lower, left/right) are approximate.
- Scanned PDFs have no text to read; upload the pages as images.
- No accounts: uploads live in memory, tied to a browser session.
- Everything you upload or ask goes to OpenAI, except the dental model, which runs locally.

## Licenses

The dental model is AGPL-3.0, so offering Relay as a public service may require publishing your source.
Sample X-rays come from Kaggle Dental Radiography (CC BY-SA 4.0) and Wikimedia Commons (CC BY-SA), resized.
Built with Flask, Ultralytics, OpenAI, pypdfium2, python-docx, yt-dlp and youtube-transcript-api.

## Persistent knowledge and evaluation

- Knowledge embeddings (`knowledge.json` plus `dental_knowledge.json`) are stored in a local sqlite-vec database (`knowledge.sqlite3`, git-ignored) and only rebuilt when the files change. X-ray questions also pull in the dental knowledge entries.
- `/evaluation` shows the saved detector comparison (scratch-trained YOLO26m vs pretrained YOLO26 vs pretrained RT-DETR) from `report_eval/training/colab_results_v2/comparison.json`: accuracy, precision, recall, F1, exact match and CPU latency on 73 test images. These are image-level presence scores, not box accuracy or clinical reliability.
- Relay runs the scratch-trained weights in `models/relay-yolo26.pt` by default. The previous pretrained model is still in `models/dental-yolo26.pt`; use it with `DENTAL_MODEL_PATH=models/dental-yolo26.pt`. The write-up is `docs/report/Relay-Report-Phase1-scratch.docx`.
- `report_eval/train_compare.py` and `colab/Relay_Train_Compare.ipynb` reproduce the comparison; `report_eval/plot_comparison.py` redraws the charts in `docs/model-results/`.
