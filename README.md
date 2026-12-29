# Plant Disease Diagnostic Assistant

Upload a photo of a tomato leaf and get the most likely disease, a confidence score with runner-up guesses, and a plain-language explanation grounded in a small reference library.

**Live demo:** https://pda-705833373292.us-east1.run.app
(The first request after a quiet period can take up to 20 seconds while the server starts.)

It combines a fine-tuned image classifier with a retrieval-augmented generation (RAG) layer, served by FastAPI in a Docker container on Google Cloud Run.

## How it works

```mermaid
flowchart LR
    U[Upload page] -->|POST /classify| API[FastAPI]
    API --> CNN[ResNet18 classifier<br/>10 tomato classes]
    CNN -->|top-3 predictions| API
    API --> R[Retriever<br/>Chroma + MiniLM embeddings]
    R -->|reference text| P[Grounded prompt]
    P --> LLM{LLM provider<br/>Ollama locally, Groq in the cloud}
    LLM -->|explanation| API
    LLM -.->|if the call fails| FB[Fallback: show reference text]
    API -->|JSON| U
```

1. **Classify.** A ResNet18, pretrained on ImageNet and fine-tuned on tomato leaves, predicts one of 10 classes (9 diseases plus healthy) and returns the top 3 with confidence scores.
2. **Retrieve.** The predicted disease name is embedded with `all-MiniLM-L6-v2` and matched against a Chroma vector store built from `data/disease_info.txt`.
3. **Explain.** An LLM writes a short explanation using only the retrieved reference text. The prompt forbids adding outside facts, and asks the model to say when an identification is uncertain.
4. **Degrade gracefully.** If the LLM call fails (rate limit, outage), the API still returns the prediction and the raw reference text instead of an error.

## Results

Both models were trained and evaluated on the same seeded 80/20 split of 3,000 images (300 per class), with random horizontal flips for training.

| Model | Approach | Validation accuracy |
|---|---|---|
| SimpleCNN | Small CNN trained from scratch | 90.2% |
| ResNet18 | ImageNet weights, `layer4` and new classifier head fine-tuned | **94.3%** |

The validation set has 600 images, so one image is about 0.17%. The roughly 4-point gap between the models is about 25 images.

### Real-world photos

PlantVillage images are single leaves on plain backgrounds in controlled lighting. In a small informal test with garden and field photos from the web, the model got **2 of 5** correct, and was sometimes confidently wrong (98% on a misclassified late blight photo). Whole-plant photos and early versus late blight were the main failure cases.

This is why the page shows the top 3 predictions and flags results below 80% confidence. It's also the main limitation of the project (see below).

## Engineering highlights

- **Slimmer Docker image:** installing CPU-only PyTorch cut the image from 10.4 GB to 2.5 GB (553 MB compressed) and the build from about 8.5 minutes to 85 seconds.
- **No downloads at startup:** the embedding model is baked into the image, and inference skips the ImageNet weight download, since the trained checkpoint replaces every weight anyway.
- **Swappable LLM provider:** `LLM_PROVIDER=ollama` runs a local model for free, offline development; `LLM_PROVIDER=groq` uses a hosted open-weight model (`openai/gpt-oss-20b`) for the deployed demo. No code changes between the two.
- **Secrets handled properly:** the API key lives in `.env` locally (git- and docker-ignored) and in Google Secret Manager in production, injected at run time.
- **Cost control:** Cloud Run scales to zero, with `--max-instances 1` as a hard ceiling and a $1 budget alert.

## Tech stack

PyTorch and torchvision, FastAPI, Chroma, sentence-transformers, Ollama, Groq API, Docker, Google Cloud Run, Artifact Registry, Secret Manager.

## Project structure

```
app/
  vision/      dataset loading, SimpleCNN, ResNet18 setup, inference
  agent/       retriever (Chroma), LLM client (Ollama/Groq), explainer
  api/         FastAPI routes: /health, /classify
  static/      upload page served at /
  main.py      FastAPI app
data/disease_info.txt   reference library for retrieval
build_subset.py         builds the 10-class tomato subset
train_model.py          trains SimpleCNN
train_transfer.py       fine-tunes ResNet18
Dockerfile
```

## Run it locally

Model weights and the dataset aren't stored in the repo, so you'll train the model first.

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Dataset: color images from the PlantVillage repository
git clone --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset data/raw/PlantVillage-Dataset
cd data/raw/PlantVillage-Dataset && git sparse-checkout set raw/color && cd -
python build_subset.py

# 3. Train (saves models/resnet_transfer.pt)
python train_transfer.py

# 4a. Run with a local LLM via Ollama
ollama pull llama3.2:3b
OLLAMA_MODEL=llama3.2:3b uvicorn app.main:app --reload

# 4b. Or with Groq (free API key from console.groq.com)
export GROQ_API_KEY=your_key
LLM_PROVIDER=groq uvicorn app.main:app --reload
```

Then open http://localhost:8000.

### With Docker

```bash
docker build -t pda .
docker run -p 8000:8000 --env-file .env -e LLM_PROVIDER=groq pda
```

## Limitations and next steps

- **Lab-to-field gap.** The model is trained only on lab-style photos. Training on field images (for example the PlantDoc dataset) and stronger augmentation (random crops, color and lighting changes) would matter more than any architecture change.
- **Overconfidence.** Softmax confidence isn't calibrated; temperature scaling would make the numbers more trustworthy.
- **Out-of-distribution input.** Any image, even a non-plant, gets one of the 10 tomato labels. An out-of-distribution check could reject unfamiliar images.
- **Small reference library.** Explanations can only be as good as the 10 hand-written paragraphs in `disease_info.txt`.

## Lessons learned

- **A shared dataset object silently disabled augmentation.** Setting the validation transform on a `random_split` subset changed the transform for the training subset too, because both point to the same underlying dataset. Fixing it with separate datasets and a seeded split made the model comparison trustworthy.
- **Unfreezing one block fixed underfitting.** The first transfer-learning attempt, with the whole backbone frozen, reached only 81%. Unfreezing ResNet's last residual block (`layer4`) raised it to over 93%.
- **Save the best epoch, not the last.** Validation accuracy peaked before the final epoch in both models.
- **Deployment details matter.** Building ARM images on an Apple Silicon Mac for x86 servers, matching Cloud Run's port, and keeping secrets out of images each caused (or would have caused) a confusing failure.

## Acknowledgements

Images from the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset). This is a learning project, not a diagnostic tool; confirm any diagnosis with a local agricultural extension office.
