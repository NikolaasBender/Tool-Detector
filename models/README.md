# models/

Place final trained weights here before committing or pushing to Hugging Face Hub.

```bash
# Copy your best run
cp runs/detect/runs/synthetic5/weights/best.pt models/best.pt

# Or download from HF Hub
huggingface-cli download x-not/tool-detector best.pt --local-dir models/
```

Files here are tracked with Git LFS (see `.gitattributes`).
