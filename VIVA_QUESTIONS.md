# Viva – 25 Basic Questions

Live app: https://gan-synthetic-fashion.onrender.com · Code: https://github.com/RyanveerSingh/gan-synthetic-image-generation

## Project & Functionality

**1. What does your project do?**
It uses a conditional GAN to generate new, labelled Fashion-MNIST clothing images (10 classes). Then it checks whether those images are realistic, varied, and useful for training a classifier.

**2. What are the input, processing and output?**
- Input: a clothing class, the number of images, a seed and a truncation value.
- Processing: random noise z (100 numbers) and the class label go into the Generator.
- Output: 32×32 grayscale images of that class, shown in the browser.

**3. Why Fashion-MNIST?**
It's a standard labelled dataset (70k images, 10 classes). It's small enough to train on a laptop CPU, and harder than MNIST digits.

**4. Why are the images low resolution?**
The dataset itself is 28×28 grayscale (we pad it to 32×32). The GAN can't add detail that isn't in the training data.

## Web Interface & Deployment

**5. How does the frontend talk to the backend?**
JavaScript `fetch()` sends a JSON POST to `/api/generate`. FastAPI runs the model and returns the images as base64 PNG strings, which go straight into `<img>` tags.

**6. How do you handle invalid input?**
Pydantic models with limits (e.g. `class_id` 0–9, `num_images` 1–64). Bad input gets a 422 error with a readable message, which the UI shows in red. The frontend validates as well.

**7. Where is it deployed?**
On Render.com, as one Docker container built from our GitHub repo. The same FastAPI app serves both the frontend (HTML/JS) and the API.

**8. How is the model served? Any external API?**
There's no external AI API. The trained weights (`models/generator.pt`, about 1.5 MB) are loaded into memory once at startup and run on CPU in the same process.

**9. What environment variables are used?**
- `MODEL_PATH`: where the weights are.
- `DEVICE`: cpu.
- `PORT`: set by Render.

## Code & Architecture

**10. What are the main files?**
- `gan/models.py`: the networks.
- `gan/train_gan.py`: training.
- `gan/evaluate.py`: the metrics.
- `gan/downstream.py`: the classifier experiments.
- `app/main.py`: the API.
- `app/static/`: the UI.

**11. What does the Generator do?**
1. Multiplies z by a learned label embedding.
2. A Linear layer turns that into a 4×4 feature map.
3. Three ConvTranspose layers upsample it to 32×32.
4. Tanh puts the pixels in [-1, 1].

**12. What does the Discriminator do?**
It takes an image plus its label and outputs one score for how real it looks. The improved model uses a projection discriminator: score = realism score + (class embedding · image features).

**13. Explain one training step.**
1. The Discriminator learns to score real images high and fake images low.
2. The Generator learns to make the Discriminator score its fakes high.

The two steps alternate on every batch.

**14. Why `.detach()` in the D-step?**
So the Discriminator's loss doesn't compute gradients through the Generator. It saves computation, and makes clear that only D is being updated in that step.

**15. Trace one request from click to image.**
1. Clicking Generate makes `app.js` call `fetch` with POST `/api/generate`.
2. Pydantic validates the input.
3. The server builds z from the seed and scales it by truncation.
4. `G(z, labels)` runs the model.
5. The output is converted to pixels and enlarged to PNG.
6. The PNG is base64-encoded and returned as JSON.
7. The browser displays the images.

## AI/ML Concepts

**16. What is a GAN?**
Two networks compete. The Generator makes fakes and the Discriminator tries to tell real from fake. Training ends when the fakes are hard to distinguish from real images.

**17. Why a *conditional* GAN?**
So we can choose which class to generate. The synthetic images then come with labels, which you need to train a classifier.

**18. What did you change in the improved model?**
- Spectral normalisation (keeps the Discriminator stable).
- Hinge loss.
- A projection discriminator.
- Different learning rates for D and G (TTUR).
- EMA: a smoothed average of the Generator's weights.

**19. What is mode collapse?**
When the Generator produces only a few kinds of images instead of the full variety. We measure this with recall and the diversity ratio.

**20. What is FID? What were your results?**
FID is the distance between the feature statistics of real and generated images; lower is better.
- Baseline: 13.80. Improved: 9.73. Improved + EMA: 7.90.
- Real vs real: 1.13.

We compute it with our own classifier's features, so it isn't comparable to published FID numbers.

**21. What do precision and recall mean here?**
- Precision is how many fakes look realistic. It's about 0.88 for both models.
- Recall is how much of the real variety is covered. It improved from 0.645 to 0.691.

**22. Was the synthetic data useful?**
- A classifier trained only on synthetic images (TSTR) got 86.1%, against 90.5% when trained on real images.
- With only 10 real images per class, adding synthetic data raised accuracy from 73.6% to 86.1%.

**23. Why GAN and not a VAE or a diffusion model?**
- VAEs give blurrier images.
- Diffusion models give better quality but are slow to train and sample.
- A GAN makes an image in one fast pass and trains on a CPU.

**24. Is the GAN copying training images?**
No. Generated images are no closer to their nearest training images than real test images are, so they aren't copies.

**25. What are the limitations?**
- The GAN saw all 60k real images, so the low-data gains are optimistic.
- Images are low resolution.
- FID uses a custom feature extractor.
- Only one dataset.
- Small models, trained on CPU.

Also: the baseline had slightly better TSTR accuracy despite its worse FID, so a better FID doesn't guarantee more useful data.
