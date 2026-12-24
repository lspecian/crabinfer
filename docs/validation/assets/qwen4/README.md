# Qwen4 image assets (Phase 23, QWN4-07)

## shapes.png

`shapes.png` is a synthetic 512x384 PNG with a solid blue background, a red
circle on the left and a yellow rectangle on the right. It is the image of
the QWN4-07 check. At 512x384 no resize happens: the grid is (1, 24, 32), so
the image is 192 image tokens. With "Describe this image." and thinking off,
the prompt is 221 tokens, the same count llama-server reports.

The llama.cpp b12977 reference answer
(`crabinfer-core/src/serving/testing/golden/qwen4/img_shapes.json`,
llama-server `--jinja --mmproj ... --temp 0`, thinking off) is:

> This image is a simple, bold graphic composition featuring three distinct
> geometric shapes against a solid background.
> - **Background**: The entire canvas is a uniform, vibrant blue.
> - **Red Circle**: On the left side of the image, there is a large, solid red circle. ...
> - **Yellow Square**: To the right of the red circle, there is a solid yellow square. ...

The check is semantic, not a byte match. The answer must name a blue
background, a red circle on the left and a yellow square or rectangle on the
right. `MODE=image bash scripts/qwen4-smoke.sh` checks it through `serve`
and through `crabinfer run --image`.

## mathv-1327.jpg (not committed)

The second reference image is the Qwen demo image `mathv-1327.jpg` (401x393,
a black-and-white line drawing of a square and four circles, from the
MathVista / Qwen-VL demo set). It is third-party, so it is not in the repo.
The smoke reads it from `~/.crabinfer/qwen4-ref/img/mathv-1327.jpg` when that
file exists and reports `img_math=skipped` when it does not. The reference
answer is in `golden/qwen4/img_math.json`: "a minimalist black-and-white line
drawing ... **A square** ... **Four circles** ...".

## Image size cap: `--max-image-pixels`

`crabinfer serve`, `run` and `chat` take `--max-image-pixels N`, also
available as `max_image_pixels` in crabinfer.toml and
`CRABINFER_MAX_IMAGE_PIXELS`. The default is 4,194,304 (4 MP), about 4,096
image tokens, which is also llama.cpp's qwen3vl default.

- An image whose area is above the cap is downscaled to fit. The aspect
  ratio is kept, and each side is rounded to a multiple of 32 (transformers
  `smart_resize`). Images are never cropped.
- Images below 65,536 px are upscaled to at least that area (the HF
  processor minimum).
- The reference Qwen processor allows up to 16,777,216 px (16.7 MP). A
  lower cap is cheaper: a 4 MP image is about 4,000 prompt tokens and a ViT
  pass over about 16,000 patches.

Image input needs the vision tower. `serve` loads the single
`mmproj*.gguf` that sits next to the model, or the file given with
`--mmproj PATH`. `--mmproj none` turns image input off. `/v1/models`
reports `"vision": true|false`.

Only `data:image/(png|jpeg|webp);base64,...` URLs are accepted.
http(s) URLs, undecodable data, and images sent to a model without a vision
tower all get HTTP 400.
