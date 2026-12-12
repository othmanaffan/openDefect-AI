# OpenDefect AI

Early-stage open-source industrial surface inspection project. The current prototype uses classical pixel differences between aligned reference and inspection images, not a trained AI model.

## Quick start

Python 3.10 or newer recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a normal reference and an inspection image of identical dimensions, alignment and lighting. Adjust the threshold to visualize changed pixels and their fraction of the image. The score is not a calibrated defect probability.

## Tests

```bash
python -m pytest
```

Synthetic tests cover identical images, a changed region and mismatched dimensions. No industrial benchmark results are available yet.

## Roadmap

- Add PatchCore and PaDiM anomaly detection.
- Evaluate on MVTec AD under its dataset license.
- Measure CPU runtime and localization accuracy.

## Limitations

Lighting, pose and alignment changes can trigger false positives. This prototype is not validated for production or safety-critical inspection.

## License

MIT (code only; external datasets and models retain their own licenses).
