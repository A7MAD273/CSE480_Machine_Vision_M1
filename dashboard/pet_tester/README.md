# Pet Tester

Double-click `index.html`. Drop a cat or dog photo on the page, or pick one from the gallery, and the five trained Milestone 2 networks run on it inside the browser. No Python, server or internet is needed.

| Folder | Content |
|---|---|
| `js/` | the page code (`app.js`), the image resize of step 01 (`resize.js`), the background workers (`worker.js`), the gallery photos (`gallery.js`) |
| `models/` | the trained networks as ONNX with 8-bit weights, written by `tools/milestone2/export_web_models.py` |
| `runtime/` | ONNX Runtime Web 1.31.1 (MIT licence), packed by `tools/milestone2/build_pet_tester_assets.py` |

The 8-bit weights changed no breed prediction on the TEST samples we compared with the float32 networks (367 images for EfficientNet-B0, 184 for Swin-Tiny, 184 for ConvNeXt-Tiny).

Gallery photos: Oxford-IIIT Pet dataset, CC BY-SA 4.0. Font: Bricolage Grotesque, SIL Open Font License.
