# 🛰️ SPEX Airborne Georegistration Assessment

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Sentinel-2](https://img.shields.io/badge/Reference-Sentinel--2-2E8B57)
![Accuracy](https://img.shields.io/badge/Accuracy-~74%20m-success)

Tools to assess the georegistration accuracy of **SPEX airborne** ✈️, the multi-angle spectropolarimeter flown on NASA's ER-2 aircraft and the predecessor of SPEXone. Each of the nine viewports is registered against **Sentinel-2** 🌍 imagery to detect possible shifts in the along-track (ALT) and across-track (ACT) directions.

---

## ✈️ Instrument & Viewing Geometry

SPEX airborne observes every ground point from **nine viewing angles** (nadir, ±14°, ±28°, ±42°, ±56°) at about **20 km altitude**. Each viewport sees the same spot at a different time, so precise alignment between viewports is essential for aerosol retrievals 🌫️.

![SPEX airborne viewing geometry](sajed_internship/viewing_geometry.gif)

---

## 🔄 Pipeline Overview

```mermaid
flowchart LR
    A[🛰️ SPEX airborne<br/>9 viewports] --> C[🎨 Histogram<br/>matching]
    B[🌍 Sentinel-2<br/>reference] --> C
    C --> D[🗺️ Spline<br/>regridding]
    D --> E[📐 Direct similarity<br/>SSIM + Powell]
    D --> F[🎯 Keypoints<br/>SIFT / ORB / SuperGlue]
    E --> G[🧭 Shift to ALT/ACT<br/>in meters]
    F --> G
    G --> H[📊 Accuracy<br/>assessment]
```

---

## 🧪 Method

1. 🔍 **Scene selection** – cloud-free, straight-flight segments with clear features such as coastlines, roads and mountains (9 scenes from 69 candidate tracks).
2. 🌍 **Reference map** – Sentinel-2 imagery (S2A/S2B) retrieved for each scene's bounding box.
3. 🎨 **Preprocessing** – histogram matching to Sentinel-2, then regridding all viewports onto a common Sentinel-2 grid with Clough–Tocher spline interpolation.
4. 📐 **Image registration**
   - **Direct similarity**: optimizes transformation parameters with Powell's method to maximize similarity (MSE, edge cross-correlation and SSIM tested; **SSIM performed best** 🏆).
   - **Feature-based**: keypoint detection and matching with ORB, SIFT and SuperGlue (outdoor weights).
   - Both methods are run with **translation-only** and **full affine** transformations.
5. 🧭 **Post-processing** – pixel shifts are converted to latitude/longitude, then to meters, and rotated into ALT/ACT using the aircraft heading.

![Image registration with SSIM](sajed_internship/registration.gif)

---

## 📊 Results

| Metric | Outcome |
|---|---|
| 🎯 Systematic shift | ❌ None detected |
| 📏 Georegistration accuracy | ✅ ~74 m |
| 🔁 Translation vs. affine | ✅ Consistent results |
| 🏆 Best similarity metric | SSIM |
| ⚡ Best registration method | Direct similarity (highest SSIM) |

---

## ⚙️ Requirements

```bash
pip install numpy scipy opencv-python scikit-image matplotlib
```

For the feature-based method you also need 🧠 [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork).

---

## 📚 References

- Sarabandi, S. (2025). *Assessing SPEX airborne Georegistration Accuracy via Image Registration.*
- Smit, J. M. et al. (2019). SPEX airborne spectropolarimeter calibration and performance. *Applied Optics*, 58(21), 5695–5719.
- Sarlin, P.-E. et al. (2020). SuperGlue: Learning feature matching with graph neural networks. *CVPR*.
