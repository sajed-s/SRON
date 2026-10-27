# SPEX Airborne Georegistration Assessment
 
Tools to assess the georegistration accuracy of **SPEX airborne**, the multi-angle spectropolarimeter flown on NASA's ER-2 aircraft and the predecessor of SPEXone. Each of the nine viewports (nadir, ±14°, ±28°, ±42°, ±56°) is registered against **Sentinel-2** imagery to detect possible shifts in the along-track (ALT) and across-track (ACT) directions.
 
## Method
 
1. **Scene selection** – cloud-free, straight-flight segments with clear features such as coastlines, roads and mountains (9 scenes selected from 69 candidate tracks).
2. **Reference map** – Sentinel-2 imagery (S2A/S2B) retrieved for each scene's bounding box.
3. **Preprocessing** – histogram matching to Sentinel-2, and regridding of all viewports onto a common Sentinel-2 grid with Clough–Tocher spline interpolation.
4. **Image registration**
   - *Direct similarity*: optimizes transformation parameters with Powell's method to maximize image similarity (MSE, edge-based cross-correlation, and SSIM were tested; SSIM performed best).
   - *Feature-based*: keypoint detection and matching with ORB, SIFT and SuperGlue (outdoor weights).
   - Both methods are run with translation-only and full affine transformations.
5. **Post-processing** – pixel shifts are converted to latitude/longitude, then to meters, and rotated into ALT/ACT using the aircraft heading.
## Results
 
- No systematic shift was found in any viewport.
- Achieved georegistration accuracy is about **74 m** (mean standard deviation).
- Translation-only and affine models gave consistent results, and the direct similarity method reached higher SSIM scores than the keypoint method.
## Requirements
 
Python 3 with `numpy`, `scipy`, `opencv-python`, `scikit-image` and `matplotlib`, plus SuperGlue ([magicleap/SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork)) for the feature-based method.
