
import numpy as np
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from scipy import spatial

def makergb(wavelength, signal, normalize=True, maskinvalid=False, mu=None):
    """
    From Martijn
    Constructs RGB colors from a signal sampled at specified wavelengths.
    The signal is folded with Gaussian functions centered on RGB wavelengths.

    Parameters:
        wavelength (numpy.ndarray): Array of wavelengths.
        signal (numpy.ndarray): Signal sampled at the given wavelengths.
        normalize (bool): If True, normalize RGB values to be in range [0, 1].
        maskinvalid (bool): If True, include a fourth channel indicating invalid data.

    Returns:
        numpy.ndarray: Array of RGB values, and optionally a fourth channel for invalid data.
    """

    # Ensure signal values are non-negative
    signal = np.maximum(signal, 0)

    # Define RGB centroid wavelengths and FWHMs
    if mu is None:
        mu = np.array([600, 550, 450])  # Default RGB centroid wavelengths
    fwhm = mu/35#np.array([35, 35, 10])  # Default FWHM values
    sigma = fwhm / 2.355  # Convert FWHM to sigma for Gaussian

    # Define relative scaling factors
    ampl = np.array([1.05, 1.1, 0.9]) if normalize else np.ones(3)

    # Calculate Gaussian normalization constants
    norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)

    # Compute wavelength differences
    dw = np.diff(wavelength)

    # Define index of wavelength in signal
    idxw = len(signal.shape) - 1
    signalmid = 0.5 * (signal + np.roll(signal, 1, axis=idxw))[..., 1:]

    # Prepare output shape
    output_shape = list(signal.shape[:-1]) + ([4] if maskinvalid else [3])
    rgb = np.zeros(output_shape)

    # Convolve signal with Gaussian functions for RGB
    for i in range(3):
        sigmai = sigma[i]
        gauss = norm[i] * np.exp(-0.5 * ((wavelength - mu[i]) / sigmai) ** 2)
        gauss_mid = 0.5 * (gauss + np.roll(gauss, 1))[:-1] * dw
        sum_gauss = np.sum(gauss_mid)
        rgb[..., i] = ampl[i] * np.dot(signalmid, gauss_mid) / sum_gauss

    # Handle invalid data
    if maskinvalid:
        rgb[..., 3] = np.where(rgb[..., 0] <= 0.0, 0.0, 1.0)

    # Normalize RGB values if required
    if normalize:
        max_rgb = np.nanmax(rgb[..., :3])
        if max_rgb > 0:
            rgb[..., :3] /= max_rgb

    return rgb
###########################################################################################




