# The 4 enhancement methods used in the project.
# Every function takes a grayscale image (numbers 0-255) and returns a grayscale image.

import cv2
import numpy as np


def to_gray(image):
    # Convert a color image (BGR) to grayscale
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def histogram_equalization(image):
    # Spread the gray levels over the full range 0-255 to increase contrast
    return cv2.equalizeHist(image)


def gamma_correction(image, gamma=0.7):
    # output = 255 * (input / 255) ^ gamma
    # gamma < 1 makes the image brighter (good for dark images)
    table = np.array([255 * (i / 255) ** gamma for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)


def gaussian_filter(image):
    # 3x3 Gaussian smoothing: removes small noise
    return cv2.GaussianBlur(image, (3, 3), 0)


def median_filter(image):
    # 3x3 median: replaces each pixel with the middle value of its neighbours
    return cv2.medianBlur(image, 3)


METHODS = {
    "HE": histogram_equalization,
    "Gamma": gamma_correction,
    "Gaussian": gaussian_filter,
    "Median": median_filter,
}
