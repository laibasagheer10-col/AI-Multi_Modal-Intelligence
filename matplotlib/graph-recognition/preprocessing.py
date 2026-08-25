import cv2
import numpy as np
import logging

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ImagePreprocessor")

class ImagePreprocessor:
    """
    Preprocesses graph images to optimize them for Object Detection (YOLO),
    OCR (Text extraction), and rule-based contour/shape analysis.
    """
    def __init__(self, target_width: int = 800):
        self.target_width = target_width

    def read_image(self, image_path: str) -> np.ndarray:
        """
        Reads an image from the given path using OpenCV.
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image from path: {image_path}")
            logger.info(f"Successfully loaded image from {image_path} with shape {image.shape}")
            return image
        except Exception as e:
            logger.error(f"Error reading image: {e}")
            raise

    def resize(self, image: np.ndarray) -> np.ndarray:
        """
        Resizes the image to a standard width while maintaining aspect ratio.
        """
        height, width = image.shape[:2]
        if width == self.target_width:
            return image
        
        aspect_ratio = height / width
        target_height = int(self.target_width * aspect_ratio)
        resized = cv2.resize(image, (self.target_width, target_height), interpolation=cv2.INTER_AREA)
        logger.info(f"Resized image from {(width, height)} to {(self.target_width, target_height)}")
        return resized

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Converts the image to grayscale.
        """
        if len(image.shape) == 2:
            return image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        logger.info("Converted image to grayscale")
        return gray

    def remove_noise(self, gray_image: np.ndarray, method: str = 'gaussian', kernel_size: int = 5) -> np.ndarray:
        """
        Removes noise from the image using various blurring techniques.
        """
        if kernel_size % 2 == 0:
            kernel_size += 1  # Kernel size must be odd
            
        if method == 'gaussian':
            blurred = cv2.GaussianBlur(gray_image, (kernel_size, kernel_size), 0)
        elif method == 'median':
            blurred = cv2.medianBlur(gray_image, kernel_size)
        elif method == 'bilateral':
            # Bilateral filter preserves edges while smoothing noise
            blurred = cv2.bilateralFilter(gray_image, 9, 75, 75)
        else:
            blurred = cv2.blur(gray_image, (kernel_size, kernel_size))
            
        logger.info(f"Removed noise using {method} blur with kernel size {kernel_size}")
        return blurred

    def threshold(self, gray_image: np.ndarray, method: str = 'otsu') -> np.ndarray:
        """
        Applies thresholding to convert the grayscale image to a binary image.
        """
        if method == 'otsu':
            _, thresh = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        elif method == 'adaptive':
            thresh = cv2.adaptiveThreshold(
                gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
        else:
            _, thresh = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY_INV)
            
        logger.info(f"Applied thresholding using {method} method")
        return thresh

    def detect_edges(self, gray_image: np.ndarray, low_threshold: int = 50, high_threshold: int = 150) -> np.ndarray:
        """
        Performs Canny Edge Detection.
        """
        edges = cv2.Canny(gray_image, low_threshold, high_threshold)
        logger.info(f"Detected edges using Canny (L={low_threshold}, H={high_threshold})")
        return edges

    def detect_contours(self, binary_image: np.ndarray):
        """
        Finds contours in a binary image.
        Returns the contours list and hierarchy.
        """
        contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logger.info(f"Detected {len(contours)} external contours")
        return contours, hierarchy

    def run_full_pipeline(self, image_path_or_nparray) -> dict:
        """
        Runs the full preprocessing pipeline on an image path or preloaded numpy array.
        Returns a dictionary of all intermediate steps.
        """
        if isinstance(image_path_or_nparray, str):
            original = self.read_image(image_path_or_nparray)
        else:
            original = image_path_or_nparray.copy()

        resized = self.resize(original)
        gray = self.to_grayscale(resized)
        denoised = self.remove_noise(gray, method='gaussian', kernel_size=3)
        thresh = self.threshold(denoised, method='adaptive')
        edges = self.detect_edges(denoised, 50, 150)
        contours, hierarchy = self.detect_contours(thresh)

        return {
            'original': original,
            'resized': resized,
            'grayscale': gray,
            'denoised': denoised,
            'thresholded': thresh,
            'edges': edges,
            'contours': contours,
            'hierarchy': hierarchy
        }
